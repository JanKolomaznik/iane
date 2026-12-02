#pragma once

#include <iane/algorithms/for_each.hpp>
#include <iane/concepts/view.hpp>
#include <iane/execution/prepared.hpp>
#include <iane/math/coord_traits.hpp>
#include <iane/math/index.hpp>
#include <iane/view/make_view.hpp>
#include <iane/math/filter_kernel.hpp>
#include <iane/resource/packed_layout.hpp>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace iane {

/// Inclusive range of values.
struct value_range {
	float min = 0.0f; ///< Lower bound.
	float max = 1.0f; ///< Upper bound, not below min.
};

/// Settings of separable resizing.
struct resize_options {
	/// Clamp every output component to this range in the final pass, for example to remove kernel overshoot.
	std::optional<value_range> clamp;
};

namespace detail {

// Accumulation type: float for integral pixels, otherwise the pixel type.
template<class TValue>
using resize_value_t = std::conditional_t<std::is_integral_v<std::remove_cvref_t<TValue>>, float,
	std::remove_cvref_t<TValue>>;

// Footprint of one axis: destination index to source position, kernel widening and the source range.
template<concepts::FilterKernel TKernel>
struct resize_axis {
	TKernel kernel;
	float scale; // Source pixels per destination pixel.
	float stretch; // Kernel widening: the shrink ratio, or one when enlarging.
	float support; // Half width of the footprint in source pixels.
	int last; // Largest source index.

	IANE_DECL_HYBRID float center(int aIndex) const { return (aIndex + 0.5f) * scale - 0.5f; }
	IANE_DECL_HYBRID int first(float aCenter) const { return static_cast<int>(::ceilf(aCenter - support)); }
	IANE_DECL_HYBRID int end(float aCenter) const { return static_cast<int>(::floorf(aCenter + support)); }
	IANE_DECL_HYBRID int clamp(int aIndex) const { return aIndex < 0 ? 0 : (aIndex > last ? last : aIndex); }
	IANE_DECL_HYBRID float weight(float aDistance) const { return kernel(aDistance / stretch); }
};

template<concepts::FilterKernel TKernel>
resize_axis<TKernel> make_resize_axis(const TKernel& aKernel, int aSource, int aDestination)
{
	const float scale = static_cast<float>(aSource) / static_cast<float>(aDestination);
	const float stretch = scale > 1.0f ? scale : 1.0f;
	return {aKernel, scale, stretch, static_cast<float>(aKernel.support()) * stretch, aSource - 1};
}

// Clamp a scalar or every component of a vector pixel.
template<class TValue>
IANE_DECL_HYBRID TValue clamp_value(TValue aValue, float aMin, float aMax)
{
	if constexpr (std::is_arithmetic_v<TValue>) {
		return aValue < aMin ? static_cast<TValue>(aMin) : (aValue > aMax ? static_cast<TValue>(aMax) : aValue);
	} else {
		for (int i = 0; i < TValue::dim; ++i) {
			aValue[i] = clamp_value(aValue[i], aMin, aMax);
		}
		return aValue;
	}
}

// One pass along axis tAxis: each output sample filters the input line through it.
template<int tAxis, class TSource, class TValue, class TKernel>
struct resize_pass {
	TSource source;
	resize_axis<TKernel> axis;
	bool clamp;
	float min, max;

	IANE_CUDA_HD_WARNING_DISABLE
	template<class TOutput, class TCoord>
	IANE_DECL_HYBRID void operator()(TOutput&& aOutput, const TCoord& aIndex) const
	{
		const float center = axis.center(math::detail::axis(aIndex, tAxis));
		TValue sum{};
		float total = 0.0f;
		for (int i = axis.first(center), end = axis.end(center); i <= end; ++i) {
			const float w = axis.weight(static_cast<float>(i) - center);
			if (w == 0.0f) {
				continue;
			}
			TCoord tap = aIndex;
			math::detail::axis(tap, tAxis) = axis.clamp(i);
			sum = sum + static_cast<TValue>(source[tap]) * w;
			total += w;
		}
		TValue result = total != 0.0f ? sum * (1.0f / total) : sum;
		if (clamp) {
			result = clamp_value(result, min, max);
		}
		static_cast<TOutput&&>(aOutput) = result;
	}
};

template<class TSrc, class TDst, class TPolicy>
concept resize_views = concepts::ReadableView<TSrc> && concepts::ViewDomain<TDst> && concepts::WritableView<TDst> &&
	(TSrc::dimension == TDst::dimension) && (TSrc::dimension >= 1) && concepts::SameViewBackend<TSrc, TDst> &&
	std::same_as<TPolicy, view_policy<TDst>>;

// Packed scratch view on the policy's backend over memory carved before the passes.
template<class TValue, int tDim, class TPolicy>
auto scratch_view(void* aPointer, const typename math::dim_traits<tDim>::extents_t& aExtent)
{
	if constexpr (std::same_as<TPolicy, cpu_policy>) {
		return host::make_view<TValue, tDim>(static_cast<TValue*>(aPointer), aExtent);
	} else {
		return device::make_view<TValue, tDim>(static_cast<TValue*>(aPointer), aExtent);
	}
}

// Planned extents. Pass a filters axis a; its output has the destination extent on axes 0..a and the source
// extent on the others. Intermediate outputs alternate between two scratch regions sized for the largest
// even and odd pass, so any rank needs at most two.
template<concepts::FilterKernel TKernel, class TValue, int tDim>
struct resize_state {
	using extents_t = typename math::dim_traits<tDim>::extents_t;

	TKernel kernel;
	resize_options options;
	extents_t source;
	extents_t destination;

	std::size_t scratch_bytes() const
	{
		return region_bytes(0) + region_bytes(1);
	}

	template<class TSrc, class TDst, class TPolicy>
	requires resize_views<TSrc, TDst, TPolicy>
	auto run(TSrc aSource, TDst aDestination, scratch_space<TPolicy>& aScratch, TPolicy aPolicy)
	{
		if (!same_extent(aSource.dimensions(), source) || !same_extent(aDestination.dimensions(), destination)) {
			throw std::invalid_argument("Resize views must match the prepared shapes");
		}
		void* regions[2] = {aScratch.bytes(region_bytes(0), alignof(TValue)),
			aScratch.bytes(region_bytes(1), alignof(TValue))};
		return pass<0>(aSource, aDestination, regions, aPolicy);
	}

private:
	// Run pass tAxis from the previous output, then the remaining passes; the CPU completes each pass before
	// returning and CUDA orders them on the policy's stream.
	template<int tAxis, class TInput, class TDst, class TPolicy>
	auto pass(TInput aInput, TDst aDestination, void* const (&aRegions)[2], TPolicy aPolicy) const
	{
		const auto axis = make_resize_axis(kernel, math::detail::axis(source, tAxis),
			math::detail::axis(destination, tAxis));
		if constexpr (tAxis == tDim - 1) {
			const auto range = options.clamp.value_or(value_range{});
			return for_each_position(aDestination, resize_pass<tAxis, TInput, TValue, TKernel>{aInput, axis,
				options.clamp.has_value(), range.min, range.max}, aPolicy);
		} else {
			auto output = scratch_view<TValue, tDim, TPolicy>(aRegions[tAxis % 2], intermediate(tAxis));
			for_each_position(output, resize_pass<tAxis, TInput, TValue, TKernel>{aInput, axis, false, 0.0f, 0.0f},
				aPolicy);
			return pass<tAxis + 1>(output, aDestination, aRegions, aPolicy);
		}
	}

	// Output extent of pass aAxis.
	extents_t intermediate(int aAxis) const
	{
		auto result = source;
		for (int i = 0; i <= aAxis; ++i) {
			math::detail::axis(result, i) = math::detail::axis(destination, i);
		}
		return result;
	}

	// Bytes of the largest intermediate written to region aRegion (passes aRegion, aRegion + 2, ...).
	std::size_t region_bytes(int aRegion) const
	{
		std::size_t largest = 0;
		for (int i = aRegion; i < tDim - 1; i += 2) {
			const auto count = resource::detail::packed_layout<TValue, tDim>(intermediate(i)).first;
			largest = largest > count ? largest : count;
		}
		return largest == 0 ? 0 : largest * sizeof(TValue) + alignof(TValue);
	}

	static bool same_extent(const extents_t& aFirst, const extents_t& aSecond)
	{
		for (int i = 0; i < tDim; ++i) {
			if (math::detail::axis(aFirst, i) != math::detail::axis(aSecond, i)) {
				return false;
			}
		}
		return true;
	}
};

// Validate the kernel, options and extents of a separable resize.
template<concepts::FilterKernel TKernel>
struct resize_algorithm {
	TKernel kernel;
	resize_options options;

	template<class TSrc, class TDst, class TPolicy>
	requires resize_views<TSrc, TDst, TPolicy>
	auto prepare(TSrc aSource, TDst aDestination, TPolicy) const
	{
		constexpr int dimension = TSrc::dimension;
		const auto from = aSource.dimensions();
		const auto to = aDestination.dimensions();
		for (int i = 0; i < dimension; ++i) {
			if (math::detail::axis(from, i) <= 0 || math::detail::axis(to, i) <= 0) {
				throw std::invalid_argument("Resizing requires nonempty images");
			}
		}
		const float support = kernel.support();
		if (!(support > 0.0f) || !std::isfinite(support)) {
			throw std::invalid_argument("Resize kernel support must be positive and finite");
		}
		if (options.clamp && !(options.clamp->min <= options.clamp->max)) {
			throw std::invalid_argument("Resize clamp range must satisfy min <= max");
		}
		using value_t = resize_value_t<typename TSrc::value_type>;
		using extents_t = typename math::dim_traits<dimension>::extents_t;
		return resize_state<TKernel, value_t, dimension>{kernel, options, extents_t(from), extents_t(to)};
	}
};

} // namespace detail

/**
 * @brief Prepare a separable resize of an image of any rank with a filter kernel.
 * @param aKernel Kernel such as lanczos_kernel, cubic_kernel, triangle_kernel, box_kernel or gaussian_kernel.
 * @param aOptions Optional output range clamp.
 * @return Algorithm for execution_context::prepare(algorithm, source, destination), or for a direct
 * `prepare(source, destination, policy)` and `run(source, destination, scratch, policy)` with caller memory.
 *
 * Use resize to change the number of samples of an image or volume whose content keeps its place:
 * thumbnails, pyramid levels, enlarging coarse results. The map is fixed, so the scale of each axis is
 * known: when an axis shrinks, every output sample averages its whole footprint in the source. For other
 * geometry (shifts, rotations, warps, crops, slices) use resample() with an interpolated view; it takes the
 * same kernels.
 *
 * Source and destination have the same rank and span the same box. With the outer corner as zero, a
 * destination center `d` reads around source position `(d + 0.5) * source_size / destination_size - 0.5`
 * on each axis. When an axis shrinks, the kernel is widened by the shrink ratio, which suppresses aliasing;
 * when it grows, the kernel keeps unit width and interpolates. Weights are normalized per output sample, so
 * constants are kept. Samples beyond the border are clamped. Equal extents reproduce the input with
 * interpolating kernels (box, triangle, Catmull-Rom, Lanczos) up to rounding.
 *
 * Pixels are arithmetic or `math::vector` values; integral pixels are filtered in float. One pass filters
 * each axis in order, starting with axis zero; every pass but the last writes a scratch intermediate, and the
 * intermediates alternate between two regions, so `scratch_bytes()` covers at most two of them. A rank-1
 * resize needs no scratch. All passes run on the destination backend. Preparation validates the kernel, the
 * range and the extents and allocates nothing. Source and destination storage must be disjoint and stay
 * alive through completion. Running throws std::invalid_argument on views of other extents.
 *
 * At equal or larger extents the result matches resample() with the same kernel as sampler and a scaling
 * map, apart from rounding and border handling: resize always clamps border samples, resample follows the
 * sampler's border rule.
 */
template<concepts::FilterKernel TKernel>
auto resize(TKernel aKernel, resize_options aOptions = {})
{
	return detail::resize_algorithm<TKernel>{aKernel, aOptions};
}

} // namespace iane
