#pragma once

#include <iane/locator/image_locator.hpp>
#include <iane/math/filter_kernel.hpp>
#include <iane/math/coord_traits.hpp>
#include <iane/view/procedural.hpp>

#include <cmath>
#include <stdexcept>

namespace iane {

/// Select the nearest texel, resolving ties toward the higher index.
struct nearest_t {};
/// Nearest-neighbor interpolation tag.
inline constexpr nearest_t nearest{};

/// Interpolate scalar texels linearly along every axis.
struct linear_t {};
/// Multilinear interpolation tag.
inline constexpr linear_t linear{};

namespace detail {

// Add continuous sampling while preserving the borrowed view's discrete reads.
template<class TView, class TMethod>
struct interpolated_view : procedural_backend<concepts::HostView<TView>> {
	using coord_t = typename TView::coord_t;
	using extents_t = typename TView::extents_t;
	using value_type = typename TView::value_type;
	using sample_coord_t = typename math::dim_traits<TView::dimension>::float_coord_t;
	static constexpr bool filtered = concepts::FilterKernel<TMethod>;
	using sample_value_type = std::conditional_t<(std::same_as<TMethod, linear_t> || filtered) &&
		std::is_integral_v<value_type>, float, value_type>;
	static constexpr int dimension = TView::dimension;

	TView source;
	border_mode border;
	TMethod method; // Tag, or the filter kernel evaluated at unit scale.

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID extents_t dimensions() const { return source.dimensions(); }

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID auto operator[](const coord_t& aPosition) const
		-> decltype(source[aPosition])
	{
		return source[aPosition];
	}

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID sample_value_type sample(const sample_coord_t& aPosition) const
	{
		if constexpr (filtered) {
			return filter(aPosition);
		} else {
			return interpolate(aPosition);
		}
	}

	// Nearest and multilinear sampling.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID sample_value_type interpolate(const sample_coord_t& aPosition) const
	{
		using math::detail::axis;
		const auto extent = source.dimensions();
		coord_t base{};
		sample_coord_t weights{};
		for (int i = 0; i < dimension; ++i) {
			auto position = static_cast<double>(axis(aPosition, i));
			const auto size = axis(extent, i);
			if (size <= 0 || !std::isfinite(position)) {
				return {};
			}
			if constexpr (std::same_as<TMethod, linear_t>) {
				position -= 0.5;
			}
			if (border == border_mode::clamp) {
				position = position < 0 ? 0 : (position > size - 1 ? size - 1 : position);
			}
			constexpr int first = std::same_as<TMethod, linear_t> ? -1 : 0;
			if (position < first || position >= size) {
				return {};
			}
			const auto lower = std::floor(position);
			axis(base, i) = static_cast<int>(lower);
			axis(weights, i) = static_cast<float>(position - lower);
		}
		if constexpr (std::same_as<TMethod, nearest_t>) {
			return tap(base, extent);
		} else {
			return interpolate<0>(weights, base, extent);
		}
	}

	// Separable kernel sampling: taps around p - 0.5 on every axis, weights normalized per axis. Taps outside
	// the view follow the border rule.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID sample_value_type filter(const sample_coord_t& aPosition) const
	{
		using math::detail::axis;
		const auto extent = source.dimensions();
		sample_coord_t centers{};
		for (int i = 0; i < dimension; ++i) {
			if (axis(extent, i) <= 0 || !std::isfinite(axis(aPosition, i))) {
				return {};
			}
			axis(centers, i) = axis(aPosition, i) - 0.5f;
		}
		return filter_axis<0>(centers, coord_t{}, extent);
	}

	template<int tAxis>
	IANE_DECL_HYBRID sample_value_type filter_axis(const sample_coord_t& aCenters, coord_t aTap,
		const extents_t& aExtent) const
	{
		if constexpr (tAxis == dimension) {
			return static_cast<sample_value_type>(tap(aTap, aExtent));
		} else {
			const float center = static_cast<float>(math::detail::axis(aCenters, tAxis));
			const float support = method.support();
			sample_value_type sum{};
			float total = 0.0f;
			for (int i = static_cast<int>(::ceilf(center - support)), end = static_cast<int>(::floorf(center + support));
				i <= end; ++i) {
				const float weight = method(static_cast<float>(i) - center);
				if (weight == 0.0f) {
					continue;
				}
				math::detail::axis(aTap, tAxis) = i;
				sum = sum + filter_axis<tAxis + 1>(aCenters, aTap, aExtent) * weight;
				total += weight;
			}
			return total != 0.0f ? sum * (1.0f / total) : sum;
		}
	}

	// Software interpolation pads at the logical crop boundary.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID value_type tap(const coord_t& aPosition, const extents_t& aExtent) const
	{
		return read_located_pixel(source, coord_t{}, aPosition, view_readable_box<TView>{{}, aExtent}, border);
	}

	// Combine the two taps along each axis. Skip taps with zero weight.
	template<int tAxis>
	IANE_DECL_HYBRID sample_value_type interpolate(const sample_coord_t& aWeights,
		coord_t aOffset, const extents_t& aExtent) const
	{
		if constexpr (tAxis == dimension) {
			return static_cast<sample_value_type>(tap(aOffset, aExtent));
		} else {
			const auto weight = static_cast<sample_value_type>(math::detail::axis(aWeights, tAxis));
			const auto lower = interpolate<tAxis + 1>(aWeights, aOffset, aExtent);
			if (weight == 0) {
				return lower;
			}
			++math::detail::axis(aOffset, tAxis);
			const auto upper = interpolate<tAxis + 1>(aWeights, aOffset, aExtent);
			return (1 - weight) * lower + weight * upper;
		}
	}
};

} // namespace detail

/**
 * @brief Borrow a readable view with software sampling at continuous positions.
 * @tparam TMethod Nearest or linear interpolation tag, or a concepts::FilterKernel such as lanczos_kernel.
 * @param aSource Input view with nonnegative extents.
 * @param aBorder Border rule applied to individual taps at the logical boundary.
 * @return An interpolated view with the source backend and integer indexing.
 * @throws std::invalid_argument If an extent is negative.
 * @throws std::overflow_error If the extent product overflows.
 *
 * The outer corner is zero and texel centers are at half integers. Nearest
 * preserves the value type. Linear accepts arithmetic texels and promotes
 * integral texels to float. A kernel samples separably at unit scale, without
 * antialiasing: taps within its support around `p - 0.5` on every axis, with
 * weights normalized per axis. It accepts arithmetic and `math::vector` texels
 * and promotes integral texels to float. Interpolating kernels reproduce texel
 * values at texel centers.
 *
 * An interpolated view answers one question: the value at a continuous
 * position. It is the source of resample() and of sampling locators. It has no
 * notion of output resolution, so it never antialiases; to shrink an image use
 * resize(), which takes the same kernels and widens them by the shrink ratio. Empty views and nonfinite coordinates sample
 * as zero. Keep the borrowed source alive through evaluation and completion.
 */
template<concepts::ReadableView TView, class TMethod>
requires detail::procedural_domain<TView> && std::default_initializable<typename TView::value_type> &&
	(std::same_as<TMethod, nearest_t> ||
		(std::same_as<TMethod, linear_t> && std::is_arithmetic_v<typename TView::value_type>) ||
		(concepts::FilterKernel<TMethod> && (std::is_arithmetic_v<typename TView::value_type> ||
			concepts::MathVector<typename TView::value_type>)))
auto make_interpolated_view(TView aSource, TMethod aMethod, border_mode aBorder = border_mode::clamp)
{
	math::detail::element_count<TView::dimension>(aSource.dimensions());
	if constexpr (concepts::FilterKernel<TMethod>) {
		const float support = aMethod.support();
		if (!(support > 0.0f) || !std::isfinite(support)) {
			throw std::invalid_argument("Sampling kernel support must be positive and finite");
		}
	}
	return detail::interpolated_view<TView, TMethod>{{}, aSource, aBorder, aMethod};
}

} // namespace iane
