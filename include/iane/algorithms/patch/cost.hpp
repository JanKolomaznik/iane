#pragma once

#include <iane/algorithms/patch/space.hpp>
#include <iane/concepts/view.hpp>
#include <iane/math/vector.hpp>

#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace iane::patch {

/**
 * @brief Score of a candidate for a query.
 *
 * `cost(query, candidate, bound)` returns a nonnegative score. Lower is
 * better. It may stop once its partial result reaches `bound` and then return
 * any value not less than `bound`. The search never evaluates candidates that
 * the space rejects. The cost must be pure and callable on the search backend.
 */
template<class TCost, class TCandidate>
concept patch_cost = requires(const TCost aCost, const math::vec2i& aQuery, const TCandidate& aCandidate,
	float aBound) {
	{ aCost(aQuery, aCandidate, aBound) } -> std::convertible_to<float>;
};

/**
 * @brief Fixed-capacity table of equally typed views passed by value to kernels.
 * @tparam TView View type of every entry.
 * @tparam tCapacity Maximum number of views.
 *
 * The table lives inside the functors that use it, so it needs no device
 * allocation. Keep the viewed storage alive through completion.
 */
template<class TView, int tCapacity = 16>
struct view_set {
	using view_t = TView;
	static constexpr int capacity = tCapacity;

	TView views[tCapacity]{};
	std::uint32_t count = 0;

	/// Create an empty table.
	view_set() = default;

	/// Create a table holding one view.
	explicit view_set(TView aView) { push_back(aView); }

	/// Append a view. @throws std::length_error When the table is full.
	void push_back(TView aView)
	{
		if (count == static_cast<std::uint32_t>(tCapacity)) {
			throw std::length_error("View set capacity exceeded");
		}
		views[count++] = aView;
	}

	IANE_DECL_HYBRID const TView& operator[](std::uint32_t aIndex) const { return views[aIndex]; }
	IANE_DECL_HYBRID std::uint32_t size() const { return count; }
};

namespace detail {

// Squared difference of two pixels, summed over channels for vector pixels.
template<class TPixel>
IANE_DECL_HYBRID float squared_difference(const TPixel& aFirst, const TPixel& aSecond)
{
	if constexpr (std::is_arithmetic_v<TPixel>) {
		const float difference = static_cast<float>(aFirst) - static_cast<float>(aSecond);
		return difference * difference;
	} else {
		float sum = 0.0f;
		for (int i = 0; i < TPixel::dim; ++i) {
			const float difference = static_cast<float>(aFirst[i]) - static_cast<float>(aSecond[i]);
			sum += difference * difference;
		}
		return sum;
	}
}

IANE_DECL_HYBRID inline int clamp_index(int aValue, int aSize)
{
	return aValue < 0 ? 0 : (aValue >= aSize ? aSize - 1 : aValue);
}

} // namespace detail

/// Weight every target pixel equally.
struct uniform_weights {
	IANE_DECL_HYBRID constexpr float operator[](const math::vec2i&) const { return 1.0f; }
};

/**
 * @brief Sum of squared differences over a square patch.
 * @tparam TTarget Readable 2D view with the query grid's extent.
 * @tparam TSources view_set of readable 2D views, indexed by source_match::source.
 * @tparam TWeights Readable 2D view of float target weights, or uniform_weights.
 *
 * Target views may be lazy expressions, so exposure mapping or a gamma curve
 * can be applied while the cost is evaluated. Target pixels outside the
 * target are clamped to its border. Source patches must lie inside the
 * source, which translation_space ensures. Each squared difference is scaled
 * by the target weight at that pixel. The sum is checked against the bound
 * after every patch row.
 */
template<class TTarget, class TSources, class TWeights = uniform_weights>
struct ssd_cost {
	TTarget target;
	TSources sources;
	int radius = 3;
	TWeights weights{};

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID float operator()(const math::vec2i& aQuery, const source_match& aMatch, float aBound) const
	{
		const auto extent = target.dimensions();
		// Most queries need no clamping, which keeps the inner loop free of border tests.
		if (aQuery[0] >= radius && aQuery[1] >= radius && aQuery[0] < extent[0] - radius &&
		    aQuery[1] < extent[1] - radius) {
			return sum<false>(aQuery, aMatch, aBound, extent);
		}
		return sum<true>(aQuery, aMatch, aBound, extent);
	}

private:
	IANE_CUDA_HD_WARNING_DISABLE
	template<bool tClamp>
	IANE_DECL_HYBRID float sum(const math::vec2i& aQuery, const source_match& aMatch, float aBound,
		const typename TTarget::extents_t& aExtent) const
	{
		using pixel_t = typename TTarget::value_type;
		const auto& source = sources[aMatch.source];
		float total = 0.0f;
		for (int dy = -radius; dy <= radius; ++dy) {
			const int y = tClamp ? detail::clamp_index(aQuery[1] + dy, aExtent[1]) : aQuery[1] + dy;
			for (int dx = -radius; dx <= radius; ++dx) {
				const math::vec2i position{tClamp ? detail::clamp_index(aQuery[0] + dx, aExtent[0]) : aQuery[0] + dx, y};
				const float difference = detail::squared_difference(static_cast<pixel_t>(target[position]),
					static_cast<pixel_t>(source[math::vec2i{aMatch.position[0] + dx, aMatch.position[1] + dy}]));
				if constexpr (std::same_as<TWeights, uniform_weights>) {
					total += difference;
				} else {
					total += weights[position] * difference;
				}
			}
			if (total >= aBound) {
				return total;
			}
		}
		return total;
	}
};

/// Create an ssd_cost with uniform weights.
template<class TTarget, class TSources>
ssd_cost<TTarget, TSources> make_ssd_cost(TTarget aTarget, TSources aSources, int aRadius)
{
	return {aTarget, aSources, aRadius, {}};
}

/// Create an ssd_cost that scales each squared difference by a target weight view.
template<class TTarget, class TSources, class TWeights>
ssd_cost<TTarget, TSources, TWeights> make_ssd_cost(TTarget aTarget, TSources aSources, int aRadius,
	TWeights aWeights)
{
	return {aTarget, aSources, aRadius, aWeights};
}

} // namespace iane::patch
