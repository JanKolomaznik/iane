#pragma once

#include <iane/algorithms/detail/atomic.hpp>
#include <iane/algorithms/detail/sequence.hpp>
#include <iane/algorithms/patch/cost.hpp>
#include <iane/algorithms/patch/field.hpp>

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace iane::patch {

/**
 * @brief Weighted sum of votes for one pixel.
 * @tparam TPixel float or a math::vector of float.
 */
template<class TPixel>
struct vote_sum {
	TPixel sum{};
	float weight = 0.0f;
};

/// How a vote is weighted by the cost of the match that casts it.
enum class vote_weighting {
	uniform, ///< Every vote has weight one.
	cost, ///< Weight exp(-cost / sigma), so better matches dominate.
};

/// Parameters shared by gather_votes and scatter_votes.
struct vote_options {
	int radius = 3; ///< Half size of the voted patch, at most the search patch radius.
	vote_weighting weighting = vote_weighting::uniform;
	float sigma = 1.0f; ///< Cost scale of vote_weighting::cost, positive.
};

namespace detail {

template<class TPixel>
IANE_DECL_HYBRID void add_scaled(TPixel& aSum, const TPixel& aValue, float aWeight)
{
	if constexpr (std::is_arithmetic_v<TPixel>) {
		aSum += aWeight * aValue;
	} else {
		for (int i = 0; i < TPixel::dim; ++i) {
			aSum[i] += aWeight * aValue[i];
		}
	}
}

template<class TPixel>
IANE_DECL_HYBRID void atomic_add_scaled(TPixel& aSum, const TPixel& aValue, float aWeight)
{
	if constexpr (std::is_arithmetic_v<TPixel>) {
		iane::detail::atomic_add(aSum, aWeight * aValue);
	} else {
		for (int i = 0; i < TPixel::dim; ++i) {
			iane::detail::atomic_add(aSum[i], aWeight * aValue[i]);
		}
	}
}

IANE_DECL_HYBRID inline float vote_weight(const vote_options& aOptions, float aCost)
{
	if (aOptions.weighting == vote_weighting::uniform) {
		return 1.0f;
	}
	return expf(-aCost / aOptions.sigma);
}

IANE_DECL_HYBRID inline math::vec2i grid_position(std::size_t aIndex, int aWidth)
{
	return math::vec2i{static_cast<int>(aIndex % static_cast<std::size_t>(aWidth)),
		static_cast<int>(aIndex / static_cast<std::size_t>(aWidth))};
}

// Sum, for one target pixel, the pixels that every overlapping patch's best match places there.
template<class TField, class TSources, class TAccumulator, class TWeights>
struct gather_task {
	TField field;
	TSources sources;
	TAccumulator accumulator;
	TWeights weights;
	vote_options options;
	math::vec2i extent;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		using value_t = std::remove_cvref_t<decltype(accumulator[math::vec2i{}])>;
		using pixel_t = decltype(value_t::sum);
		const auto pixel = grid_position(aIndex, extent[0]);
		value_t total = accumulator[pixel];
		for (int dy = -options.radius; dy <= options.radius; ++dy) {
			for (int dx = -options.radius; dx <= options.radius; ++dx) {
				const math::vec2i query{pixel[0] - dx, pixel[1] - dy};
				if (query[0] < 0 || query[1] < 0 || query[0] >= extent[0] || query[1] >= extent[1]) {
					continue;
				}
				const auto entry = field[query];
				if (!(entry.cost[0] < empty_cost)) {
					continue;
				}
				const float weight = weights[query] * vote_weight(options, entry.cost[0]);
				const auto& match = entry.candidate[0];
				const auto& source = sources[match.source];
				const auto size = source.dimensions();
				const math::vec2i position{clamp_index(match.position[0] + dx, size[0]),
					clamp_index(match.position[1] + dy, size[1])};
				add_scaled(total.sum, static_cast<pixel_t>(source[position]), weight);
				total.weight += weight;
			}
		}
		accumulator[pixel] = total;
	}
};

// Add one source patch into the target patch its best match points to.
template<class TField, class TSource, class TAccumulator, class TWeights>
struct scatter_task {
	TField field;
	TSource source;
	TAccumulator accumulator;
	TWeights weights;
	vote_options options;
	math::vec2i extent;
	math::vec2i target_extent;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		using value_t = std::remove_cvref_t<decltype(accumulator[math::vec2i{}])>;
		using pixel_t = decltype(value_t::sum);
		const auto query = grid_position(aIndex, extent[0]);
		const auto entry = field[query];
		if (!(entry.cost[0] < empty_cost)) {
			return;
		}
		const float weight = weights[query] * vote_weight(options, entry.cost[0]);
		if (!(weight > 0.0f)) {
			return;
		}
		const auto& target = entry.candidate[0].position;
		for (int dy = -options.radius; dy <= options.radius; ++dy) {
			for (int dx = -options.radius; dx <= options.radius; ++dx) {
				const math::vec2i destination{target[0] + dx, target[1] + dy};
				if (destination[0] < 0 || destination[1] < 0 ||
				    destination[0] >= target_extent[0] || destination[1] >= target_extent[1]) {
					continue;
				}
				const math::vec2i origin{clamp_index(query[0] + dx, extent[0]), clamp_index(query[1] + dy, extent[1])};
				auto& cell = accumulator[destination];
				atomic_add_scaled(cell.sum, static_cast<pixel_t>(source[origin]), weight);
				iane::detail::atomic_add(cell.weight, weight);
			}
		}
	}
};

// Divide accumulated sums by their weights, leaving pixels without votes unchanged.
template<class TAccumulator, class TOutput>
struct resolve_task {
	TAccumulator accumulator;
	TOutput output;
	int width;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		const auto pixel = grid_position(aIndex, width);
		const auto value = accumulator[pixel];
		if (!(value.weight > 0.0f)) {
			return;
		}
		output[pixel] = value.sum * (1.0f / value.weight);
	}
};

// Reset every accumulator cell.
template<class TAccumulator>
struct clear_task {
	TAccumulator accumulator;
	int width;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		using value_t = std::remove_cvref_t<decltype(accumulator[math::vec2i{}])>;
		accumulator[grid_position(aIndex, width)] = value_t{};
	}
};

inline void check_vote_options(const vote_options& aOptions)
{
	if (aOptions.radius < 0 || !(aOptions.sigma > 0.0f)) {
		throw std::invalid_argument("Vote radius must be nonnegative and sigma positive");
	}
}

template<class TFirst, class TSecond>
void check_same_extent(const TFirst& aFirst, const TSecond& aSecond, const char* aMessage)
{
	const auto first = aFirst.dimensions();
	const auto second = aSecond.dimensions();
	if (first[0] != second[0] || first[1] != second[1]) {
		throw std::invalid_argument(aMessage);
	}
}

template<class TPolicy, class TTask>
auto visit_pixels(const math::vec2i& aExtent, TTask aTask, TPolicy aPolicy)
{
	if constexpr (std::same_as<TPolicy, cpu_policy>) {
		if (aPolicy.threads == 0 || aPolicy.grain_size == 0) {
			throw std::invalid_argument("CPU policy requires positive threads and grain size");
		}
	}
	const auto count = static_cast<std::size_t>(aExtent[0]) * static_cast<std::size_t>(aExtent[1]);
	return iane::detail::visit_coordinates(iane::detail::sequence_domain<TPolicy>{count}, aTask, aPolicy);
}

template<class TView>
math::vec2i extent_of(const TView& aView)
{
	const auto size = aView.dimensions();
	return math::vec2i{size[0], size[1]};
}

} // namespace detail

/// Set every accumulator cell to an empty vote_sum.
template<concepts::ViewDomain TAccumulator>
requires concepts::WritableView<TAccumulator>
auto clear_votes(TAccumulator aAccumulator, view_policy<TAccumulator> aPolicy = {})
{
	const auto extent = detail::extent_of(aAccumulator);
	return detail::visit_pixels(extent, detail::clear_task<TAccumulator>{aAccumulator, extent[0]}, aPolicy);
}

/**
 * @brief Add coherence votes from a field over the target grid.
 * @param aField Readable 2D view of nearest entries with translation candidates into aSources.
 * @param aSources view_set of readable source views.
 * @param aAccumulator Writable 2D view of vote_sum with the field's extent.
 * @param aWeights Readable per-query float weights, or uniform_weights.
 * @return Backend completion handle.
 *
 * Each target pixel adds the source pixels that the best candidates of all
 * queries whose patch covers it place there. Empty entries do not vote.
 * Every accumulator cell is written once, so no atomics are needed and the
 * result is deterministic. Existing sums are kept, so several votes can be
 * combined before resolve_votes(). Source reads outside a source are clamped.
 */
template<concepts::ViewDomain TField, class TSources, concepts::ViewDomain TAccumulator,
	class TWeights = uniform_weights>
requires concepts::WritableView<TAccumulator> && concepts::SameViewBackend<TField, TAccumulator>
auto gather_votes(TField aField, TSources aSources, TAccumulator aAccumulator, vote_options aOptions,
	view_policy<TAccumulator> aPolicy = {}, TWeights aWeights = {})
{
	detail::check_vote_options(aOptions);
	detail::check_same_extent(aField, aAccumulator, "Vote field and accumulator must have the same extent");
	const auto extent = detail::extent_of(aAccumulator);
	return detail::visit_pixels(extent,
		detail::gather_task<TField, TSources, TAccumulator, TWeights>{aField, aSources, aAccumulator, aWeights,
			aOptions, extent}, aPolicy);
}

/**
 * @brief Add completeness votes from a field over a source grid that points into the target.
 * @param aField Readable 2D view of nearest entries over aSource's grid. Candidate positions are target pixels.
 * @param aSource Readable view whose patches are voted.
 * @param aAccumulator Writable 2D view of vote_sum over the target grid.
 * @param aWeights Readable per-source-pixel float weights, or uniform_weights.
 * @return Backend completion handle.
 *
 * Each source query adds its whole patch to the target patch of its best
 * candidate. Concurrent additions are atomic, so the summation order and the
 * last bits of the result are unspecified. Cells must have the alignment
 * required for atomic float updates. Patch pixels outside the target are
 * dropped.
 */
template<concepts::ViewDomain TField, concepts::ViewDomain TSource, concepts::ViewDomain TAccumulator,
	class TWeights = uniform_weights>
requires concepts::WritableView<TAccumulator> && concepts::SameViewBackend<TField, TAccumulator> &&
	concepts::SameViewBackend<TSource, TAccumulator>
auto scatter_votes(TField aField, TSource aSource, TAccumulator aAccumulator, vote_options aOptions,
	view_policy<TAccumulator> aPolicy = {}, TWeights aWeights = {})
{
	detail::check_vote_options(aOptions);
	detail::check_same_extent(aField, aSource, "Scatter field and source must have the same extent");
	const auto extent = detail::extent_of(aField);
	return detail::visit_pixels(extent,
		detail::scatter_task<TField, TSource, TAccumulator, TWeights>{aField, aSource, aAccumulator, aWeights,
			aOptions, extent, detail::extent_of(aAccumulator)}, aPolicy);
}

/**
 * @brief Write the weighted average of each pixel's votes.
 * @return Backend completion handle.
 *
 * Pixels without votes keep their previous output value, so callers can
 * prefill a fallback. The accumulator and output may not alias.
 */
template<concepts::ViewDomain TAccumulator, concepts::ViewDomain TOutput>
requires concepts::WritableView<TOutput> && concepts::SameViewBackend<TAccumulator, TOutput>
auto resolve_votes(TAccumulator aAccumulator, TOutput aOutput, view_policy<TOutput> aPolicy = {})
{
	detail::check_same_extent(aAccumulator, aOutput, "Vote accumulator and output must have the same extent");
	const auto extent = detail::extent_of(aOutput);
	return detail::visit_pixels(extent, detail::resolve_task<TAccumulator, TOutput>{aAccumulator, aOutput, extent[0]},
		aPolicy);
}

} // namespace iane::patch
