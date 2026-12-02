#pragma once

#include <iane/math/coord_traits.hpp>
#include <iane/math/random.hpp>

#include <concepts>
#include <cstdint>

namespace iane::patch {

/**
 * @brief Rules that define what a correspondence candidate is.
 *
 * A space defines the candidate type and how the search creates and moves
 * candidates. Every member must be pure and callable on each backend the
 * search runs on.
 *
 * - `contains(query, candidate)` accepts only candidates whose whole patch
 *   can be evaluated. The search skips rejected candidates instead of clamping
 *   them, so it never favors the domain border.
 * - `propagate(candidate, neighbor, query)` re-expresses the candidate stored
 *   at `neighbor` for `query`.
 * - `perturb(candidate, query, radius, random)` draws one random-search sample
 *   within `radius` of the candidate.
 * - `random(query, random)` draws a candidate for initialization. It may
 *   return an invalid candidate; callers retry or skip it.
 * - `max_radius()` is the first random-search radius.
 */
template<class TSpace>
concept candidate_space = requires(const TSpace aSpace,
	const typename TSpace::candidate_t& aCandidate,
	const math::vec2i& aQuery, const math::vec2i& aNeighbor,
	float aRadius, math::random_stream& aRandom) {
	typename TSpace::candidate_t;
	{ aSpace.contains(aQuery, aCandidate) } -> std::same_as<bool>;
	{ aSpace.propagate(aCandidate, aNeighbor, aQuery) } -> std::same_as<typename TSpace::candidate_t>;
	{ aSpace.perturb(aCandidate, aQuery, aRadius, aRandom) } -> std::same_as<typename TSpace::candidate_t>;
	{ aSpace.random(aQuery, aRandom) } -> std::same_as<typename TSpace::candidate_t>;
	{ aSpace.max_radius() } -> std::convertible_to<float>;
	{ aCandidate == aCandidate } -> std::convertible_to<bool>;
};

/**
 * @brief A space whose candidates can move between pyramid levels.
 *
 * `rescale(candidate, coarse_query, fine_query, scale)` maps a candidate of
 * the coarse query to the fine query, where `scale` is the fine extent divided
 * by the coarse extent along each axis. The space is the fine-level space.
 */
template<class TSpace>
concept rescalable_space = candidate_space<TSpace> && requires(const TSpace aSpace,
	const typename TSpace::candidate_t& aCandidate, const math::vec2i& aQuery, const math::vec2f& aScale) {
	{ aSpace.rescale(aCandidate, aQuery, aQuery, aScale) } -> std::same_as<typename TSpace::candidate_t>;
};

/// Patch center in one of the sources of a translation search.
struct source_match {
	math::vec2i position; ///< Patch center in the source.
	std::uint32_t source = 0; ///< Index into the source set.

	IANE_DECL_HYBRID friend constexpr bool operator==(const source_match& aFirst, const source_match& aSecond)
	{
		return aFirst.source == aSecond.source && aFirst.position == aSecond.position;
	}
};

/// Accept every source pixel.
struct all_valid {
	IANE_DECL_HYBRID constexpr bool operator()(const source_match&) const { return true; }
};

/**
 * @brief Accept source patch centers selected by a readable mask view per source.
 *
 * The mask holds one readable view for each source, indexed by
 * `source_match::source`. A value converting to true allows that center.
 * To require valid pixels under the whole patch, store the eroded mask.
 */
template<class TMasks>
struct mask_valid {
	TMasks masks;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID bool operator()(const source_match& aMatch) const
	{
		return static_cast<bool>(masks[aMatch.source][aMatch.position]);
	}
};

/**
 * @brief Translation candidates in one or more equally sized sources.
 * @tparam TValidity Pure predicate on source_match that restricts valid centers.
 *
 * A candidate is valid when its whole square patch lies inside the source,
 * the predicate accepts it and the exclusion rule does not reject it.
 * Propagation keeps the neighbor's offset. Random search keeps the offset
 * scale and, with several sources, draws the source uniformly, which also
 * tests the same position in other aligned sources. Rescaling scales the
 * offset from the query.
 */
template<class TValidity = all_valid>
struct translation_space {
	using candidate_t = source_match;

	math::vec2i source_extent; ///< Extent shared by all sources.
	std::uint32_t source_count = 1; ///< Number of sources, at least one.
	int patch_radius = 3; ///< Half size of the square patch. Centers keep this margin from the border.
	TValidity valid{}; ///< Additional validity predicate.
	/**
	 * Reject candidates in source `exclude_source` within this Chebyshev
	 * distance of the query. Negative disables the rule. Zero rejects the
	 * identity match in self-similarity search.
	 */
	int exclude_radius = -1;
	std::uint32_t exclude_source = 0; ///< Source that holds the query image for exclusion.

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID bool contains(const math::vec2i& aQuery, const source_match& aMatch) const
	{
		const auto& position = aMatch.position;
		if (aMatch.source >= source_count || position[0] < patch_radius || position[1] < patch_radius ||
		    position[0] >= source_extent[0] - patch_radius || position[1] >= source_extent[1] - patch_radius) {
			return false;
		}
		if (exclude_radius >= 0 && aMatch.source == exclude_source) {
			const int dx = position[0] - aQuery[0];
			const int dy = position[1] - aQuery[1];
			if (dx <= exclude_radius && dx >= -exclude_radius && dy <= exclude_radius && dy >= -exclude_radius) {
				return false;
			}
		}
		return valid(aMatch);
	}

	IANE_DECL_HYBRID source_match propagate(const source_match& aMatch, const math::vec2i& aNeighbor,
		const math::vec2i& aQuery) const
	{
		return {aMatch.position + (aQuery - aNeighbor), aMatch.source};
	}

	IANE_DECL_HYBRID source_match perturb(const source_match& aMatch, const math::vec2i&, float aRadius,
		math::random_stream& aRandom) const
	{
		const int radius = static_cast<int>(aRadius);
		source_match result{aMatch.position + math::vec2i{aRandom.uniform_int(-radius, radius),
			aRandom.uniform_int(-radius, radius)}, aMatch.source};
		if (source_count > 1) {
			result.source = static_cast<std::uint32_t>(aRandom.uniform_int(0, static_cast<int>(source_count) - 1));
		}
		return result;
	}

	IANE_DECL_HYBRID source_match random(const math::vec2i&, math::random_stream& aRandom) const
	{
		const int last = static_cast<int>(source_count) - 1;
		return {math::vec2i{aRandom.uniform_int(patch_radius, source_extent[0] - patch_radius - 1),
			aRandom.uniform_int(patch_radius, source_extent[1] - patch_radius - 1)},
			static_cast<std::uint32_t>(aRandom.uniform_int(0, last))};
	}

	IANE_DECL_HYBRID float max_radius() const
	{
		return static_cast<float>(source_extent[0] > source_extent[1] ? source_extent[0] : source_extent[1]);
	}

	IANE_DECL_HYBRID source_match rescale(const source_match& aMatch, const math::vec2i& aCoarseQuery,
		const math::vec2i& aFineQuery, const math::vec2f& aScale) const
	{
		const auto offset = aMatch.position - aCoarseQuery;
		return {aFineQuery + math::vec2i{round(offset[0] * aScale[0]), round(offset[1] * aScale[1])},
			aMatch.source};
	}

private:
	IANE_DECL_HYBRID static int round(float aValue)
	{
		return static_cast<int>(aValue < 0.0f ? aValue - 0.5f : aValue + 0.5f);
	}
};

} // namespace iane::patch
