#pragma once

#include <iane/algorithms/detail/sequence.hpp>
#include <iane/algorithms/patch/cost.hpp>
#include <iane/algorithms/patch/field.hpp>
#include <iane/algorithms/patch/space.hpp>
#include <iane/execution/prepared.hpp>

#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace iane::patch {

/// Order in which a search iteration visits and updates queries.
enum class schedule {
	/// scanline on CPU and jump_flood on CUDA, the fastest complete search on each backend.
	automatic,
	/// Neighbors at power-of-two distances down to one, reading the previous field. CPU and CUDA.
	jump_flood,
	/**
	 * Red then black queries, each reading its four direct neighbors. CPU and CUDA.
	 * Candidates travel about one pixel per pass, so use it to refine a good
	 * initialization, such as an upsampled coarser field.
	 */
	checkerboard,
	/// Alternating forward and reverse sweeps within fixed row stripes. CPU only.
	scanline,
};

/// Parameters of a PatchMatch search.
// TODO: PatchMatch is 2D only (spaces, costs, fields, votes, resample_field). Generalize to any rank starting
// with random search and the jump-flood schedule, which extend naturally (neighbors at +-step on every axis);
// checkerboard and scanline would stay 2D-only.
struct search_options {
	patch::schedule schedule = schedule::automatic;
	int iterations = 1; ///< Iterations performed by each run.
	float alpha = 0.5f; ///< Ratio between successive random-search radii, in (0, 1).
	std::uint32_t seed = 0; ///< Key of the random sequence.
	bool rescore = true; ///< Re-evaluate stored candidates before the first iteration of each run.
	int scanline_rows = 64; ///< Rows per independent stripe of the scanline schedule.
	int jump_start = 0; ///< First jump-flood distance. Zero selects the largest power of two below half the extent.
	/**
	 * Number of the prepared state's first iteration. The scanline sweep direction and the random streams depend
	 * on the iteration number, so a caller that prepares a new state for each run continues one schedule by
	 * passing the number of iterations already performed. A state that is run repeatedly counts on by itself.
	 */
	std::uint32_t first_iteration = 0;
};

/// Select every query of the field.
struct all_queries {
	math::vec2i extent;

	math::vec2i dimensions() const { return extent; }
};

namespace detail {

IANE_CUDA_HD_WARNING_DISABLE
template<class TQueries>
IANE_DECL_HYBRID bool selected(const TQueries& aQueries, const math::vec2i& aQuery)
{
	if constexpr (std::same_as<TQueries, all_queries>) {
		return true;
	} else {
		return static_cast<bool>(aQueries[aQuery]);
	}
}

// Distinguish random sequences drawn by different passes of the same iteration.
enum class random_phase : std::uint32_t { fill, red, black, scan, jump };

// Per-query search operations shared by every schedule and backend.
template<class TSpace, class TCost, class TField, class TQueries>
struct query_search {
	using entry_t = std::remove_cvref_t<typename TField::value_type>;
	using candidate_t = typename TSpace::candidate_t;

	TSpace space;
	TCost cost;
	TField field;
	TQueries queries;
	math::vec2i extent;
	float alpha;
	std::uint32_t seed;

	IANE_DECL_HYBRID math::random_stream random(const math::vec2i& aQuery, std::uint32_t aIteration,
		random_phase aPhase) const
	{
		return math::random_stream(seed, aIteration * 8u + static_cast<std::uint32_t>(aPhase),
			static_cast<std::uint32_t>(aQuery[0]), static_cast<std::uint32_t>(aQuery[1]));
	}

	// Evaluate a candidate against the current list, skipping invalid and stored ones.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void consider(entry_t& aEntry, const math::vec2i& aQuery, const candidate_t& aCandidate) const
	{
		if (!space.contains(aQuery, aCandidate) || aEntry.holds(aCandidate)) {
			return;
		}
		aEntry.insert(aCandidate, static_cast<float>(cost(aQuery, aCandidate, aEntry.bound())));
	}

	// Re-evaluate stored candidates, drop invalid ones and fill empty slots randomly.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void rescore(const math::vec2i& aQuery, bool aReset, std::uint32_t aIteration) const
	{
		if (!selected(queries, aQuery)) {
			return;
		}
		entry_t result;
		if (!aReset) {
			const entry_t stored = field[aQuery];
			for (int i = 0; i < entry_t::k && stored.cost[i] < empty_cost; ++i) {
				consider(result, aQuery, stored.candidate[i]);
			}
		}
		auto generator = random(aQuery, aIteration, random_phase::fill);
		for (int attempt = 0; attempt < 8 * entry_t::k && !(result.bound() < empty_cost); ++attempt) {
			consider(result, aQuery, space.random(aQuery, generator));
		}
		field[aQuery] = result;
	}

	/**
	 * Improve one query from neighbors at the given distance and by random
	 * search. Neighbors outside [aRowBegin, aRowEnd) are not read, which keeps
	 * scanline stripes independent.
	 */
	IANE_CUDA_HD_WARNING_DISABLE
	template<class TSource>
	IANE_DECL_HYBRID entry_t improve(const TSource& aSource, const math::vec2i& aQuery, const math::vec2i* aOffsets,
		int aOffsetCount, int aRowBegin, int aRowEnd, bool aRandomSearch, math::random_stream& aRandom) const
	{
		entry_t entry = aSource[aQuery];
		for (int n = 0; n < aOffsetCount; ++n) {
			const math::vec2i neighbor = aQuery + aOffsets[n];
			if (neighbor[0] < 0 || neighbor[0] >= extent[0] || neighbor[1] < aRowBegin || neighbor[1] >= aRowEnd) {
				continue;
			}
			const entry_t other = aSource[neighbor];
			for (int i = 0; i < entry_t::k && other.cost[i] < empty_cost; ++i) {
				consider(entry, aQuery, space.propagate(other.candidate[i], neighbor, aQuery));
			}
		}
		if (aRandomSearch) {
			search_randomly(entry, aQuery, aRandom);
		}
		return entry;
	}

	// Sample around a stored candidate at exponentially shrinking radii.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void search_randomly(entry_t& aEntry, const math::vec2i& aQuery,
		math::random_stream& aRandom) const
	{
		for (float radius = static_cast<float>(space.max_radius()); radius >= 1.0f; radius *= alpha) {
			int filled = 0;
			while (filled < entry_t::k && aEntry.cost[filled] < empty_cost) {
				++filled;
			}
			if (filled == 0) {
				consider(aEntry, aQuery, space.random(aQuery, aRandom));
				continue;
			}
			const int slot = filled == 1 ? 0 : aRandom.uniform_int(0, filled - 1);
			consider(aEntry, aQuery, space.perturb(aEntry.candidate[slot], aQuery, radius, aRandom));
		}
	}
};

// Number of queries of one checkerboard color in a row-major half-width grid.
IANE_DECL_HYBRID inline std::size_t checkerboard_count(const math::vec2i& aExtent)
{
	return static_cast<std::size_t>((aExtent[0] + 1) / 2) * static_cast<std::size_t>(aExtent[1]);
}

// Update every query of one checkerboard color in place.
template<class TSearch>
struct checkerboard_task {
	TSearch search;
	int color;
	std::uint32_t iteration;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		const int half_width = (search.extent[0] + 1) / 2;
		const int y = static_cast<int>(aIndex / static_cast<std::size_t>(half_width));
		const int x = 2 * static_cast<int>(aIndex % static_cast<std::size_t>(half_width)) + ((y + color) & 1);
		const math::vec2i query{x, y};
		if (x >= search.extent[0] || !selected(search.queries, query)) {
			return;
		}
		const math::vec2i offsets[4]{math::vec2i{-1, 0}, math::vec2i{1, 0}, math::vec2i{0, -1}, math::vec2i{0, 1}};
		auto generator = search.random(query, iteration, color == 0 ? random_phase::red : random_phase::black);
		search.field[query] = search.improve(search.field, query, offsets, 4, 0, search.extent[1], true, generator);
	}
};

// Sweep one stripe of rows in place, forward on even iterations and backward on odd ones.
template<class TSearch>
struct scanline_task {
	TSearch search;
	int rows;
	std::uint32_t iteration;

	void operator()(std::size_t aStripe) const
	{
		const int begin = static_cast<int>(aStripe) * rows;
		const int end = begin + rows < search.extent[1] ? begin + rows : search.extent[1];
		const bool forward = iteration % 2 == 0;
		const int step = forward ? 1 : -1;
		const math::vec2i offsets[2]{math::vec2i{-step, 0}, math::vec2i{0, -step}};
		const int width = search.extent[0];
		for (int row = 0; row < end - begin; ++row) {
			const int y = forward ? begin + row : end - 1 - row;
			for (int column = 0; column < width; ++column) {
				const math::vec2i query{forward ? column : width - 1 - column, y};
				if (!selected(search.queries, query)) {
					continue;
				}
				auto generator = search.random(query, iteration, random_phase::scan);
				search.field[query] = search.improve(search.field, query, offsets, 2, begin, end, true, generator);
			}
		}
	}
};

// Write one jump-flood step from the previous buffer into the next one.
template<class TSearch, class TRead, class TWrite>
struct jump_task {
	TSearch search;
	TRead previous;
	TWrite next;
	int distance;
	std::uint32_t iteration;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		const int width = search.extent[0];
		const math::vec2i query{static_cast<int>(aIndex % static_cast<std::size_t>(width)),
			static_cast<int>(aIndex / static_cast<std::size_t>(width))};
		if (!selected(search.queries, query)) {
			next[query] = previous[query];
			return;
		}
		const math::vec2i offsets[4]{math::vec2i{-distance, 0}, math::vec2i{distance, 0},
			math::vec2i{0, -distance}, math::vec2i{0, distance}};
		auto generator = search.random(query, iteration * 32u + static_cast<std::uint32_t>(distance & 31),
			random_phase::jump);
		next[query] = search.improve(previous, query, offsets, 4, 0, search.extent[1], distance == 1, generator);
	}
};

// Copy entries back into the caller's field after an odd number of jump-flood steps.
template<class TRead, class TWrite>
struct copy_entries_task {
	TRead source;
	TWrite destination;
	int width;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		const math::vec2i query{static_cast<int>(aIndex % static_cast<std::size_t>(width)),
			static_cast<int>(aIndex / static_cast<std::size_t>(width))};
		destination[query] = source[query];
	}
};

// Re-evaluate or reset every selected query.
template<class TSearch>
struct rescore_task {
	TSearch search;
	bool reset;
	std::uint32_t iteration;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		const int width = search.extent[0];
		search.rescore(math::vec2i{static_cast<int>(aIndex % static_cast<std::size_t>(width)),
			static_cast<int>(aIndex / static_cast<std::size_t>(width))}, reset, iteration);
	}
};

// Completion handle of work already queued with the policy.
template<class TPolicy>
auto completion(TPolicy aPolicy)
{
#if defined(__CUDACC__)
	if constexpr (std::same_as<TPolicy, cuda_policy>) {
		return cuda_execution{aPolicy.stream};
	} else
#endif
	{
		(void)aPolicy;
		return cpu_execution{};
	}
}

template<class TPolicy, class TTask>
auto visit(std::size_t aCount, TTask aTask, TPolicy aPolicy)
{
	return iane::detail::visit_coordinates(iane::detail::sequence_domain<TPolicy>{aCount}, aTask, aPolicy);
}

inline std::size_t query_count(const math::vec2i& aExtent)
{
	return static_cast<std::size_t>(aExtent[0]) * static_cast<std::size_t>(aExtent[1]);
}

template<class TQueries, class TField>
void check_shapes(const TQueries& aQueries, const TField& aField)
{
	const auto queries = aQueries.dimensions();
	const auto field = aField.dimensions();
	if (queries[0] != field[0] || queries[1] != field[1]) {
		throw std::invalid_argument("PatchMatch queries and field must have the same extent");
	}
	if (field[0] < 0 || field[1] < 0) {
		throw std::invalid_argument("PatchMatch field extent must be nonnegative");
	}
}

template<class TPolicy>
void check_policy(TPolicy aPolicy)
{
	if constexpr (std::same_as<TPolicy, cpu_policy>) {
		if (aPolicy.threads == 0 || aPolicy.grain_size == 0) {
			throw std::invalid_argument("CPU policy requires positive threads and grain size");
		}
	}
}

template<class TSpace, class TCost, class TQueries, class TField>
auto make_search(const TSpace& aSpace, const TCost& aCost, TQueries aQueries, TField aField, float aAlpha,
	std::uint32_t aSeed)
{
	const auto extent = aField.dimensions();
	return query_search<TSpace, TCost, TField, TQueries>{aSpace, aCost, aField, aQueries,
		math::vec2i{extent[0], extent[1]}, aAlpha, aSeed};
}

// Prepared search state. It keeps the iteration counter so successive runs draw new random samples.
template<class TSpace, class TCost, class TQueries, class TField, class TPolicy>
struct search_state {
	using entry_t = std::remove_cvref_t<typename TField::value_type>;

	TSpace space;
	TCost cost;
	search_options options;
	math::vec2i extent;
	int jump_start;
	std::uint32_t iteration = 0;

	std::size_t scratch_bytes() const
	{
		if (options.schedule != schedule::jump_flood) {
			return 0;
		}
		return query_count(extent) * sizeof(entry_t) + alignof(entry_t);
	}

	auto run(TQueries aQueries, TField aField, iane::detail::scratch_space<TPolicy>& aScratch, TPolicy aPolicy)
	{
		check_shapes(aQueries, aField);
		const auto actual = aField.dimensions();
		if (actual[0] != extent[0] || actual[1] != extent[1]) {
			throw std::invalid_argument("PatchMatch field must match the prepared shape");
		}
		const auto search = make_search(space, cost, aQueries, aField, options.alpha, options.seed);
		auto result = rescore_if_requested(search, aPolicy);
		if (options.schedule == schedule::jump_flood) {
			// Carve the second field once; every iteration reuses it.
			const auto buffer = aScratch.template image<entry_t, 2>(extent);
			for (int i = 0; i < options.iterations; ++i, ++iteration) {
				result = jump_flood(search, aField, buffer, aPolicy);
			}
			return result;
		}
		for (int i = 0; i < options.iterations; ++i, ++iteration) {
			result = iterate(search, aPolicy);
		}
		return result;
	}

private:
	using search_t = query_search<TSpace, TCost, TField, TQueries>;

	auto rescore_if_requested(const search_t& aSearch, TPolicy aPolicy) const
	{
		if (!options.rescore) {
			return completion(aPolicy);
		}
		return visit(query_count(extent), rescore_task<search_t>{aSearch, false, iteration}, aPolicy);
	}

	auto iterate(const search_t& aSearch, TPolicy aPolicy) const
	{
		if constexpr (std::same_as<TPolicy, cpu_policy>) {
			if (options.schedule == schedule::scanline) {
				aPolicy.grain_size = 1;
				const auto stripes = (extent[1] + options.scanline_rows - 1) / options.scanline_rows;
				return visit(static_cast<std::size_t>(stripes),
					scanline_task<search_t>{aSearch, options.scanline_rows, iteration}, aPolicy);
			}
		}
		const auto count = checkerboard_count(extent);
		visit(count, checkerboard_task<search_t>{aSearch, 0, iteration}, aPolicy);
		return visit(count, checkerboard_task<search_t>{aSearch, 1, iteration}, aPolicy);
	}

	template<class TBuffer>
	auto jump_flood(const search_t& aSearch, TField aField, TBuffer aBuffer, TPolicy aPolicy) const
	{
		using buffer_t = TBuffer;
		const auto buffer = aBuffer;
		const auto count = query_count(extent);
		bool in_buffer = false;
		auto result = completion(aPolicy);
		for (int distance = jump_start; distance >= 1; distance /= 2) {
			if (in_buffer) {
				result = visit(count, jump_task<search_t, buffer_t, TField>{aSearch, buffer, aField, distance, iteration},
					aPolicy);
			} else {
				result = visit(count, jump_task<search_t, TField, buffer_t>{aSearch, aField, buffer, distance, iteration},
					aPolicy);
			}
			in_buffer = !in_buffer;
		}
		if (in_buffer) {
			result = visit(count, copy_entries_task<buffer_t, TField>{buffer, aField, extent[0]}, aPolicy);
		}
		return result;
	}
};

template<class TSpace, class TCost>
struct search_algorithm {
	TSpace space;
	TCost cost;
	search_options options;

	template<class TQueries, concepts::ViewDomain TField, class TPolicy>
	requires concepts::WritableView<TField> && (TField::dimension == 2) &&
		std::same_as<TPolicy, view_policy<TField>> &&
		patch_cost<TCost, typename TSpace::candidate_t> &&
		std::same_as<typename std::remove_cvref_t<typename TField::value_type>::candidate_t,
			typename TSpace::candidate_t>
	auto prepare(TQueries aQueries, TField aField, TPolicy aPolicy) const
	{
		check_shapes(aQueries, aField);
		check_policy(aPolicy);
		validate_options<TPolicy>();
		auto resolved = options;
		if (resolved.schedule == schedule::automatic) {
			resolved.schedule = std::same_as<TPolicy, cpu_policy> ? schedule::scanline : schedule::jump_flood;
		}
		const auto extent = aField.dimensions();
		const math::vec2i size{extent[0], extent[1]};
		return search_state<TSpace, TCost, TQueries, TField, TPolicy>{space, cost, resolved, size,
			first_jump(size), options.first_iteration};
	}

private:
	template<class TPolicy>
	void validate_options() const
	{
		if (options.iterations < 0) {
			throw std::invalid_argument("PatchMatch iteration count must be nonnegative");
		}
		if (!(options.alpha > 0.0f && options.alpha < 1.0f)) {
			throw std::invalid_argument("PatchMatch alpha must lie in (0, 1)");
		}
		if (options.scanline_rows <= 0 || options.jump_start < 0) {
			throw std::invalid_argument("PatchMatch stripe rows must be positive and jump start nonnegative");
		}
		if (options.schedule == schedule::scanline && !std::same_as<TPolicy, cpu_policy>) {
			throw std::invalid_argument("The scanline PatchMatch schedule is available only on CPU");
		}
	}

	int first_jump(const math::vec2i& aExtent) const
	{
		if (options.jump_start > 0) {
			return options.jump_start;
		}
		const int half = (aExtent[0] > aExtent[1] ? aExtent[0] : aExtent[1]) / 2;
		int distance = 1;
		while (distance * 2 <= half) {
			distance *= 2;
		}
		return distance;
	}
};

} // namespace detail

/**
 * @brief Configure a PatchMatch search for execution_context::prepare.
 * @param aSpace Candidate space satisfying candidate_space.
 * @param aCost Cost satisfying patch_cost for the space's candidates.
 * @param aOptions Schedule, iteration count, random-search ratio and seed.
 * @return Prepared algorithm factory taking the queries and the field.
 *
 * Prepare and run with `(queries, field)`. Queries are all_queries or a
 * readable 2D view whose values convert to bool; unselected entries are left
 * unchanged. The field is a writable 2D view of nearest<candidate, k> with the
 * queries' extent. Initialize it with initialize() or fill it and use rescore.
 *
 * Each run optionally re-evaluates stored candidates, then performs the
 * configured iterations. An iteration propagates candidates from the
 * neighbors the schedule allows and samples around a stored candidate at radii
 * `max_radius * alpha^i` down to one pixel. Stored costs never increase within
 * a run for a fixed cost function. The random sequence depends on the seed,
 * the query, the run's iteration index and the schedule pass, not on thread
 * count or launch shape. Checkerboard results are therefore reproducible on
 * one backend and differ between backends only through floating-point
 * evaluation of the cost.
 *
 * Scanline stripes do not propagate across their borders within an iteration,
 * so `scanline_rows` changes results but thread count does not. Jump flood
 * uses a second field in the context scratch and costs about log2 of the
 * jump start times the propagation work of checkerboard per iteration.
 *
 * Space, cost and views must stay valid through completion. The field must
 * not alias storage read by the cost. CPU returns after completion; CUDA
 * queues work on the context stream.
 *
 * @throws std::invalid_argument For mismatched extents, invalid options or
 * the scanline schedule on CUDA.
 */
template<candidate_space TSpace, class TCost>
requires patch_cost<TCost, typename TSpace::candidate_t>
auto patch_match(TSpace aSpace, TCost aCost, search_options aOptions = {})
{
	return detail::search_algorithm<TSpace, TCost>{aSpace, aCost, aOptions};
}

/**
 * @brief Fill selected field entries with random valid candidates and their costs.
 * @param aSeed Key of the random sequence.
 * @return Backend completion handle.
 *
 * Each selected query receives up to k distinct valid candidates. Slots stay
 * empty when a few random draws per slot find no valid candidate.
 */
template<candidate_space TSpace, class TCost, class TQueries, concepts::ViewDomain TField>
requires concepts::WritableView<TField> && patch_cost<TCost, typename TSpace::candidate_t>
auto initialize(const TSpace& aSpace, const TCost& aCost, TQueries aQueries, TField aField, std::uint32_t aSeed,
	view_policy<TField> aPolicy = {})
{
	detail::check_shapes(aQueries, aField);
	detail::check_policy(aPolicy);
	const auto search = detail::make_search(aSpace, aCost, aQueries, aField, 0.5f, aSeed);
	return detail::visit(detail::query_count(search.extent),
		detail::rescore_task<decltype(search)>{search, true, 0xffffffu}, aPolicy);
}

/**
 * @brief Re-evaluate selected entries after the target or level changed.
 * @param aSeed Key of the random sequence used to fill emptied slots.
 * @return Backend completion handle.
 *
 * Stored candidates are re-scored and re-sorted. Invalid and duplicate
 * candidates are dropped, and empty slots are refilled randomly as in
 * initialize(). Use this after filling a field from an identity map or after
 * resample_field().
 */
template<candidate_space TSpace, class TCost, class TQueries, concepts::ViewDomain TField>
requires concepts::WritableView<TField> && patch_cost<TCost, typename TSpace::candidate_t>
auto rescore(const TSpace& aSpace, const TCost& aCost, TQueries aQueries, TField aField, std::uint32_t aSeed,
	view_policy<TField> aPolicy = {})
{
	detail::check_shapes(aQueries, aField);
	detail::check_policy(aPolicy);
	const auto search = detail::make_search(aSpace, aCost, aQueries, aField, 0.5f, aSeed);
	return detail::visit(detail::query_count(search.extent),
		detail::rescore_task<decltype(search)>{search, false, 0xfffffeu}, aPolicy);
}

} // namespace iane::patch
