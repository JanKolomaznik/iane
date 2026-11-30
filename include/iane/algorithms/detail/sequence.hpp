#pragma once

#include <iane/algorithms/for_each.hpp>
#include <iane/execution/prepared.hpp>

#include <algorithm>
#include <limits>

namespace iane::detail {

enum class sequence_kind { inclusive, exclusive, reduction };

// Tag a linear work domain for the existing CPU and CUDA traversal schedulers.
template<class TPolicy>
struct sequence_domain;

// Provide the host tag for work submitted to CPU workers.
template<>
struct sequence_domain<cpu_policy> {
	using is_host_view_tag = void;
	using coord_t = std::size_t;
	using extents_t = std::size_t;
	using value_type = std::size_t;
	static constexpr int dimension = 1;
	std::size_t count;
	std::size_t dimensions() const { return count; }
};

#if defined(__CUDACC__)
// Provide the device tag for work submitted to the CUDA stream.
template<>
struct sequence_domain<cuda_policy> {
	using is_device_view_tag = void;
	using coord_t = std::size_t;
	using extents_t = std::size_t;
	using value_type = std::size_t;
	static constexpr int dimension = 1;
	std::size_t count;
	std::size_t dimensions() const { return count; }
};
#endif

// Map independent sequences and their elements to logical view coordinates.
template<int tAxis, class TSrc>
struct sequence_layout {
	using coord_t = typename TSrc::coord_t;

	typename TSrc::extents_t extent;
	std::size_t lines;
	std::size_t length;
	std::size_t chunk_size;
	std::size_t chunks;

	IANE_DECL_HYBRID coord_t position(std::size_t aLine, std::size_t aIndex) const
	{
		using namespace math::detail;
		if constexpr (tAxis < 0) {
			return coordinate_at<TSrc::dimension, coord_t>(aIndex, extent);
		} else {
			coord_t position{};
			for (int axis_index = 0; axis_index < TSrc::dimension; ++axis_index) {
				if (axis_index == tAxis) {
					axis(position, axis_index) = aIndex;
				} else {
					const auto size = static_cast<std::size_t>(axis(extent, axis_index));
					axis(position, axis_index) = aLine % size;
					aLine /= size;
				}
			}
			return position;
		}
	}

	// Move to the next element without decoding its linear index again.
	IANE_DECL_HYBRID void next(coord_t& aPosition) const
	{
		if constexpr (tAxis < 0) {
			math::detail::advance<TSrc::dimension>(aPosition, extent);
		} else {
			++math::detail::axis(aPosition, tAxis);
		}
	}

	IANE_DECL_HYBRID std::size_t chunk_begin(std::size_t aChunk) const { return aChunk * chunk_size; }

	IANE_DECL_HYBRID std::size_t chunk_end(std::size_t aChunk) const
	{
		return aChunk + 1 == chunks ? length : (aChunk + 1) * chunk_size;
	}
};

// Choose whole lines or chunks without changing the operation's result contract.
template<class TPolicy>
std::size_t sequence_chunk_size(std::size_t aLines, std::size_t aLength, bool aReduction, TPolicy aPolicy)
{
	const auto whole_line = std::max<std::size_t>(1, aLength);
	if constexpr (std::same_as<TPolicy, cpu_policy>) {
		if (aPolicy.threads == 0 || aPolicy.grain_size == 0) {
			throw std::invalid_argument("CPU policy requires positive threads and grain size");
		}
		// Chunked scans visit each element twice, so they need more idle workers than reductions.
		const std::size_t passes = aReduction ? 1 : 2;
		if (aLines == 0 || aLines > (aPolicy.threads - 1) / passes) {
			return whole_line;
		}
		// Several chunks per worker balance the load without making the sequential carry pass long.
		constexpr std::size_t chunks_per_worker = 4;
		const auto divisor = aPolicy.threads > std::numeric_limits<std::size_t>::max() / chunks_per_worker
			? std::numeric_limits<std::size_t>::max() : aPolicy.threads * chunks_per_worker;
		const auto balanced = whole_line / divisor + (whole_line % divisor != 0);
		return std::min(whole_line, std::max(aPolicy.grain_size, balanced));
	} else {
		// Too many small tasks reduce memory locality. Too few leave the device idle.
		constexpr std::size_t target_tasks = 4096;
		if (aLines == 0 || aLines > target_tasks / 2) {
			return whole_line;
		}
		const auto chunks = target_tasks / aLines;
		const auto balanced = whole_line / chunks + (whole_line % chunks != 0);
		return std::min(whole_line, std::max<std::size_t>(128, balanced));
	}
}

// Perform one chunk or line of a sequence operation.
template<int tAxis, sequence_kind tKind, class TSrc, class TDst, class TOp, class TValue>
struct sequence_pass {
	using coord_t = typename TSrc::coord_t;

	sequence_layout<tAxis, TSrc> layout;
	TSrc source;
	TDst destination;
	typename TDst::extents_t output_extent;
	TOp op;
	TValue init;
	TValue* scratch;

	// Store one total per chunk. Scans do not need the final total of each line.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void reduce_chunk(std::size_t aTask)
	{
		const auto line = aTask / layout.chunks;
		const auto chunk = aTask % layout.chunks;
		if constexpr (tKind != sequence_kind::reduction) {
			if (chunk + 1 == layout.chunks) {
				return;
			}
		}
		const auto begin = layout.chunk_begin(chunk);
		const auto end = layout.chunk_end(chunk);
		auto position = layout.position(line, begin);
		auto total = static_cast<TValue>(source[position]);
		for (auto i = begin + 1; i < end; ++i) {
			layout.next(position);
			total = op(total, static_cast<TValue>(source[position]));
		}
		scratch[aTask] = total;
	}

	// Convert chunk totals to carries, or combine them into one reduction.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void combine(std::size_t aLine)
	{
		auto total = init;
		const auto begin = aLine * layout.chunks;
		const auto partials = layout.chunks - (tKind != sequence_kind::reduction);
		for (std::size_t i = 0; i < partials; ++i) {
			const auto partial = scratch[begin + i];
			if constexpr (tKind != sequence_kind::reduction) {
				scratch[begin + i] = total;
			}
			total = op(total, partial);
		}
		if constexpr (tKind == sequence_kind::reduction) {
			write_reduction(aLine, total);
		} else {
			scratch[begin + partials] = total;
		}
	}

	// Write one chunk from its carry. Read each element before writing so exact in-place scans are safe.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void write(std::size_t aTask)
	{
		const auto line = aTask / layout.chunks;
		const auto chunk = aTask % layout.chunks;
		const auto begin = layout.chunk_begin(chunk);
		const auto end = layout.chunk_end(chunk);
		auto total = scratch ? scratch[aTask] : init;
		if (begin < end) {
			auto position = layout.position(line, begin);
			for (auto i = begin;;) {
				if constexpr (tKind == sequence_kind::exclusive) {
					if (i + 1 == end) {
						destination[position] = total;
						break;
					}
					const auto value = static_cast<TValue>(source[position]);
					destination[position] = total;
					total = op(total, value);
				} else {
					total = op(total, static_cast<TValue>(source[position]));
					if constexpr (tKind == sequence_kind::inclusive) {
						destination[position] = total;
					}
				}
				if (++i == end) {
					break;
				}
				layout.next(position);
			}
		}
		if constexpr (tKind == sequence_kind::reduction) {
			write_reduction(line, total);
		}
	}

	// Store each chunk total in its final output element. That source element is not read again.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void reduce_to_chunk_end(std::size_t aTask)
	{
		const auto line = aTask / layout.chunks;
		const auto chunk = aTask % layout.chunks;
		const auto end = layout.chunk_end(chunk);
		auto i = layout.chunk_begin(chunk);
		auto position = layout.position(line, i);
		auto total = static_cast<TValue>(source[position]);
		while (++i < end) {
			layout.next(position);
			total = op(total, static_cast<TValue>(source[position]));
		}
		destination[position] = total;
	}

	// Turn the stored chunk totals into the complete prefixes of those elements.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void combine_chunk_ends(std::size_t aLine)
	{
		auto total = init;
		for (std::size_t chunk = 0; chunk < layout.chunks; ++chunk) {
			const auto position = layout.position(aLine, layout.chunk_end(chunk) - 1);
			total = op(total, static_cast<TValue>(destination[position]));
			destination[position] = total;
		}
	}

	// Write all elements before the completed chunk end, starting with the preceding chunk's prefix.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void scan_before_chunk_end(std::size_t aTask)
	{
		const auto line = aTask / layout.chunks;
		const auto chunk = aTask % layout.chunks;
		const auto begin = layout.chunk_begin(chunk);
		const auto end = layout.chunk_end(chunk) - 1;
		if (begin == end) {
			return;
		}
		auto total = init;
		if (chunk > 0) {
			total = static_cast<TValue>(destination[layout.position(line, begin - 1)]);
		}
		auto position = layout.position(line, begin);
		for (auto i = begin;;) {
			total = op(total, static_cast<TValue>(source[position]));
			destination[position] = total;
			if (++i == end) {
				break;
			}
			layout.next(position);
		}
	}

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void write_reduction(std::size_t aLine, TValue aTotal)
	{
		if constexpr (tAxis < 0 || TSrc::dimension == 1) {
			destination[0] = aTotal;
		} else {
			destination[math::detail::coordinate_at<TDst::dimension, typename TDst::coord_t>(
				aLine, output_extent)] = aTotal;
		}
	}
};

enum class sequence_stage { totals, carries, output, end_totals, end_prefixes, interior };

// Adapt each pass to a traversal callback shared by the CPU and CUDA schedulers.
template<sequence_stage tStage, class TPass>
struct sequence_task {
	TPass pass;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex)
	{
		if constexpr (tStage == sequence_stage::totals) {
			pass.reduce_chunk(aIndex);
		} else if constexpr (tStage == sequence_stage::carries) {
			pass.combine(aIndex);
		} else if constexpr (tStage == sequence_stage::output) {
			pass.write(aIndex);
		} else if constexpr (tStage == sequence_stage::end_totals) {
			pass.reduce_to_chunk_end(aIndex);
		} else if constexpr (tStage == sequence_stage::end_prefixes) {
			pass.combine_chunk_ends(aIndex);
		} else {
			pass.scan_before_chunk_end(aIndex);
		}
	}
};

// Scan adjacent lines together so CPU work follows the first, usually contiguous, axis.
template<int tAxis, class TPass>
struct sequence_group_task {
	TPass pass;
	std::size_t width;
	std::size_t group_size;
	std::size_t groups;

	void operator()(std::size_t aTask)
	{
		using value_t = decltype(pass.init);
		const auto first = (aTask % groups) * group_size;
		const auto count = std::min(group_size, width - first);
		auto row = pass.layout.position((aTask / groups) * width + first, 0);
		for (std::size_t i = 0; i < pass.layout.length; ++i, pass.layout.next(row)) {
			auto position = row;
			auto previous = row;
			if (i > 0) {
				--math::detail::axis(previous, tAxis);
			}
			for (std::size_t line = 0; line < count; ++line) {
				const auto total = i == 0 ? pass.init : static_cast<value_t>(pass.destination[previous]);
				pass.destination[position] = pass.op(total, static_cast<value_t>(pass.source[position]));
				++math::detail::axis(position, 0);
				++math::detail::axis(previous, 0);
			}
		}
	}
};

// Retain shape and chunking independently of the prototype views' storage.
template<int tAxis, sequence_kind tKind, class TSrc, class TDst, class TOp, class TValue, class TPolicy>
struct sequence_state {
	// A readable inclusive output can hold all intermediate values.
	static constexpr bool uses_destination =
		tKind == sequence_kind::inclusive && concepts::ReadableView<TDst>;

	sequence_layout<tAxis, TSrc> layout;
	typename TDst::extents_t output_extent;
	TOp op;
	TValue init;

	std::size_t scratch_bytes() const
	{
		if (uses_destination || layout.chunks == 1) {
			return 0;
		}
		const auto tasks = task_count();
		if (tasks > std::numeric_limits<std::size_t>::max() / sizeof(TValue)) {
			throw std::overflow_error("Sequence scratch size overflows");
		}
		return tasks * sizeof(TValue);
	}

	auto run(TSrc aSource, TDst aDestination, scratch_space<TPolicy>& aScratch, TPolicy aPolicy)
	{
		check_extent<TSrc>(aSource.dimensions(), layout.extent);
		check_extent<TDst>(aDestination.dimensions(), output_extent);
		using pass_t = sequence_pass<tAxis, tKind, TSrc, TDst, TOp, TValue>;
		auto* scratch = static_cast<TValue*>(aScratch.bytes(scratch_bytes(), alignof(TValue)));
		const pass_t pass{layout, aSource, aDestination, output_extent, op, init, scratch};
		if constexpr (std::same_as<TPolicy, cpu_policy>) {
			// A traversal coordinate now represents a whole chunk or line.
			aPolicy.grain_size = 1;
		}
		if constexpr (uses_destination) {
			if (layout.chunks > 1) {
				visit<sequence_stage::end_totals>(pass, task_count(), aPolicy);
				visit<sequence_stage::end_prefixes>(pass, layout.lines, aPolicy);
				return visit<sequence_stage::interior>(pass, task_count(), aPolicy);
			}
			if constexpr (tAxis > 0 && std::same_as<TPolicy, cpu_policy>) {
				return visit_groups(pass, aPolicy);
			}
		} else if (layout.chunks > 1) {
			visit<sequence_stage::totals>(pass, task_count(), aPolicy);
			const auto result = visit<sequence_stage::carries>(pass, layout.lines, aPolicy);
			if constexpr (tKind == sequence_kind::reduction) {
				return result;
			}
		}
		return visit<sequence_stage::output>(pass, task_count(), aPolicy);
	}

	template<class TView>
	static void check_extent(typename TView::extents_t aActual, typename TView::extents_t aExpected)
	{
		for (int i = 0; i < TView::dimension; ++i) {
			if (math::detail::axis(aActual, i) != math::detail::axis(aExpected, i)) {
				throw std::invalid_argument("Sequence views must match the prepared shape");
			}
		}
	}

private:
	std::size_t task_count() const { return layout.lines * layout.chunks; }

	template<sequence_stage tStage, class TPass>
	static auto visit(const TPass& aPass, std::size_t aTasks, TPolicy aPolicy)
	{
		return visit_coordinates(sequence_domain<TPolicy>{aTasks}, sequence_task<tStage, TPass>{aPass}, aPolicy);
	}

	template<class TPass>
	auto visit_groups(const TPass& aPass, TPolicy aPolicy) const
	{
		if (layout.lines == 0) {
			return visit<sequence_stage::output>(aPass, 0, aPolicy);
		}
		const auto width = static_cast<std::size_t>(math::detail::axis(layout.extent, 0));
		const auto outer = layout.lines / width;
		// Give each worker a contiguous block. Outer slices can already provide enough work.
		// The lower bound limits false sharing; the upper bound keeps nearby rows in cache.
		constexpr std::size_t min_group = 64;
		constexpr std::size_t max_group = 4096;
		const auto requested = 1 + (aPolicy.threads - 1) / outer;
		const auto group_size = std::clamp(1 + (width - 1) / requested, min_group, max_group);
		const auto groups = 1 + (width - 1) / group_size;
		const auto tasks = outer * groups;
		return visit_coordinates(sequence_domain<TPolicy>{tasks},
			sequence_group_task<tAxis, TPass>{aPass, width, group_size, groups}, aPolicy);
	}
};

// Validate view shapes and select the work partition during preparation.
template<int tAxis, sequence_kind tKind, class TOp, class TValue>
struct sequence_algorithm {
	TOp op;
	TValue init;

	template<concepts::ReadableView TSrc, concepts::ViewDomain TDst, class TPolicy>
	requires concepts::WritableView<TDst, TValue> && concepts::SameViewBackend<TSrc, TDst> &&
		std::same_as<TPolicy, view_policy<TSrc>> && std::same_as<TPolicy, view_policy<TDst>> &&
		std::same_as<typename TDst::value_type, TValue> &&
		std::convertible_to<typename TSrc::value_type, TValue> &&
		std::is_trivially_copyable_v<TValue> && (alignof(TValue) <= alignof(std::max_align_t)) &&
		std::is_invocable_r_v<TValue, TOp&, TValue, TValue> && (tAxis < TSrc::dimension) &&
		(TDst::dimension == (tKind != sequence_kind::reduction ? TSrc::dimension :
			(tAxis < 0 || TSrc::dimension == 1 ? 1 : TSrc::dimension - 1)))
	auto prepare(TSrc aSource, TDst aDestination, TPolicy aPolicy) const
	{
		using namespace math::detail;
		const typename TSrc::extents_t extent = aSource.dimensions();
		const auto count = element_count<TSrc::dimension>(extent);
		typename TDst::extents_t expected{};
		std::size_t lines = 1;
		auto length = count;
		if constexpr (tAxis >= 0) {
			length = axis(extent, tAxis);
			auto line_extent = extent;
			axis(line_extent, tAxis) = 1;
			if (count != 0 || tKind == sequence_kind::reduction) {
				lines = element_count<TSrc::dimension>(line_extent);
			} else {
				lines = 0;
			}
		}
		if constexpr (tKind != sequence_kind::reduction) {
			for (int i = 0; i < TSrc::dimension; ++i) {
				axis(expected, i) = axis(extent, i);
			}
			if (count == 0) {
				lines = 0;
			}
		} else if constexpr (tAxis < 0 || TSrc::dimension == 1) {
			axis(expected, 0) = 1;
		} else {
			for (int i = 0; i < TDst::dimension; ++i) {
				axis(expected, i) = axis(extent, i + (i >= tAxis));
			}
		}
		using state_t = sequence_state<tAxis, tKind, TSrc, TDst, TOp, TValue, TPolicy>;
		state_t::template check_extent<TDst>(aDestination.dimensions(), expected);
		const auto chunk_size = sequence_chunk_size(lines, length,
			tKind == sequence_kind::reduction, aPolicy);
		const auto chunks = length == 0 || lines == 0 ? 1 : 1 + (length - 1) / chunk_size;
		return state_t{{extent, lines, length, chunk_size, chunks}, expected, op, init};
	}
};

// Run an operation that is guaranteed not to need scratch.
template<class TAlgorithm, class TSrc, class TDst, class TPolicy>
auto run_sequence(TAlgorithm aAlgorithm, TSrc aSource, TDst aDestination, TPolicy aPolicy)
{
	auto state = aAlgorithm.prepare(aSource, aDestination, aPolicy);
	static_assert(decltype(state)::uses_destination);
	scratch_space<TPolicy> scratch(nullptr, 0);
	return state.run(aSource, aDestination, scratch, aPolicy);
}

} // namespace iane::detail
