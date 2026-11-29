#pragma once

#include <iane/algorithms/detail/sequence.hpp>

#if defined(__CUDACC__)
#include <iane/algorithms/detail/compact_transform_cuda.hpp>
#endif

namespace iane {

template<class TRecords, class TCount>
struct collection_output;

namespace detail {

enum class compact_input { value, position, locator };

template<compact_input tInput, class TSource, class TFunction, class TBorder>
constexpr bool compact_invocable = [] {
	using position_t = const typename TSource::coord_t&;
	if constexpr (tInput == compact_input::locator) {
		return std::is_invocable_v<const TFunction&, image_locator<TSource, TBorder>>;
	} else {
		using pixel_t = decltype(std::declval<const TSource&>()[std::declval<position_t>()]);
		using read_t = std::conditional_t<std::is_reference_v<pixel_t>,
			const std::remove_reference_t<pixel_t>&, pixel_t>;
		if constexpr (tInput == compact_input::position) {
			return std::is_invocable_v<const TFunction&, read_t, position_t>;
		} else {
			return std::is_invocable_v<const TFunction&, read_t>;
		}
	}
}();

IANE_CUDA_HD_WARNING_DISABLE
template<compact_input tInput, class TSource, class TFunction, class TBorder>
requires compact_invocable<tInput, TSource, TFunction, TBorder>
IANE_DECL_HYBRID auto invoke_compact(const TSource& aSource, const TFunction& aFunction,
	const typename TSource::coord_t& aPosition, TBorder aBorder)
{
	if constexpr (tInput == compact_input::locator) {
		return aFunction(image_locator<TSource, TBorder>{aSource, aPosition, aBorder});
	} else {
		using pixel_t = decltype(aSource[aPosition]);
		using read_t = std::conditional_t<std::is_reference_v<pixel_t>,
			const std::remove_reference_t<pixel_t>&, pixel_t>;
		if constexpr (tInput == compact_input::position) {
			return aFunction(static_cast<read_t>(aSource[aPosition]), aPosition);
		} else {
			return aFunction(static_cast<read_t>(aSource[aPosition]));
		}
	}
}

// Bundle the domain and callback configuration for CPU tasks and CUDA kernels.
template<compact_input tInput, class TSource, class TPredicate, class TProjection, class TBorder>
struct compact_record_work {
	TSource source;
	TPredicate predicate;
	TProjection projection;
	[[no_unique_address]] TBorder border;
	typename TSource::extents_t extent;
	std::size_t size;

	IANE_DECL_HYBRID auto position(std::size_t aIndex) const
	{
		return math::detail::coordinate_at<TSource::dimension, typename TSource::coord_t>(aIndex, extent);
	}

	IANE_DECL_HYBRID void advance(typename TSource::coord_t& aPosition) const
	{
		math::detail::advance<TSource::dimension>(aPosition, extent);
	}

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID bool selected(const typename TSource::coord_t& aPosition) const
	{
		return invoke_compact<tInput>(source, predicate, aPosition, border);
	}

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID auto project(const typename TSource::coord_t& aPosition) const
	{
		return invoke_compact<tInput>(source, projection, aPosition, border);
	}
};

// Store the logical chunk partition and compute each chunk's exclusive end.
struct compact_partition {
	std::size_t size;
	std::size_t grain;
	std::size_t chunks;

	std::size_t end(std::size_t aBegin) const
	{
		return aBegin + std::min(grain, size - aBegin);
	}
};

template<class TWork, class TOutput>
cpu_execution compact_records_serial(const TWork& aWork, TOutput aOutput, std::size_t aCapacity)
{
	std::size_t total = 0;
	if (aWork.size != 0) {
		auto position = aWork.position(0);
		for (std::size_t i = 0; i < aWork.size; ++i, aWork.advance(position)) {
			if (aWork.selected(position)) {
				if (total < aCapacity) {
					aOutput.records[total] = aWork.project(position);
				}
				++total;
			}
		}
	}
	aOutput.count[0] = total;
	return {};
}

inline std::size_t scan_compact_chunks(std::size_t* aOffsets, std::size_t aChunks)
{
	std::size_t total = 0;
	for (std::size_t i = 0; i < aChunks; ++i) {
		const auto count = aOffsets[i];
		aOffsets[i] = total;
		total += count;
	}
	return total;
}

template<class TWork>
std::size_t select_record_chunk(const TWork& aWork, compact_partition aPartition,
	std::size_t aChunk, unsigned char* aFlags)
{
	const auto begin = aChunk * aPartition.grain;
	const auto end = aPartition.end(begin);
	auto position = aWork.position(begin);
	std::size_t count = 0;
	for (auto i = begin; i < end; ++i, aWork.advance(position)) {
		aFlags[i] = static_cast<unsigned char>(aWork.selected(position));
		count += aFlags[i];
	}
	return count;
}

template<class TWork, class TRecords>
void place_record_chunk(const TWork& aWork, TRecords aRecords, compact_partition aPartition,
	std::size_t aChunk, std::size_t aTarget, std::size_t aCapacity, const unsigned char* aFlags)
{
	if (aTarget >= aCapacity) {
		return;
	}
	const auto begin = aChunk * aPartition.grain;
	const auto end = aPartition.end(begin);
	auto position = aWork.position(begin);
	for (auto i = begin; i < end && aTarget < aCapacity; ++i, aWork.advance(position)) {
		if (aFlags[i]) {
			aRecords[aTarget++] = aWork.project(position);
		}
	}
}

template<class TWork, class TOutput>
cpu_execution compact_records_parallel(TWork aWork, TOutput aOutput, compact_partition aPartition,
	std::size_t aCapacity, unsigned char* aFlags, std::size_t* aOffsets, cpu_policy aPolicy)
{
	aPolicy.grain_size = 1;
	const sequence_domain<cpu_policy> domain{aPartition.chunks};
	visit_coordinates(domain, [=](std::size_t aChunk) {
		aOffsets[aChunk] = select_record_chunk(aWork, aPartition, aChunk, aFlags);
	}, aPolicy);
	aOutput.count[0] = scan_compact_chunks(aOffsets, aPartition.chunks);
	if (aCapacity == 0) {
		return {};
	}
	return visit_coordinates(domain, [=](std::size_t aChunk) {
		place_record_chunk(aWork, aOutput.records, aPartition, aChunk, aOffsets[aChunk], aCapacity, aFlags);
	}, aPolicy);
}

template<class TOutput>
std::size_t record_capacity(const TOutput& aOutput)
{
	if (math::detail::element_count<1>(aOutput.count.dimensions()) != 1) {
		throw std::invalid_argument("Compaction count requires an extent-one view");
	}
	return math::detail::element_count<1>(aOutput.records.dimensions());
}

inline std::size_t compact_scratch_add(std::size_t aLeft, std::size_t aRight)
{
	if (aLeft > std::numeric_limits<std::size_t>::max() - aRight) {
		throw std::overflow_error("Record compaction scratch size overflows");
	}
	return aLeft + aRight;
}

inline std::size_t compact_offset_bytes(std::size_t aEntries)
{
	if (aEntries > std::numeric_limits<std::size_t>::max() / sizeof(std::size_t)) {
		throw std::overflow_error("Record compaction offsets size overflows");
	}
	return aEntries * sizeof(std::size_t);
}

template<class TPolicy>
compact_partition plan_compact_partition(std::size_t aSize, TPolicy aPolicy)
{
#if defined(__CUDACC__)
	if constexpr (std::same_as<TPolicy, cuda_policy>) {
		return {aSize, compact_tile_size, compact_tiles(aSize)};
	} else
#endif
	{
		if (aPolicy.threads == 0 || aPolicy.grain_size == 0) {
			throw std::invalid_argument("CPU policy requires positive threads and grain size");
		}
		const auto grain = aPolicy.threads == 1 ? std::max<std::size_t>(aSize, 1) : aPolicy.grain_size;
		return {aSize, grain, aSize == 0 ? 0 : 1 + (aSize - 1) / grain};
	}
}

template<class TPolicy>
std::size_t compact_offset_entries(std::size_t aChunks)
{
#if defined(__CUDACC__)
	if constexpr (std::same_as<TPolicy, cuda_policy>) {
		auto entries = aChunks;
		while (aChunks > compact_tile_size) {
			aChunks = compact_tiles(aChunks);
			entries = compact_scratch_add(entries, aChunks);
		}
		return entries;
	}
#endif
	return aChunks <= 1 ? 0 : aChunks;
}

// Keep the prepared configuration and partition, independent of the borrowed buffers.
template<compact_input tInput, class TSource, class TOutput, class TPredicate, class TProjection, class TPolicy, class TBorder>
struct compact_record_state {
	typename TSource::extents_t extent;
	compact_partition partition;
	TPredicate predicate;
	TProjection projection;
	[[no_unique_address]] TBorder border;

	std::size_t scratch_bytes() const
	{
		const auto entries = compact_offset_entries<TPolicy>(partition.chunks);
		return entries == 0 ? 0 : compact_scratch_add(compact_offset_bytes(entries), partition.size);
	}

	auto run(TSource aSource, TOutput aOutput, scratch_space<TPolicy>& aScratch, TPolicy aPolicy)
	{
		const typename TSource::extents_t actual = aSource.dimensions();
		for (int i = 0; i < TSource::dimension; ++i) {
			if (math::detail::axis(actual, i) != math::detail::axis(extent, i)) {
				throw std::invalid_argument("Compaction source must match the prepared shape");
			}
		}
		const auto capacity = record_capacity(aOutput);
		const compact_record_work<tInput, TSource, TPredicate, TProjection, TBorder> work{
			aSource, predicate, projection, border, extent, partition.size};
		if constexpr (std::same_as<TPolicy, cpu_policy>) {
			if (partition.chunks <= 1 ||
				cpu_worker_count(partition.chunks, cpu_policy{aPolicy.threads, 1, aPolicy.executor}) <= 1) {
				return compact_records_serial(work, aOutput, capacity);
			}
		}
		const auto entries = compact_offset_entries<TPolicy>(partition.chunks);
		auto* offsets = static_cast<std::size_t*>(aScratch.bytes(compact_offset_bytes(entries), alignof(std::size_t)));
		auto* flags = static_cast<unsigned char*>(aScratch.bytes(partition.size, 1));
		if constexpr (std::same_as<TPolicy, cpu_policy>) {
			return compact_records_parallel(work, aOutput, partition, capacity, flags, offsets, aPolicy);
#if defined(__CUDACC__)
		} else {
			return compact_records_cuda(work, aOutput, capacity, flags, offsets, aPolicy);
#endif
		}
	}
};

// Validate prototype views and bind a pair of callbacks to prepared compaction.
template<compact_input tInput, class TPredicate, class TProjection, class TBorder = border_mode>
struct compact_record_algorithm {
	TPredicate predicate;
	TProjection projection;
	[[no_unique_address]] TBorder border;

	template<concepts::ReadableView TSource, concepts::ViewDomain TRecords, concepts::ViewDomain TCount,
		class TPolicy>
	requires (TRecords::dimension == 1 && TCount::dimension == 1) &&
		concepts::WritableView<TCount> && std::same_as<typename TCount::value_type, std::size_t> &&
		std::is_trivially_copyable_v<typename TRecords::value_type> &&
		(alignof(typename TRecords::value_type) <= alignof(std::max_align_t)) &&
		concepts::SameViewBackend<TSource, TRecords> && concepts::SameViewBackend<TSource, TCount> &&
		std::same_as<TPolicy, view_policy<TSource>> && std::same_as<TPolicy, view_policy<TRecords>> &&
		std::same_as<TPolicy, view_policy<TCount>> &&
		requires(const TSource& aSource, const TRecords& aRecords, const TPredicate& aPredicate,
			const TProjection& aProjection, const typename TSource::coord_t& aPosition, TBorder aBorder) {
			{ invoke_compact<tInput>(aSource, aPredicate, aPosition, aBorder) } ->
				std::convertible_to<bool>;
			aRecords[typename TRecords::coord_t{}] =
				invoke_compact<tInput>(aSource, aProjection, aPosition, aBorder);
		}
	auto prepare(TSource aSource, collection_output<TRecords, TCount> aOutput, TPolicy aPolicy) const
	{
		record_capacity(aOutput);
		const typename TSource::extents_t extent = aSource.dimensions();
		const auto size = math::detail::element_count<TSource::dimension>(extent);
		const auto partition = plan_compact_partition(size, aPolicy);
		return compact_record_state<tInput, TSource, decltype(aOutput), TPredicate, TProjection, TPolicy, TBorder>{
			extent, partition, predicate, projection, border};
	}
};

} // namespace detail
} // namespace iane
