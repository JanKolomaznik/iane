#pragma once

#include <cub/block/block_scan.cuh>

namespace iane::detail {

inline constexpr unsigned int compact_tile_size = 256;

inline std::size_t compact_tiles(std::size_t aSize)
{
	return aSize == 0 ? 0 : 1 + (aSize - 1) / compact_tile_size;
}

inline unsigned int compact_grid(std::size_t aTiles)
{
	return static_cast<unsigned int>(std::min<std::size_t>(aTiles, 65535));
}

template<bool tSelect, class TWork, class TOutput>
IANE_CUDA_GLOBAL void compact_records_kernel(TWork aWork, TOutput aOutput,
	std::size_t aCapacity, unsigned char* aFlags, std::size_t* aOffsets, std::size_t aTiles)
{
	using scan_t = cub::BlockScan<unsigned int, compact_tile_size>;
	__shared__ typename scan_t::TempStorage scratch;
	for (std::size_t tile = blockIdx.x; tile < aTiles; tile += gridDim.x) {
		const auto index = tile * compact_tile_size + threadIdx.x;
		unsigned int selected = 0;
		if (index < aWork.size) {
			if constexpr (tSelect) {
				selected = aWork.selected(aWork.position(index));
				aFlags[index] = static_cast<unsigned char>(selected);
			} else {
				selected = aFlags[index];
			}
		}

		unsigned int rank, total;
		scan_t(scratch).ExclusiveSum(selected, rank, total);
		if constexpr (tSelect) {
			if (threadIdx.x == 0) {
				aOffsets[tile] = total;
			}
		} else if (selected) {
			const auto target = aOffsets[tile] + rank;
			if (target < aCapacity) {
				aOutput.records[target] = aWork.project(aWork.position(index));
			}
		}
		// All threads must finish using this tile's shared storage before reusing it.
		__syncthreads();
	}
}

// Scan one level in place, emitting one total per group into the next level.
template<class TCount>
IANE_CUDA_GLOBAL void compact_scan_kernel(std::size_t* aValues, std::size_t aSize,
	std::size_t* aNext, std::size_t aTiles, TCount aCount)
{
	using scan_t = cub::BlockScan<std::size_t, compact_tile_size>;
	__shared__ typename scan_t::TempStorage scratch;
	for (std::size_t tile = blockIdx.x; tile < aTiles; tile += gridDim.x) {
		const auto index = tile * compact_tile_size + threadIdx.x;
		const auto value = index < aSize ? aValues[index] : std::size_t{0};
		std::size_t offset, total;
		scan_t(scratch).ExclusiveSum(value, offset, total);
		if (index < aSize) {
			aValues[index] = offset;
		}
		if (threadIdx.x == 0) {
			if (aNext) {
				aNext[tile] = total;
			} else {
				aCount[0] = total;
			}
		}
		__syncthreads();
	}
}

static IANE_CUDA_GLOBAL void compact_scan_carry_kernel(std::size_t* aOffsets,
	std::size_t aSize, const std::size_t* aCarry, std::size_t aTiles)
{
	for (std::size_t tile = blockIdx.x; tile < aTiles; tile += gridDim.x) {
		const auto index = tile * compact_tile_size + threadIdx.x;
		if (index < aSize) {
			aOffsets[index] += aCarry[tile];
		}
	}
}

// Ascend to scan group totals, then propagate their offsets on the way back.
template<class TCount>
void enqueue_compact_scan(std::size_t* aValues, std::size_t aSize,
	TCount aCount, cudaStream_t aStream)
{
	const auto tiles = compact_tiles(aSize);
	if (tiles <= 1) {
		compact_scan_kernel<<<1, compact_tile_size, 0, aStream>>>(aValues, aSize, nullptr, 1, aCount);
		check_cuda(cudaGetLastError(), "Compaction top-level scan launch");
		return;
	}
	auto* next = aValues + aSize;
	compact_scan_kernel<<<compact_grid(tiles), compact_tile_size, 0, aStream>>>(
		aValues, aSize, next, tiles, aCount);
	check_cuda(cudaGetLastError(), "Compaction scan level launch");
	enqueue_compact_scan(next, tiles, aCount, aStream);
	compact_scan_carry_kernel<<<compact_grid(tiles), compact_tile_size, 0, aStream>>>(
		aValues, aSize, next, tiles);
	check_cuda(cudaGetLastError(), "Compaction scan carry launch");
}

template<class TWork, class TOutput>
cuda_execution compact_records_cuda(TWork aWork, TOutput aOutput, std::size_t aCapacity,
	unsigned char* aFlags, std::size_t* aOffsets, cuda_policy aPolicy)
{
	const auto tiles = compact_tiles(aWork.size);
	const auto grid = compact_grid(tiles);
	if (tiles != 0) {
		compact_records_kernel<true><<<grid, compact_tile_size, 0, aPolicy.stream>>>(
			aWork, aOutput, aCapacity, aFlags, aOffsets, tiles);
		check_cuda(cudaGetLastError(), "Compaction selection launch");
	}
	enqueue_compact_scan(aOffsets, tiles, aOutput.count, aPolicy.stream);
	if (tiles != 0 && aCapacity != 0) {
		compact_records_kernel<false><<<grid, compact_tile_size, 0, aPolicy.stream>>>(
			aWork, aOutput, aCapacity, aFlags, aOffsets, tiles);
		check_cuda(cudaGetLastError(), "Compaction placement launch");
	}
	return {aPolicy.stream};
}

} // namespace iane::detail
