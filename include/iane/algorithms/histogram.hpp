#pragma once

#include <iane/algorithms/copy.hpp>
#include <iane/view/procedural.hpp>

#include <atomic>
#include <cstdint>
#include <limits>
#include <vector>

namespace iane {
namespace detail {

template<class TCount>
concept histogram_counter = std::same_as<TCount, unsigned int> || std::same_as<TCount, std::uint64_t>;

template<histogram_counter TCount>
void merge_histogram_count(TCount& aTotal, TCount aPartial)
{
	if (aPartial > std::numeric_limits<TCount>::max() - aTotal) {
		throw std::overflow_error("Histogram bin exceeds counter capacity");
	}
	aTotal += aPartial;
}

template<class TSource, class TBins, class TBin>
cpu_execution histogram_cpu(TSource aSource, TBins aBins, TBin aBin,
	std::size_t aCount, std::size_t aBinCount, cpu_policy aPolicy)
{
	using counter_t = typename TBins::value_type;
	const auto workers = cpu_worker_count(aCount, aPolicy);
	for (std::size_t i = 0; i < aBinCount; ++i) {
		aBins[static_cast<int>(i)] = counter_t{0};
	}

	// Bound total scratch, with padding to keep nearby workers' hot bins apart.
	constexpr std::size_t scratch_limit = 1024 * 1024;
	const auto stride = aBinCount + 64 / sizeof(counter_t);
	const bool use_local = workers > 1 && aBinCount != 0 &&
		stride <= scratch_limit / sizeof(counter_t) / workers;
	std::vector<counter_t> local(use_local ? workers * stride : 0);
	auto visit = [=, &local](const typename TSource::coord_t& aPosition, std::size_t aWorker) mutable {
		const auto index = static_cast<std::uintmax_t>(aBin(aSource[aPosition]));
		if (index < aBinCount) {
			if (use_local) {
				++local[aWorker * stride + index];
			} else if (workers == 1) {
				++aBins[static_cast<int>(index)];
			} else {
				std::atomic_ref<counter_t>(aBins[static_cast<int>(index)]).fetch_add(1, std::memory_order_relaxed);
			}
		}
	};
	visit_cpu_coordinates<TSource, true>(aSource.dimensions(), aCount, workers, aPolicy, visit);
	if (use_local) {
		for (std::size_t worker = 0; worker < workers; ++worker) {
			for (std::size_t index = 0; index < aBinCount; ++index) {
				merge_histogram_count(aBins[static_cast<int>(index)], local[worker * stride + index]);
			}
		}
	}
	return {};
}

#if defined(__CUDACC__)
// Increment a device bin using the existing unsigned int CUDA atomic path.
template<class TSource, class TBins, class TBin>
struct histogram_visit {
	TSource source;
	TBins bins;
	TBin bin;
	std::size_t size;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(const typename TSource::coord_t& aPosition)
	{
#if defined(__CUDA_ARCH__)
		const auto index = static_cast<std::uintmax_t>(bin(source[aPosition]));
		if (index < size) {
			atomicAdd(&bins[static_cast<int>(index)], 1u);
		}
#endif
	}
};
#endif

// Read the cumulative counts and derive one normalized equalization entry.
template<class TCdf>
struct equalization_pixel {
	TCdf cdf;
	int size;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID float operator()(int aIndex) const
	{
		const auto total = cdf[size - 1];
		int first = 0;
		int last = size - 1;
		while (first < last) {
			const auto middle = first + (last - first) / 2;
			if (cdf[middle] == 0) {
				first = middle + 1;
			} else {
				last = middle;
			}
		}
		const auto minimum = cdf[first];
		if (total == minimum) {
			return size > 1 ? static_cast<float>(aIndex) / (size - 1) : 0.0f;
		}
		return aIndex < first ? 0.0f : static_cast<float>(cdf[aIndex] - minimum) / (total - minimum);
	}
};

// Evaluate a lookup without materializing the source or the remapped image.
template<class TSource, class TTable, class TBin>
struct lookup_pixel {
	TSource source;
	TTable table;
	TBin bin;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID typename TTable::value_type operator()(const typename TSource::coord_t& aPosition) const
	{
		return table[bin(source[aPosition])];
	}
};

} // namespace detail

/**
 * @brief Replace the counts in a 1D histogram, including zeroing bins for empty input.
 * CPU accepts unsigned int and std::uint64_t. CUDA accepts unsigned int.
 * Supporting CUDA std::uint64_t requires a device atomic increment for that
 * representation, which may differ from CUDA's unsigned long long overload.
 * @param aSource Readable input, disjoint from the bins.
 * @param aBins Distinct counters on the source backend, aligned for atomic access
 * when using CUDA or parallel CPU.
 * @param aBin Pure integral bin mapper. Out-of-range indices are ignored.
 * @param aPolicy Backend scheduling and stream policy.
 * @return Completion handle. Keep storage alive through completion.
 * @throws std::overflow_error If the source element count exceeds counter capacity.
 */
template<concepts::ReadableView TSource, concepts::ViewDomain TBins, class TBin>
requires concepts::SameViewBackend<TSource, TBins> && (TBins::dimension == 1) &&
	std::same_as<typename TBins::coord_t, int> &&
	std::integral<std::invoke_result_t<TBin&, typename TSource::value_type>> &&
	detail::histogram_counter<typename TBins::value_type> &&
	requires(TBins aBins) { { aBins[0] } -> std::same_as<typename TBins::value_type&>; }
auto histogram(TSource aSource, TBins aBins, TBin aBin, view_policy<TBins> aPolicy = {})
{
	const auto count = math::detail::element_count<TSource::dimension>(aSource.dimensions());
	using counter_t = typename TBins::value_type;
	if (count > std::numeric_limits<counter_t>::max()) {
		throw std::overflow_error("Histogram source exceeds counter capacity");
	}
	const auto size = math::detail::element_count<1>(aBins.dimensions());
	if constexpr (std::same_as<view_policy<TBins>, cpu_policy> && concepts::HostView<TBins>) {
		return detail::histogram_cpu(aSource, aBins, aBin, count, size, aPolicy);
	}
#if defined(__CUDACC__)
	else if constexpr (std::same_as<counter_t, unsigned int>) {
		copy(constant_view(aBins, 0u), aBins, aPolicy);
		return detail::visit_coordinates(aSource,
			detail::histogram_visit<TSource, TBins, TBin>{aSource, aBins, aBin, size}, aPolicy);
	} else {
		static_assert(std::same_as<counter_t, unsigned int>,
			"CUDA histogram requires unsigned int bins; std::uint64_t bins are supported on CPU");
	}
#else
	else {
		static_assert(concepts::HostView<TBins>, "Device histogram requires CUDA compilation");
	}
#endif
}

/**
 * @brief Build a normalized float lookup table from a nondecreasing unsigned CDF.
 * @pre Both views have the same extent and backend and disjoint storage.
 * @return Completion handle. Empty and single-bin distributions use an identity ramp.
 */
template<concepts::ReadableView TCdf, concepts::ViewDomain TLut>
requires concepts::TransformViews<TCdf, TLut> && (TCdf::dimension == 1) &&
	std::same_as<typename TCdf::coord_t, int> &&
	std::same_as<typename TCdf::value_type, unsigned int> &&
	std::same_as<typename TLut::value_type, float>
auto equalization_lut(TCdf aCdf, TLut aLut, view_policy<TLut> aPolicy = {})
{
	return copy(generate_view(aCdf, detail::equalization_pixel<TCdf>{aCdf, aCdf.dimensions()}), aLut, aPolicy);
}

/**
 * @brief Borrow a lazy remapping of the source through a 1D table.
 * @pre Mapped indices are in range. Both operands share a backend and
 * their storage remains valid through evaluation and completion.
 */
template<concepts::ReadableView TSource, concepts::ReadableView TTable, class TBin>
requires concepts::SameViewBackend<TSource, TTable> && (TTable::dimension == 1)
auto lookup_view(TSource aSource, TTable aTable, TBin aBin)
{
	return generate_view(aSource, detail::lookup_pixel<TSource, TTable, TBin>{aSource, aTable, aBin});
}

} // namespace iane
