#pragma once

#include <iane/algorithms/detail/atomic.hpp>
#include <iane/algorithms/fill.hpp>

namespace iane {
namespace detail {

// Set the shared result when a source element satisfies the predicate.
template<class TPredicate, class TResult>
struct any_of_visitor {
	TPredicate predicate;
	TResult result;

	IANE_CUDA_HD_WARNING_DISABLE
	template<class TValue, class TPosition>
	IANE_DECL_HYBRID void operator()(const TValue& aValue, const TPosition&)
	{
		if (predicate(aValue)) {
			atomic_store(result[typename TResult::coord_t{}], 1);
		}
	}
};

} // namespace detail

/**
 * @brief Check whether a predicate is true for any source element.
 * @tparam TSrc Readable source view, including expressions and strided views.
 * @tparam TPredicate Copyable pure predicate, callable on the selected backend.
 * @tparam TResult Integer memory view on the same backend.
 * @param aSource Source elements.
 * @param aPredicate Predicate evaluated for every element in unspecified order.
 * @param[out] aResult View with exactly one element. Receives 1 for a match and 0 otherwise.
 * @param aPolicy Backend-specific scheduling options.
 * @return An already-completed CPU handle or an asynchronous CUDA handle.
 * @throws std::invalid_argument If @p aResult does not contain exactly one element,
 * source extents are negative, or CPU scheduling is invalid.
 * @pre Source and result storage must be disjoint and remain valid through completion.
 *
 * An empty source writes 0. No image storage, scratch, transfer, or implicit
 * synchronization is used. CPU scheduling may allocate worker bookkeeping.
 * CPU predicate exceptions propagate and leave the result unspecified.
 */
template<concepts::ReadableView TSrc, class TPredicate, concepts::MemoryView TResult>
requires concepts::SameViewBackend<TSrc, TResult> && concepts::WritableView<TResult, int> &&
	std::same_as<typename TResult::value_type, int> &&
	std::predicate<TPredicate&, const typename TSrc::value_type&>
auto any_of(TSrc aSource, TPredicate aPredicate, TResult aResult, view_policy<TSrc> aPolicy = {})
{
	if (math::detail::element_count<TResult::dimension>(aResult.dimensions()) != 1) {
		throw std::invalid_argument("any_of requires a result view with exactly one element");
	}
	fill(aResult, 0, aPolicy);
	return for_each_position(aSource,
		detail::any_of_visitor<TPredicate, TResult>{aPredicate, aResult}, aPolicy);
}

} // namespace iane
