#pragma once

#include <iane/algorithms/detail/sequence.hpp>

namespace iane {

/**
 * @brief Configure an inclusive prefix scan over the whole source, with axis 0 fastest.
 * @param aOp Pure associative operation, callable on the selected backend.
 * @param aInit Initial value, applied once before the first element.
 * @return Algorithm for execution_context::prepare with equal source and destination extents.
 *
 * The initial value determines the accumulator and destination element type.
 * Operand order is preserved. Grouping can vary, including for floating-point sums.
 * Supports strided views and readable expressions. Destination coordinates must have
 * distinct storage. Source and destination can refer to exactly the same element at
 * each coordinate; other overlap is unsupported. A readable destination needs no scratch.
 * Empty sources produce no writes. Keep view storage alive through completion.
 */
template<class TOp, class TValue>
auto inclusive_scan(TOp aOp, TValue aInit)
{
	return detail::sequence_algorithm<-1, detail::sequence_kind::inclusive, TOp, TValue>{aOp, aInit};
}

/**
 * @brief Run an inclusive prefix scan over the whole source without preparation or scratch.
 * @tparam TSrc Readable source view or expression.
 * @tparam TDst Readable and writable destination view on the same backend.
 * @tparam TOp Copyable operation type.
 * @tparam TValue Accumulator and destination element type.
 * @param aSource Source elements, with axis 0 fastest.
 * @param[out] aDestination Destination with the source extents. It also stores intermediate values.
 * @param aOp Pure associative operation, callable on the selected backend.
 * @param aInit Initial value, applied once before the first element.
 * @param aPolicy Backend-specific scheduling options.
 * @return An already-completed CPU handle or an asynchronous CUDA handle.
 * @throws std::invalid_argument If extents differ or are negative, or CPU scheduling is invalid.
 *
 * Has the same numerical and aliasing contract as the prepared form. Allocates no image or
 * scratch storage and performs no transfer. CPU scheduling may allocate worker bookkeeping.
 * CPU callback exceptions propagate and leave the output unspecified.
 */
template<concepts::ReadableView TSrc, concepts::ReadableView TDst, class TOp, class TValue>
auto inclusive_scan(TSrc aSource, TDst aDestination, TOp aOp, TValue aInit, view_policy<TDst> aPolicy = {})
{
	return detail::run_sequence(inclusive_scan(aOp, aInit), aSource, aDestination, aPolicy);
}

/**
 * @brief Configure an exclusive scan with the same numerical and aliasing contract as
 * inclusive_scan, omitting the current element. Chunked execution uses context scratch.
 */
template<class TOp, class TValue>
auto exclusive_scan(TOp aOp, TValue aInit)
{
	return detail::sequence_algorithm<-1, detail::sequence_kind::exclusive, TOp, TValue>{aOp, aInit};
}

/// Configure independent inclusive scans along axis @p tAxis, each starting at @p aInit.
template<int tAxis, class TOp, class TValue>
requires (tAxis >= 0)
auto inclusive_scan_along(TOp aOp, TValue aInit)
{
	return detail::sequence_algorithm<tAxis, detail::sequence_kind::inclusive, TOp, TValue>{aOp, aInit};
}

/**
 * @brief Run independent inclusive scans along an axis without preparation or scratch.
 * @tparam tAxis Scanned axis.
 * @tparam TSrc Readable source view or expression.
 * @tparam TDst Readable and writable destination view on the same backend.
 * @tparam TOp Copyable operation type.
 * @tparam TValue Accumulator and destination element type.
 * @param aSource Source elements.
 * @param[out] aDestination Destination with the source extents. It also stores intermediate values.
 * @param aOp Pure associative operation, callable on the selected backend.
 * @param aInit Initial value, applied once at the start of each line.
 * @param aPolicy Backend-specific scheduling options.
 * @return An already-completed CPU handle or an asynchronous CUDA handle.
 * @throws std::invalid_argument If extents differ or are negative, or CPU scheduling is invalid.
 *
 * Has the same numerical, aliasing, allocation and exception contract as the direct inclusive_scan.
 */
template<int tAxis, concepts::ReadableView TSrc, concepts::ReadableView TDst, class TOp, class TValue>
requires (tAxis >= 0 && tAxis < TSrc::dimension)
auto inclusive_scan_along(TSrc aSource, TDst aDestination, TOp aOp, TValue aInit,
	view_policy<TDst> aPolicy = {})
{
	return detail::run_sequence(inclusive_scan_along<tAxis>(aOp, aInit), aSource, aDestination, aPolicy);
}

/// Configure independent exclusive scans along axis @p tAxis, each starting at @p aInit.
template<int tAxis, class TOp, class TValue>
requires (tAxis >= 0)
auto exclusive_scan_along(TOp aOp, TValue aInit)
{
	return detail::sequence_algorithm<tAxis, detail::sequence_kind::exclusive, TOp, TValue>{aOp, aInit};
}

} // namespace iane
