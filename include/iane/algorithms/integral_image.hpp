#pragma once

#include <iane/algorithms/fill.hpp>
#include <iane/algorithms/scan.hpp>

#include <utility>

namespace iane {
namespace detail {

template<class TView>
concept integral_table = concepts::ReadableView<TView> &&
	requires(const TView& aView, const typename TView::coord_t& aCorner, const typename TView::extents_t& aSize) {
		{ aView.subview(aCorner, aSize) } -> std::same_as<TView>;
	};

// Scan axis zero from the source, then scan every remaining axis in place.
template<class TSrc, class TTable, class TOp, class TValue, int... tAxes>
auto scan_integral_axes(TSrc aSource, TTable aTable, TOp aOp, TValue aZero, view_policy<TTable> aPolicy,
	std::integer_sequence<int, tAxes...>)
{
	auto result = inclusive_scan_along<0>(aSource, aTable, aOp, aZero, aPolicy);
	((result = inclusive_scan_along<tAxes + 1>(aTable, aTable, aOp, aZero, aPolicy)), ...);
	return result;
}

// Subtract the lower half of the table difference along each remaining axis.
template<int tAxis, class TTable, class TSubtract>
struct box_difference {
	using coord_t = typename TTable::coord_t;
	using value_t = typename TTable::value_type;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID static value_t evaluate(const TTable& aTable, const coord_t& aBegin,
		const coord_t& aEnd, coord_t aCorner, const TSubtract& aSubtract)
	{
		if constexpr (tAxis == TTable::dimension) {
			return aTable[aCorner];
		} else {
			using next_t = box_difference<tAxis + 1, TTable, TSubtract>;
			math::detail::axis(aCorner, tAxis) = math::detail::axis(aEnd, tAxis);
			const auto upper = next_t::evaluate(aTable, aBegin, aEnd, aCorner, aSubtract);
			math::detail::axis(aCorner, tAxis) = math::detail::axis(aBegin, tAxis);
			const auto lower = next_t::evaluate(aTable, aBegin, aEnd, aCorner, aSubtract);
			return aSubtract(upper, lower);
		}
	}
};

} // namespace detail

/**
 * @brief Build an N-dimensional integral image with a zero border at the start of each axis.
 * @tparam TSrc Readable source view or expression.
 * @tparam TTable Readable and writable table supporting subviews on the same backend.
 * @tparam TOp Copyable accumulation type.
 * @tparam TValue Trivially copyable accumulator and table element type.
 * @param aSource Source elements, each converted to @p TValue.
 * @param[out] aTable Table whose extent is one greater than the source along every axis.
 * @param aOp Pure associative and commutative operation, callable on the selected backend.
 * @param aZero Identity value of @p aOp. Box sums also require an inverse operation.
 * @param aPolicy Backend-specific scheduling options.
 * @return An already-completed CPU handle or an asynchronous CUDA handle.
 * @throws std::invalid_argument If extents are invalid or CPU scheduling is invalid.
 * @pre Source and table storage are disjoint, distinct table coordinates have distinct
 * storage, and all views remain valid through completion.
 *
 * Table coordinate p combines source elements in the half-open box from the origin to p.
 * An empty source produces a zero table. Grouping can affect floating-point results.
 * Wrapping unsigned accumulators give exact box sums when each box sum fits in the accumulator.
 * No additional image or scratch storage is used, and no transfer or implicit synchronization is
 * performed. CPU scheduling may allocate worker bookkeeping. CPU callback exceptions propagate and
 * leave the table unspecified.
 */
template<concepts::ReadableView TSrc, detail::integral_table TTable, class TOp, class TValue>
requires concepts::TransformViews<TSrc, TTable> && concepts::WritableView<TTable, TValue> &&
	std::same_as<typename TTable::value_type, TValue>
auto integral_image(TSrc aSource, TTable aTable, TOp aOp, TValue aZero, view_policy<TTable> aPolicy = {})
{
	using coord_t = typename TTable::coord_t;
	using extents_t = typename TTable::extents_t;
	constexpr int dimension = TTable::dimension;
	const auto source_size = aSource.dimensions();
	const extents_t table_size = aTable.dimensions();
	const auto source_count = math::detail::element_count<dimension>(source_size);
	coord_t interior_begin{};
	extents_t interior_size{};
	for (int i = 0; i < dimension; ++i) {
		const auto extent = math::detail::axis(source_size, i);
		// Compare without incrementing the source extent, which could overflow.
		if (math::detail::axis(table_size, i) <= 0 || math::detail::axis(table_size, i) - 1 != extent) {
			throw std::invalid_argument("An integral image requires one extra element along every source axis");
		}
		math::detail::axis(interior_begin, i) = 1;
		math::detail::axis(interior_size, i) = extent;
	}

	auto border_size = table_size;
	math::detail::axis(border_size, 0) = 1;
	auto result = fill(aTable.subview(coord_t{}, border_size), aZero, aPolicy);
	for (int i = 1; i < dimension; ++i) {
		border_size = table_size;
		math::detail::axis(border_size, i) = 1;
		result = fill(aTable.subview(coord_t{}, border_size), aZero, aPolicy);
	}
	if (source_count != 0) {
		result = detail::scan_integral_axes(aSource, aTable.subview(interior_begin, interior_size),
			aOp, aZero, aPolicy, std::make_integer_sequence<int, dimension - 1>{});
	}
	return result;
}

/**
 * @brief Recover the accumulated value of one box from an integral image.
 * @tparam TTable Table view readable in the calling execution space.
 * @tparam TSubtract Callable inverse of the operation used to build the table.
 * @param aTable Integral image with a zero border at the start of each axis.
 * @param aBegin Inclusive lower box corner in source coordinates.
 * @param aEnd Exclusive upper box corner in source coordinates.
 * @param aSubtract Pure operation where subtract(add(a, b), b) recovers a.
 * @return Accumulated value inside the box, or zero for an empty box.
 * @pre 0 <= aBegin <= aEnd <= source extent on every axis. No bounds checks are performed.
 *
 * Reads 2^N table elements for rank N. Floating-point subtraction can introduce errors that
 * are large compared with the box sum.
 */
IANE_CUDA_HD_WARNING_DISABLE
template<concepts::ReadableView TTable, class TSubtract>
IANE_DECL_HYBRID typename TTable::value_type box_sum(const TTable& aTable,
	const typename TTable::coord_t& aBegin, const typename TTable::coord_t& aEnd, const TSubtract& aSubtract)
{
	return detail::box_difference<0, TTable, TSubtract>::evaluate(aTable, aBegin, aEnd, aEnd, aSubtract);
}

} // namespace iane
