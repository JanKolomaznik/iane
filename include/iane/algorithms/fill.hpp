#pragma once

#include <iane/algorithms/for_each.hpp>

namespace iane {
namespace detail {

// Assign a captured value directly to each indexed reference or writable proxy.
template<class TView, class TValue>
struct fill_visitor {
	TView destination;
	TValue value;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(const typename TView::coord_t& aPosition) const
	{
		destination[aPosition] = value;
	}
};

} // namespace detail

/**
 * @brief Assign a value to every element of a writable view.
 * @tparam TView Destination view; its type determines rank and backend.
 * @tparam TValue Copyable value assignable to the destination elements.
 * @param aDestination Non-owning destination, including strided views and subviews.
 * @param aValue Value captured by copy before traversal; normal assignment conversions apply.
 * @param aPolicy Backend-specific scheduling options.
 * @return An already-completed CPU handle or an asynchronous CUDA handle.
 * @throws std::invalid_argument If extents are negative or CPU scheduling is invalid.
 * @pre Distinct coordinates must address distinct writable elements. Storage must
 * remain valid until completion. CUDA requires device-compatible copying and assignment.
 *
 * Empty views perform no assignments. Only elements inside the view are modified.
 * No image allocation, transfer, or CUDA synchronization is performed. CPU assignment
 * exceptions propagate after workers finish and may leave partially filled output.
 */
template<concepts::ViewDomain TView, class TValue>
requires concepts::WritableView<TView, const TValue&> && std::copy_constructible<TValue>
auto fill(TView aDestination, TValue aValue, view_policy<TView> aPolicy = {})
{
	return detail::visit_coordinates(aDestination,
		detail::fill_visitor<TView, TValue>{aDestination, aValue}, aPolicy);
}

} // namespace iane
