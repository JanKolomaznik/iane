#pragma once

#include <iane/math/coord_traits.hpp>
#include <iane/view/procedural.hpp>

namespace iane {
namespace detail {

// Carry the logical crop and translate reads, including its inherited surroundings.
template<procedural_domain TView>
struct bordered_subimage_view : procedural_backend<concepts::HostView<TView>> {
	using value_type = typename TView::value_type;
	using coord_t = typename TView::coord_t;
	using extents_t = typename TView::extents_t;
	static constexpr int dimension = TView::dimension;

	TView source;
	coord_t corner;
	extents_t size;
	coord_t read_origin;
	extents_t read_extent;

	/// Return the logical extent of the crop.
	IANE_DECL_HYBRID extents_t dimensions() const { return size; }
	/// Return the lower bound of the readable box in crop coordinates.
	IANE_DECL_HYBRID coord_t readable_origin() const { return read_origin; }
	/// Return the extent of the readable box, including the surroundings.
	IANE_DECL_HYBRID extents_t readable_extent() const { return read_extent; }

	/// Read by value. The coordinate must be inside the readable box.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID value_type operator[](coord_t aPosition) const
	{
		for (int axis = 0; axis < dimension; ++axis) {
			math::detail::axis(aPosition, axis) += math::detail::axis(corner, axis);
		}
		return source[aPosition];
	}
};

// Represent a readable box in the local coordinates of its view.
template<class TView>
struct view_readable_box {
	typename TView::coord_t origin;
	typename TView::extents_t extent;
};

IANE_CUDA_HD_WARNING_DISABLE
template<concepts::ReadableView TView>
IANE_DECL_HYBRID auto readable_box(const TView& aView)
{
	return view_readable_box<TView>{{}, aView.dimensions()};
}

template<class TView>
IANE_DECL_HYBRID auto readable_box(const bordered_subimage_view<TView>& aView)
{
	return view_readable_box<bordered_subimage_view<TView>>{
		aView.readable_origin(), aView.readable_extent()};
}

} // namespace detail

/**
 * @brief Borrow a read-only crop while retaining the source's readable surroundings.
 * @param aSource Readable CPU or CUDA view granting access to the surrounding pixels.
 * @param aCorner Crop origin within the logical source domain.
 * @param aSize Logical extent to traverse, which may be empty.
 * @return A view whose reads and locator positions use crop-local coordinates.
 * @throws std::invalid_argument If the crop lies outside the logical source domain.
 *
 * Direct reads must be inside the readable box. A discrete image locator uses
 * the box for its border rule. Nested bordered crops translate the inherited
 * box. The source storage must remain alive through completion.
 */
template<concepts::ReadableView TView>
requires detail::procedural_domain<TView> &&
	std::same_as<typename TView::coord_t, typename math::dim_traits<TView::dimension>::coord_t> &&
	std::same_as<typename TView::extents_t, typename math::dim_traits<TView::dimension>::extents_t>
auto bordered_subview(TView aSource, const typename TView::coord_t& aCorner,
	const typename TView::extents_t& aSize)
{
	using math::detail::axis;
	const typename TView::extents_t extent = aSource.dimensions();
	auto box = detail::readable_box(aSource);
	for (int i = 0; i < TView::dimension; ++i) {
		const auto corner = axis(aCorner, i);
		const auto size = axis(aSize, i);
		if (corner < 0 || size < 0 || corner > axis(extent, i) || size > axis(extent, i) - corner) {
			throw std::invalid_argument("Bordered crop lies outside the source domain");
		}
		axis(box.origin, i) -= corner;
	}
	return detail::bordered_subimage_view<TView>{{}, aSource, aCorner, aSize, box.origin, box.extent};
}

} // namespace iane
