#pragma once
/**
 * @file linear_index.hpp
 * @brief Conversion between coordinates and packed linear indices.
 */

#include <iane/config.hpp>
#include <iane/math/coord_traits.hpp>
#include <iane/math/index.hpp>

#include <cstddef>

namespace iane::math {
namespace detail {

// Rank of a coordinate: scalars address one axis, vectors one axis per component.
template<class TCoordinate>
inline constexpr int coordinate_rank = 1;

template<class TElement, int tN>
inline constexpr int coordinate_rank<vector<TElement, tN>> = tN;

} // namespace detail

/**
 * @brief Return the packed linear index of a coordinate.
 * @tparam TCoordinate `int` for rank one or `math::vector<int, N>` for rank N.
 * @param aPosition Coordinate inside the extents.
 * @param aSize Extents with the first axis changing fastest.
 * @return Index of the coordinate in a packed image with these extents.
 * @pre Every component of `aPosition` lies in `[0, aSize)` and the element
 * count of `aSize` fits in `std::size_t`. Neither is checked.
 */
template<class TCoordinate>
IANE_DECL_HYBRID std::size_t linear_index(const TCoordinate& aPosition, const TCoordinate& aSize)
{
	constexpr int rank = detail::coordinate_rank<TCoordinate>;
	std::size_t index = 0;
	for (int i = rank - 1; i >= 0; --i) {
		index = index * static_cast<std::size_t>(detail::axis(aSize, i)) +
			static_cast<std::size_t>(detail::axis(aPosition, i));
	}
	return index;
}

/**
 * @brief Return the coordinate of a packed linear index.
 * @tparam tDim Rank of the coordinate.
 * @param aIndex Index below the element count of `aSize`.
 * @param aSize Positive extents with the first axis changing fastest.
 * @return Coordinate whose `linear_index` is `aIndex`.
 * @pre `aIndex` is below the element count and every extent is positive. Neither is checked.
 */
template<int tDim>
IANE_DECL_HYBRID typename dim_traits<tDim>::coord_t coordinate_at(std::size_t aIndex,
	const typename dim_traits<tDim>::extents_t& aSize)
{
	return detail::coordinate_at<tDim, typename dim_traits<tDim>::coord_t>(aIndex, aSize);
}

} // namespace iane::math
