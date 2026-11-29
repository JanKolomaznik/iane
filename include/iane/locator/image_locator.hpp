#pragma once

#include <iane/concepts/view.hpp>
#include <iane/concepts/locator.hpp>
#include <iane/config.hpp>
#include <iane/math/index.hpp>
#include <iane/view/bordered_subview.hpp>

#include <concepts>
#include <cstdint>

namespace iane {

/// Sampling rule for coordinates outside a view.
enum class border_mode { clamp, zero };

/// Select a locator whose sample positions must fall within the readable box.
struct unchecked_t {};
/// Select direct reads with bounds assertions only when assertions are enabled.
inline constexpr unchecked_t unchecked{};

namespace detail {

template<class TBorder>
concept locator_border = std::same_as<TBorder, border_mode> || std::same_as<TBorder, unchecked_t>;

IANE_CUDA_HD_WARNING_DISABLE
template<class TView>
IANE_DECL_HYBRID typename TView::value_type read_unchecked_pixel(const TView& aSource,
	const typename TView::coord_t& aPosition, const typename TView::coord_t& aOffset)
{
#ifndef NDEBUG
	const auto box = readable_box(aSource);
#endif
	typename TView::coord_t sample{};
	for (int axis = 0; axis < TView::dimension; ++axis) {
		const auto coordinate = static_cast<std::int64_t>(math::detail::axis(aPosition, axis)) +
			math::detail::axis(aOffset, axis);
#ifndef NDEBUG
		const auto first = static_cast<std::int64_t>(math::detail::axis(box.origin, axis));
		IANE_ASSERT(coordinate >= first && coordinate - first < math::detail::axis(box.extent, axis));
#endif
		math::detail::axis(sample, axis) = coordinate;
	}
	return aSource[sample];
}

IANE_CUDA_HD_WARNING_DISABLE
template<class TView>
IANE_DECL_HYBRID typename TView::value_type read_located_pixel(const TView& aSource,
	const typename TView::coord_t& aPosition, const typename TView::coord_t& aOffset,
	const view_readable_box<TView>& aBox, border_mode aBorder)
{
	typename TView::coord_t sample{};
	for (int axis = 0; axis < TView::dimension; ++axis) {
		const auto coordinate = static_cast<std::int64_t>(math::detail::axis(aPosition, axis)) + math::detail::axis(aOffset, axis);
		const auto first = static_cast<std::int64_t>(math::detail::axis(aBox.origin, axis));
		const auto size = static_cast<std::int64_t>(math::detail::axis(aBox.extent, axis));
		const auto end = first + size;
		if (coordinate >= first && coordinate < end) {
			math::detail::axis(sample, axis) = static_cast<int>(coordinate);
		} else {
			if (aBorder == border_mode::zero || size <= 0) {
				return {};
			}
			math::detail::axis(sample, axis) = static_cast<int>(coordinate < first ? first : end - 1);
		}
	}
	return aSource[sample];
}

} // namespace detail

/**
 * @brief Read values at offsets relative to a position in a nonempty view.
 * @tparam TView A readable image view with scalar or vector coordinates.
 * @tparam TBorder A checked border mode or unchecked_t.
 *
 * The locator borrows the view's storage. The boundary is the logical view
 * extent, or the readable box for a bordered subview.
 * With unchecked_t every sampled coordinate must be within that box. The
 * locator asserts this only in builds with assertions enabled.
 */
template<concepts::ReadableView TView, detail::locator_border TBorder = border_mode>
class image_locator {
public:
	using value_type = typename TView::value_type;
	using coord_t = typename TView::coord_t;
	using offset_t = coord_t;
	static constexpr int dimension = TView::dimension;

	/// Create a locator centered on a valid position in the source view.
	IANE_DECL_HYBRID image_locator(TView aSource, coord_t aPosition, TBorder aBorder)
		: mSource(aSource), mPosition(aPosition), mBorder(aBorder) {}

	/// Return the center in source-view coordinates.
	IANE_DECL_HYBRID coord_t position() const { return mPosition; }

	/// Read a sample at a relative offset, applying the configured border rule.
	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID value_type operator[](const offset_t& aOffset) const
	{
		if constexpr (std::same_as<TBorder, unchecked_t>) {
			return detail::read_unchecked_pixel(mSource, mPosition, aOffset);
		} else {
			return detail::read_located_pixel(mSource, mPosition, aOffset, detail::readable_box(mSource), mBorder);
		}
	}

private:
	TView mSource;
	coord_t mPosition;
	[[no_unique_address]] TBorder mBorder;
};

} // namespace iane
