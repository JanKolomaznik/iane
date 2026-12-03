#pragma once
/**
 * @file vulkan_image_view.hpp
 * @brief Non-owning views of Vulkan buffer regions and image boxes.
 */

#include <iane/math/coord_traits.hpp>
#include <iane/math/index.hpp>
#include <iane/resource/vulkan/context.hpp>

#include <vulkan/vulkan.h>

#include <stdexcept>
#include <type_traits>

namespace iane {

/**
 * @brief Borrow a packed VkBuffer region or a box of a color VkImage.
 * @tparam TElement Element type, const-qualified for a read-only view.
 * @tparam tDim Rank from one to three.
 * @tparam tImage True for a VkImage, false for a VkBuffer.
 * @pre The context and bound resource outlive the view. Buffer offsets must be
 * four-byte aligned and the region must include padding to a multiple of four bytes.
 * Images must be in GENERAL layout and use a format whose texel size is
 * `sizeof(TElement)`. An image box, given by its origin and dimensions, must lie
 * inside mip zero of the image.
 *
 * The view models concepts::VulkanView. It currently supports transfers only.
 */
template<class TElement, int tDim, bool tImage>
requires (tDim >= 1 && tDim <= 3)
class vulkan_transfer_view {
	using handle_t = std::conditional_t<tImage, VkImage, VkBuffer>;

public:
	using is_vulkan_view_tag = void; ///< Marks the view as Vulkan memory, see concepts::VulkanView.
	using value_type = std::remove_const_t<TElement>; ///< Texel or element type without const.
	using extents_t = typename math::dim_traits<tDim>::extents_t; ///< Extents of the view.
	using coord_t = typename math::dim_traits<tDim>::coord_t; ///< Texel coordinates in the image.
	static constexpr int dimension = tDim; ///< Rank of the view.

	/// Borrow a buffer region at offset zero or an image box at the origin.
	vulkan_transfer_view(const vulkan_context& aContext, handle_t aHandle, extents_t aSize)
		: mContext(&aContext), mHandle(aHandle), mSize(aSize) {}

	/// Borrow a packed buffer region starting at a byte offset.
	vulkan_transfer_view(const vulkan_context& aContext, VkBuffer aHandle, extents_t aSize, VkDeviceSize aOffset)
		requires (!tImage)
		: mContext(&aContext), mHandle(aHandle), mSize(aSize), mOffset(aOffset) {}

	/// Borrow the image box with the given texel origin and extents.
	vulkan_transfer_view(const vulkan_context& aContext, VkImage aHandle, extents_t aSize, coord_t aOrigin)
		requires tImage
		: mContext(&aContext), mHandle(aHandle), mSize(aSize), mOrigin(aOrigin) {}

	/// Extents of the region.
	extents_t dimensions() const { return mSize; }
	/// Borrowed Vulkan handle.
	handle_t handle() const { return mHandle; }
	/// Context used for transfers into or out of the region.
	const vulkan_context& context() const { return *mContext; }
	/// Byte offset of the buffer region.
	VkDeviceSize offset() const requires (!tImage) { return mOffset; }
	/// Texel coordinates of the box corner in the image.
	coord_t origin() const requires tImage { return mOrigin; }

	/**
	 * @brief Select a box of this image region.
	 * @param aCorner Corner of the box relative to this view.
	 * @param aSize Nonnegative extents of the box.
	 * @return View of the same image with the translated origin.
	 * @throws std::invalid_argument If the box is not inside this view.
	 */
	vulkan_transfer_view subview(const coord_t& aCorner, const extents_t& aSize) const requires tImage
	{
		coord_t origin = mOrigin;
		for (int i = 0; i < tDim; ++i) {
			const auto corner = math::detail::axis(aCorner, i);
			const auto size = math::detail::axis(aSize, i);
			if (corner < 0 || size < 0 || corner > math::detail::axis(mSize, i) - size) {
				throw std::invalid_argument("Vulkan image subview must lie inside the view");
			}
			math::detail::axis(origin, i) += corner;
		}
		return {*mContext, mHandle, aSize, origin};
	}

private:
	const vulkan_context* mContext;
	handle_t mHandle;
	extents_t mSize;
	VkDeviceSize mOffset = 0;
	coord_t mOrigin{};
};

/// Non-owning view of a packed Vulkan buffer region.
template<class TElement, int tDim = 2>
using vulkan_buffer_view = vulkan_transfer_view<TElement, tDim, false>;

/// Non-owning view of a box in mip zero and array layer zero of a Vulkan color image.
template<class TElement, int tDim = 2>
using vulkan_image_view = vulkan_transfer_view<TElement, tDim, true>;

} // namespace iane
