#pragma once
/**
 * @file transfer.hpp
 * @brief Shared helpers for host-to-Vulkan and Vulkan-to-host transfers.
 */

#include <iane/concepts/view.hpp>
#include <iane/math/index.hpp>
#include <iane/math/offset.hpp>
#include <iane/resource/vulkan/format.hpp>
#include <iane/view/vulkan_image_view.hpp>

#include <vulkan/vulkan.h>

#include <concepts>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace iane::detail {

// A strided host memory view whose elements can be copied bytewise to or from a Vulkan region.
template<class THost, class TElement, int tDim>
concept VulkanHostTransfer = concepts::HostView<THost> && concepts::MemoryView<THost> &&
	THost::dimension == tDim && std::same_as<typename THost::value_type, std::remove_const_t<TElement>> &&
	std::is_trivially_copyable_v<std::remove_const_t<TElement>>;

// Validate the element type and placement of a Vulkan transfer region.
template<class TElement, int tDim, bool tImage>
void check_vulkan_region(const vulkan_transfer_view<TElement, tDim, tImage>& aView)
{
	using value_t = std::remove_const_t<TElement>;
	static_assert(std::is_trivially_copyable_v<value_t>, "Vulkan transfers copy raw element bytes");
	if constexpr (!tImage) {
		if (aView.offset() % 4 != 0) {
			throw std::invalid_argument("Vulkan buffer view offset must be four-byte aligned");
		}
	} else {
		static_assert(vulkan_format<value_t> != VK_FORMAT_UNDEFINED, "Unsupported Vulkan image texel type");
	}
}

// Describe a packed staging range copied to or from an image box.
template<class TElement, int tDim>
VkBufferImageCopy vulkan_image_region(const vulkan_image_view<TElement, tDim>& aView, VkDeviceSize aStagingOffset)
{
	VkBufferImageCopy region{};
	region.bufferOffset = aStagingOffset;
	region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.imageOffset = vulkan_offset<tDim>(aView.origin());
	region.imageExtent = vulkan_extent<tDim>(aView.dimensions());
	return region;
}

// Copy elements between a strided host view and packed staging memory.
template<bool tUpload, class THost>
void transfer_packed(THost aHost, std::byte* aPacked)
{
	using value_t = typename THost::value_type;
	constexpr int dim = THost::dimension;
	const auto size = aHost.dimensions();
	const auto count = math::detail::element_count<dim>(size);
	auto* host = reinterpret_cast<std::conditional_t<tUpload, const std::byte, std::byte>*>(aHost.pointer());
	const auto strides = aHost.strides();
	for (std::size_t i = 0; i < count; ++i) {
		const auto position = math::detail::coordinate_at<dim, typename THost::coord_t>(i, size);
		auto* pixel = host + math::offset_in_strided_memory(strides, position);
		if constexpr (tUpload) std::memcpy(aPacked + i * sizeof(value_t), pixel, sizeof(value_t));
		else std::memcpy(pixel, aPacked + i * sizeof(value_t), sizeof(value_t));
	}
}

} // namespace iane::detail
