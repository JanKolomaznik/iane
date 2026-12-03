#pragma once
/**
 * @file copy.hpp
 * @brief Synchronous `copy` overloads between host views and Vulkan views.
 */

#include <iane/algorithms/copy.hpp>
#include <iane/execution/context.hpp>
#include <iane/execution/vulkan/submission.hpp>
#include <iane/execution/vulkan/transfer.hpp>
#include <iane/resource/vulkan/memory.hpp>
#include <iane/view/vulkan_image_view.hpp>

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstring>
#include <type_traits>
#include <utility>

namespace iane {
namespace detail {

template<bool tUpload, class THost, class TElement, int tDim, bool tImage>
cpu_execution copy_vulkan(THost aHost, vulkan_transfer_view<TElement, tDim, tImage> aVulkan)
{
	using value_t = std::remove_const_t<TElement>;
	const auto size = matching_dimensions(aHost, aVulkan);
	if (!math::detail::element_count<tDim>(size)) return {};
	check_vulkan_region(aVulkan);
	const auto bytes = vulkan_buffer_bytes<value_t, tDim>(size);

	const auto& context = aVulkan.context();
	vulkan_allocation staging(context.device);
	staging.create_buffer(context, bytes, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	staging.map();
	auto* packed = static_cast<std::byte*>(staging.mapped);
	if constexpr (tUpload) {
		std::memset(packed, 0, bytes);
		transfer_packed<true>(aHost, packed);
	}

	submit_vulkan(context, [&](VkCommandBuffer aCommand) {
		record_fenced_transfer(aCommand, [&](VkCommandBuffer aTransfer) {
			if constexpr (!tImage) {
				const VkBufferCopy region{tUpload ? 0 : aVulkan.offset(), tUpload ? aVulkan.offset() : 0, bytes};
				vkCmdCopyBuffer(aTransfer, tUpload ? staging.buffer : aVulkan.handle(),
					tUpload ? aVulkan.handle() : staging.buffer, 1, &region);
			} else {
				const auto region = vulkan_image_region(aVulkan, 0);
				if constexpr (tUpload) {
					vkCmdCopyBufferToImage(aTransfer, staging.buffer, aVulkan.handle(), VK_IMAGE_LAYOUT_GENERAL, 1, &region);
				} else {
					vkCmdCopyImageToBuffer(aTransfer, aVulkan.handle(), VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &region);
				}
			}
		});
	});
	if constexpr (!tUpload) transfer_packed<false>(aHost, packed);
	return {};
}

} // namespace detail

/**
 * @brief Upload a matching strided host memory view through temporary staging.
 * @return An already-completed result. Later commands on the same queue can use the destination.
 * @throws std::invalid_argument If dimensions differ or buffer offset is misaligned.
 * @throws std::runtime_error If a Vulkan operation fails.
 */
template<class THost, class TElement, int tDim, bool tImage>
requires detail::VulkanHostTransfer<THost, TElement, tDim> && (!std::is_const_v<TElement>)
cpu_execution copy(THost aSource, vulkan_transfer_view<TElement, tDim, tImage> aDestination)
{
	return detail::copy_vulkan<true>(aSource, aDestination);
}

/**
 * @brief Download to a matching writable strided host memory view through temporary staging.
 * @return An already-completed result with host output ready to read.
 * @throws std::invalid_argument If dimensions differ or buffer offset is misaligned.
 * @throws std::runtime_error If a Vulkan operation fails.
 */
template<class THost, class TElement, int tDim, bool tImage>
requires detail::VulkanHostTransfer<THost, TElement, tDim> &&
	std::same_as<decltype(std::declval<THost>().pointer()), typename THost::value_type*>
cpu_execution copy(vulkan_transfer_view<TElement, tDim, tImage> aSource, THost aDestination)
{
	return detail::copy_vulkan<false>(aDestination, aSource);
}

} // namespace iane
