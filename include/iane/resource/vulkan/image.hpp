#pragma once
/**
 * @file image.hpp
 * @brief Owned device-local Vulkan color image in GENERAL layout.
 */

#include <iane/execution/vulkan/submission.hpp>
#include <iane/math/index.hpp>
#include <iane/resource/vulkan/context.hpp>
#include <iane/resource/vulkan/format.hpp>
#include <iane/resource/vulkan/memory.hpp>
#include <iane/view/vulkan_image_view.hpp>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <span>
#include <stdexcept>

namespace iane {

/**
 * @brief Creation options for an owned Vulkan image.
 *
 * IANE always adds transfer source and destination usage.
 */
struct vulkan_image_options {
	VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT; ///< Additional usage for the renderer.
	/// Queue families that use the image. Two or more distinct families select
	/// concurrent sharing. A nonempty list must include the context's family.
	/// The span is read only during construction.
	std::span<const uint32_t> queue_families{};
};

/**
 * @brief Own a device-local, optimal-tiling Vulkan color image in GENERAL layout.
 * @tparam TElement Scalar or `math::vector` texel with a supported format.
 * @tparam tDim Rank from one to three.
 * @pre The context outlives this owner and GPU access finishes before destruction.
 *
 * The owner is movable but not copyable. Moving transfers the Vulkan resource
 * and keeps existing views valid. Assignment releases the previously owned
 * resource, which the GPU must no longer access. A moved-from owner may only be
 * destroyed or assigned.
 */
template<class TElement, int tDim = 2>
requires (detail::vulkan_format<TElement> != VK_FORMAT_UNDEFINED)
class vulkan_image {
public:
	using extents_t = typename vulkan_image_view<TElement, tDim>::extents_t; ///< Extents of the image.
	static constexpr VkFormat format = detail::vulkan_format<TElement>; ///< Format of the owned image.

	/**
	 * @brief Allocate a nonempty image and wait for its initial layout transition.
	 * @throws std::invalid_argument If an extent is not positive or exceeds device limits.
	 * @throws std::runtime_error If a Vulkan operation fails.
	 */
	vulkan_image(const vulkan_context& aContext, extents_t aSize,
		VkImageUsageFlags aUsage = VK_IMAGE_USAGE_SAMPLED_BIT)
		: vulkan_image(aContext, aSize, vulkan_image_options{.usage = aUsage}) {}

	/**
	 * @brief Allocate a nonempty image with usage and queue-family sharing options.
	 * @throws std::invalid_argument If an extent is not positive or exceeds
	 * device limits, or the queue families omit the context's family.
	 * @throws std::runtime_error If a Vulkan operation fails.
	 */
	vulkan_image(const vulkan_context& aContext, extents_t aSize, const vulkan_image_options& aOptions)
		: mContext(&aContext), mSize(aSize), mStorage(aContext.device)
	{
		if (!math::detail::element_count<tDim>(aSize)) {
			throw std::invalid_argument("Vulkan image dimensions must be positive");
		}
		const detail::vulkan_sharing sharing(aContext, aOptions.queue_families);
		VkImageCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		constexpr VkImageType types[]{VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D};
		info.imageType = types[tDim - 1];
		info.format = format;
		info.extent = detail::vulkan_extent<tDim>(aSize);
		info.mipLevels = 1;
		info.arrayLayers = 1;
		info.samples = VK_SAMPLE_COUNT_1_BIT;
		info.tiling = VK_IMAGE_TILING_OPTIMAL;
		info.usage = aOptions.usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		sharing.apply(info);
		allocate_image(aContext, info);
	}

	/// Writable transfer view of the whole image.
	auto view() { return vulkan_image_view<TElement, tDim>{*mContext, mStorage.image, mSize}; }
	/// Read-only transfer view of the whole image.
	auto view() const { return const_view(); }
	/// Read-only transfer view of the whole image.
	auto const_view() const { return vulkan_image_view<const TElement, tDim>{*mContext, mStorage.image, mSize}; }
	/// Owned Vulkan image.
	VkImage handle() const { return mStorage.image; }
	/// Extents of the image.
	extents_t dimensions() const { return mSize; }

private:
	void allocate_image(const vulkan_context& aContext, const VkImageCreateInfo& aInfo)
	{
		VkImageFormatProperties properties{};
		detail::check_vulkan(vkGetPhysicalDeviceImageFormatProperties(aContext.physical_device,
			aInfo.format, aInfo.imageType, aInfo.tiling, aInfo.usage, aInfo.flags, &properties),
			"vkGetPhysicalDeviceImageFormatProperties");
		if (aInfo.extent.width > properties.maxExtent.width || aInfo.extent.height > properties.maxExtent.height ||
		    aInfo.extent.depth > properties.maxExtent.depth) {
			throw std::invalid_argument("Vulkan image dimensions exceed device limits");
		}
		detail::check_vulkan(vkCreateImage(aContext.device, &aInfo, nullptr, &mStorage.image), "vkCreateImage");
		mStorage.bind(aContext, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		detail::submit_vulkan(aContext, [&](VkCommandBuffer aCommand) {
			VkImageMemoryBarrier barrier{};
			barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
			barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
			barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
			barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.image = mStorage.image;
			barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
			vkCmdPipelineBarrier(aCommand, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
				0, 0, nullptr, 0, nullptr, 1, &barrier);
		});
	}

	const vulkan_context* mContext;
	extents_t mSize;
	detail::vulkan_allocation mStorage;
};

} // namespace iane
