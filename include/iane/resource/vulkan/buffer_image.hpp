#pragma once
/**
 * @file buffer_image.hpp
 * @brief Owned packed image in a device-local Vulkan buffer.
 */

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
 * @brief Creation options for an owned Vulkan buffer image.
 *
 * IANE always adds transfer source and destination usage.
 */
struct vulkan_buffer_options {
	VkBufferUsageFlags usage = 0; ///< Additional usage for the renderer, such as storage buffer usage.
	/// Queue families that use the buffer. Two or more distinct families select
	/// concurrent sharing. A nonempty list must include the context's family.
	/// The span is read only during construction.
	std::span<const uint32_t> queue_families{};
};

/**
 * @brief Own a device-local packed Vulkan buffer with transfer usage.
 * @tparam TElement Element type.
 * @tparam tDim Rank from one to three.
 * @pre The context outlives this owner and GPU access finishes before destruction.
 */
template<class TElement, int tDim = 2>
class vulkan_buffer_image {
public:
	using extents_t = typename vulkan_buffer_view<TElement, tDim>::extents_t; ///< Extents of the image.

	/**
	 * @brief Allocate a nonempty image, adding any requested Vulkan buffer usage flags.
	 * @throws std::invalid_argument If an extent is not positive.
	 * @throws std::runtime_error If a Vulkan operation fails.
	 */
	vulkan_buffer_image(const vulkan_context& aContext, extents_t aSize, VkBufferUsageFlags aUsage = 0)
		: vulkan_buffer_image(aContext, aSize, vulkan_buffer_options{.usage = aUsage}) {}

	/**
	 * @brief Allocate a nonempty image with usage and queue-family sharing options.
	 * @throws std::invalid_argument If an extent is not positive or the queue
	 * families omit the context's family.
	 * @throws std::runtime_error If a Vulkan operation fails.
	 */
	vulkan_buffer_image(const vulkan_context& aContext, extents_t aSize, const vulkan_buffer_options& aOptions)
		: mContext(&aContext), mSize(aSize), mStorage(aContext.device)
	{
		const auto bytes = detail::vulkan_buffer_bytes<TElement, tDim>(aSize);
		if (!bytes) throw std::invalid_argument("Vulkan buffer dimensions must be positive");
		mStorage.create_buffer(aContext, bytes, aOptions.usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
			aOptions.queue_families);
	}

	/// Writable transfer view of the whole buffer.
	auto view() { return vulkan_buffer_view<TElement, tDim>{*mContext, mStorage.buffer, mSize}; }
	/// Read-only transfer view of the whole buffer.
	auto view() const { return const_view(); }
	/// Read-only transfer view of the whole buffer.
	auto const_view() const { return vulkan_buffer_view<const TElement, tDim>{*mContext, mStorage.buffer, mSize}; }
	/// Owned Vulkan buffer.
	VkBuffer handle() const { return mStorage.buffer; }
	/// Extents of the image.
	extents_t dimensions() const { return mSize; }

private:
	const vulkan_context* mContext;
	extents_t mSize;
	detail::vulkan_allocation mStorage;
};

} // namespace iane
