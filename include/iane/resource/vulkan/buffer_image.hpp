#pragma once
/**
 * @file buffer_image.hpp
 * @brief Owned packed image in a device-local or host-visible Vulkan buffer.
 */

#include <iane/resource/vulkan/context.hpp>
#include <iane/resource/vulkan/format.hpp>
#include <iane/resource/vulkan/memory.hpp>
#include <iane/view/make_view.hpp>
#include <iane/view/vulkan_image_view.hpp>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <span>
#include <stdexcept>

namespace iane {

/// Memory kind of an owned Vulkan buffer.
enum class vulkan_memory {
	device_local, ///< Device-local memory, reachable from the CPU only through transfers.
	host_visible, ///< Host-visible, coherent memory mapped for the owner's lifetime.
};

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
	/// Memory kind. Host-visible buffers also provide host views of the mapped memory.
	vulkan_memory memory = vulkan_memory::device_local;
};

/**
 * @brief Own a packed Vulkan buffer with transfer usage.
 * @tparam TElement Element type.
 * @tparam tDim Rank from one to three.
 * @pre The context outlives this owner and GPU access finishes before destruction.
 *
 * The owner is movable but not copyable. Moving transfers the Vulkan resource
 * and keeps existing views valid. Assignment releases the previously owned
 * resource, which the GPU must no longer access. A moved-from owner may only be
 * destroyed or assigned.
 *
 * A host-visible buffer stays mapped until destruction. Host writes made before
 * a queue submission are visible to its commands and must not overlap pending
 * GPU access. Before reading GPU writes through a host view, the caller records
 * a barrier to the host stage with host read access and waits for the
 * submission to complete.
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
		mStorage.create_buffer(aContext, bytes, aOptions.usage, memory_flags(aOptions.memory),
			aOptions.queue_families);
		if (aOptions.memory == vulkan_memory::host_visible) mStorage.map();
	}

	/// Writable transfer view of the whole buffer.
	auto view() { return vulkan_buffer_view<TElement, tDim>{*mContext, mStorage.buffer, mSize}; }
	/// Read-only transfer view of the whole buffer.
	auto view() const { return const_view(); }
	/// Read-only transfer view of the whole buffer.
	auto const_view() const { return vulkan_buffer_view<const TElement, tDim>{*mContext, mStorage.buffer, mSize}; }
	/**
	 * @brief Borrow the mapped memory of a host-visible buffer.
	 * @return Packed host view valid for the owner's lifetime.
	 * @throws std::logic_error If the buffer is device-local.
	 *
	 * Writes are visible to commands submitted afterwards. See the class
	 * description for reading GPU results.
	 */
	auto host_view() { return host::make_view<TElement, tDim>(mapped(), mSize); }
	/// Read-only view of the mapped memory, see host_view().
	auto host_view() const { return const_host_view(); }
	/// Read-only view of the mapped memory, see host_view().
	auto const_host_view() const { return host::make_const_view<TElement, tDim>(mapped(), mSize); }
	/// Owned Vulkan buffer.
	VkBuffer handle() const { return mStorage.buffer; }
	/// Extents of the image.
	extents_t dimensions() const { return mSize; }
	/// Size of the buffer in bytes, including the padding to a multiple of four bytes.
	VkDeviceSize size_bytes() const { return detail::vulkan_buffer_bytes<TElement, tDim>(mSize); }
	/// Memory kind selected at construction.
	vulkan_memory memory() const { return mStorage.mapped ? vulkan_memory::host_visible : vulkan_memory::device_local; }

private:
	static VkMemoryPropertyFlags memory_flags(vulkan_memory aMemory)
	{
		return aMemory == vulkan_memory::host_visible
			? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
			: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	}

	TElement* mapped() const
	{
		if (!mStorage.mapped) throw std::logic_error("Host views require a host-visible Vulkan buffer");
		return static_cast<TElement*>(mStorage.mapped);
	}

	const vulkan_context* mContext;
	extents_t mSize;
	detail::vulkan_allocation mStorage;
};

} // namespace iane
