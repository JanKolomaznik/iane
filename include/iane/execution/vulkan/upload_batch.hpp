#pragma once
/**
 * @file upload_batch.hpp
 * @brief Batched host-to-Vulkan uploads through persistent staging memory.
 */

#include <iane/algorithms/transform.hpp>
#include <iane/execution/vulkan/submission.hpp>
#include <iane/execution/vulkan/transfer.hpp>
#include <iane/math/index.hpp>
#include <iane/resource/vulkan/context.hpp>
#include <iane/resource/vulkan/format.hpp>
#include <iane/resource/vulkan/memory.hpp>
#include <iane/view/host_image_view.hpp>
#include <iane/view/make_view.hpp>
#include <iane/view/vulkan_image_view.hpp>

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace iane {

/**
 * @brief Stage many uploads in persistent host-visible memory and record them together.
 *
 * `add` reserves a packed staging region for a destination and returns a host
 * view of it. `record` writes the copies into a caller's command buffer and
 * `clear` makes the staging memory reusable after the GPU has read it. See
 * the Vulkan guide for synchronization and lifetime requirements.
 *
 * Calls on one batch must not overlap. Host views returned by `add` can be
 * filled concurrently with each other, and all writes must complete before
 * `record` or `submit`. The batch is neither copyable nor movable.
 */
class vulkan_upload_batch {
public:
	/// Alignment of every entry in the staging buffer, in bytes.
	static constexpr VkDeviceSize staging_alignment = 16;

	/**
	 * @brief Allocate and map the staging buffer.
	 * @param aContext Device used for staging. It must outlive the batch.
	 * @param aCapacity Staging capacity in bytes, greater than zero.
	 * @throws std::invalid_argument If the capacity is zero.
	 * @throws std::runtime_error If a Vulkan operation fails.
	 */
	vulkan_upload_batch(const vulkan_context& aContext, VkDeviceSize aCapacity)
		: mContext(&aContext), mCapacity(aCapacity), mStaging(aContext.device)
	{
		if (!aCapacity) throw std::invalid_argument("Vulkan upload batch capacity must be positive");
		mStaging.create_buffer(aContext, aCapacity, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		mStaging.map();
	}

	vulkan_upload_batch(const vulkan_upload_batch&) = delete;
	vulkan_upload_batch& operator=(const vulkan_upload_batch&) = delete;

	/**
	 * @brief Tell whether an entry for a destination fits in the remaining capacity.
	 * @param aDestination Writable buffer region or image box.
	 * @return True if `add(aDestination)` would not run out of staging memory.
	 */
	template<class TElement, int tDim, bool tImage>
	requires (!std::is_const_v<TElement>)
	bool fits(const vulkan_transfer_view<TElement, tDim, tImage>& aDestination) const
	{
		const auto size = aDestination.dimensions();
		if (!math::detail::element_count<tDim>(size)) return true;
		return find_space(detail::vulkan_buffer_bytes<TElement, tDim>(size)) != no_space;
	}

	/**
	 * @brief Reserve a staging region for one destination and return its host view.
	 * @param aDestination Writable buffer region or image box on the batch's device.
	 * @return Packed, writable host view with the destination extents. It stays
	 * valid until `clear`, `submit` or destruction. An empty destination returns
	 * an empty view and adds no entry.
	 * @throws std::invalid_argument If the destination uses another device or a
	 * misaligned buffer offset.
	 * @throws std::length_error If the entry does not fit in the remaining capacity.
	 */
	template<class TElement, int tDim, bool tImage>
	requires (!std::is_const_v<TElement>)
	host_image_view<TElement, tDim> add(vulkan_transfer_view<TElement, tDim, tImage> aDestination)
	{
		const auto size = aDestination.dimensions();
		const auto count = math::detail::element_count<tDim>(size);
		if (!count) return host::make_view<TElement, tDim>(nullptr, size);
		if (aDestination.context().device != mContext->device) {
			throw std::invalid_argument("Vulkan upload destination belongs to another device");
		}
		detail::check_vulkan_region(aDestination);
		const auto bytes = detail::vulkan_buffer_bytes<TElement, tDim>(size);
		const auto offset = reserve(bytes);
		auto* data = static_cast<std::byte*>(mStaging.mapped) + offset;
		if constexpr (tImage) {
			mImageTargets.push_back(aDestination.handle());
			mImageRegions.push_back(detail::vulkan_image_region(aDestination, offset));
		} else {
			const auto valid = count * sizeof(TElement);
			std::memset(data + valid, 0, bytes - valid);
			mBufferTargets.push_back(aDestination.handle());
			mBufferRegions.push_back({offset, aDestination.offset(), bytes});
		}
		return host::make_view<TElement, tDim>(reinterpret_cast<TElement*>(data), size);
	}

	/**
	 * @brief Add an entry and copy a matching strided host view into it.
	 * @throws std::invalid_argument If dimensions differ, or for the reasons of `add`.
	 * @throws std::length_error If the entry does not fit in the remaining capacity.
	 */
	template<class THost, class TElement, int tDim, bool tImage>
	requires detail::VulkanHostTransfer<THost, TElement, tDim> && (!std::is_const_v<TElement>)
	void stage(THost aSource, vulkan_transfer_view<TElement, tDim, tImage> aDestination)
	{
		detail::matching_dimensions(aSource, aDestination);
		const auto staging = add(aDestination);
		if (math::detail::element_count<tDim>(staging.dimensions())) {
			detail::transfer_packed<true>(aSource, reinterpret_cast<std::byte*>(staging.pointer()));
		}
	}

	/**
	 * @brief Record the staged copies without barriers.
	 * @param aCommand Command buffer in the recording state on a queue family
	 * that supports transfers and can access the destinations.
	 * @pre Host writes to the staged views are complete. The batch and the
	 * destinations stay alive and unchanged until the command buffer completes.
	 * Image destinations are in GENERAL layout when the copies execute.
	 */
	void record(VkCommandBuffer aCommand) const
	{
		for_each_run(mBufferTargets, [&](VkBuffer aTarget, std::size_t aFirst, std::size_t aCount) {
			vkCmdCopyBuffer(aCommand, mStaging.buffer, aTarget, static_cast<uint32_t>(aCount), &mBufferRegions[aFirst]);
		});
		for_each_run(mImageTargets, [&](VkImage aTarget, std::size_t aFirst, std::size_t aCount) {
			vkCmdCopyBufferToImage(aCommand, mStaging.buffer, aTarget, VK_IMAGE_LAYOUT_GENERAL,
				static_cast<uint32_t>(aCount), &mImageRegions[aFirst]);
		});
	}

	/**
	 * @brief Submit the copies on the context queue, wait for them and clear the batch.
	 *
	 * Full memory barriers order the copies with earlier and later work on the queue.
	 * @throws std::runtime_error If a Vulkan operation fails. The batch keeps its entries.
	 */
	void submit()
	{
		if (empty()) return;
		detail::submit_vulkan(*mContext, [&](VkCommandBuffer aCommand) {
			detail::record_fenced_transfer(aCommand, [&](VkCommandBuffer aTransfer) { record(aTransfer); });
		});
		clear();
	}

	/// Forget all entries and invalidate their host views. The GPU must have finished reading them.
	void clear() noexcept
	{
		mBufferTargets.clear();
		mBufferRegions.clear();
		mImageTargets.clear();
		mImageRegions.clear();
		mUsed = 0;
	}

	/// True when the batch has no entries.
	bool empty() const noexcept { return mBufferTargets.empty() && mImageTargets.empty(); }
	/// Number of entries.
	std::size_t size() const noexcept { return mBufferTargets.size() + mImageTargets.size(); }
	/// Staging capacity in bytes.
	VkDeviceSize capacity() const noexcept { return mCapacity; }
	/// Bytes reserved by entries, including alignment and padding.
	VkDeviceSize used_bytes() const noexcept { return mUsed; }
	/// Host-visible staging buffer that the recorded copies read.
	VkBuffer staging_buffer() const noexcept { return mStaging.buffer; }

private:
	static constexpr VkDeviceSize no_space = std::numeric_limits<VkDeviceSize>::max();

	// Return the aligned start of a new entry, or no_space when it does not fit.
	VkDeviceSize find_space(VkDeviceSize aBytes) const
	{
		const auto start = (mUsed + staging_alignment - 1) & ~(staging_alignment - 1);
		if (start > mCapacity || aBytes > mCapacity - start) return no_space;
		return start;
	}

	VkDeviceSize reserve(VkDeviceSize aBytes)
	{
		const auto start = find_space(aBytes);
		if (start == no_space) throw std::length_error("Vulkan upload batch is full");
		mUsed = start + aBytes;
		return start;
	}

	// Visit runs of consecutive entries with the same destination, so each run becomes one command.
	template<class THandle, class TVisit>
	static void for_each_run(const std::vector<THandle>& aTargets, TVisit aVisit)
	{
		for (std::size_t first = 0; first < aTargets.size();) {
			auto last = first + 1;
			while (last < aTargets.size() && aTargets[last] == aTargets[first]) ++last;
			aVisit(aTargets[first], first, last - first);
			first = last;
		}
	}

	const vulkan_context* mContext;
	VkDeviceSize mCapacity;
	VkDeviceSize mUsed = 0;
	detail::vulkan_allocation mStaging;
	std::vector<VkBuffer> mBufferTargets;
	std::vector<VkBufferCopy> mBufferRegions;
	std::vector<VkImage> mImageTargets;
	std::vector<VkBufferImageCopy> mImageRegions;
};

} // namespace iane
