#pragma once

#include <iane/algorithms/copy.hpp>
#include <iane/resource/packed_layout.hpp>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

namespace iane {

/// Borrowed Vulkan device and graphics queue. The caller synchronizes queue access.
struct vulkan_context {
	VkPhysicalDevice physical_device;
	VkDevice device;
	VkQueue queue;
	uint32_t queue_family;
};

namespace detail {

inline void check_vulkan(VkResult aResult, const char* aOperation)
{
	if (aResult != VK_SUCCESS) {
		throw std::runtime_error(std::string(aOperation) + " failed (" + std::to_string(aResult) + ")");
	}
}

template<class TElement>
constexpr VkFormat vulkan_format = VK_FORMAT_UNDEFINED;

template<> inline constexpr VkFormat vulkan_format<std::uint8_t> = VK_FORMAT_R8_UINT;
template<> inline constexpr VkFormat vulkan_format<std::int8_t> = VK_FORMAT_R8_SINT;
template<> inline constexpr VkFormat vulkan_format<std::uint16_t> = VK_FORMAT_R16_UINT;
template<> inline constexpr VkFormat vulkan_format<std::int16_t> = VK_FORMAT_R16_SINT;
template<> inline constexpr VkFormat vulkan_format<std::uint32_t> = VK_FORMAT_R32_UINT;
template<> inline constexpr VkFormat vulkan_format<std::int32_t> = VK_FORMAT_R32_SINT;
template<> inline constexpr VkFormat vulkan_format<float> = VK_FORMAT_R32_SFLOAT;

template<class TElement, int tDim>
VkDeviceSize vulkan_buffer_bytes(const typename math::dim_traits<tDim>::extents_t& aSize)
{
	const auto count = resource::detail::packed_layout<TElement, tDim>(aSize).first;
	const auto bytes = count * sizeof(TElement);
	if (bytes > std::numeric_limits<VkDeviceSize>::max() - 3) {
		throw std::overflow_error("Vulkan buffer size overflows");
	}
	return (static_cast<VkDeviceSize>(bytes) + 3) & ~VkDeviceSize{3};
}

template<int tDim>
VkExtent3D vulkan_extent(const typename math::dim_traits<tDim>::extents_t& aSize)
{
	VkExtent3D extent{static_cast<uint32_t>(math::detail::axis(aSize, 0)), 1, 1};
	if constexpr (tDim >= 2) extent.height = static_cast<uint32_t>(aSize[1]);
	if constexpr (tDim == 3) extent.depth = static_cast<uint32_t>(aSize[2]);
	return extent;
}

inline constexpr auto vulkan_transfer_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

// Own a bound resource and its allocation, including partially constructed resources.
struct vulkan_allocation {
	VkDevice device;
	VkBuffer buffer = VK_NULL_HANDLE;
	VkImage image = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	void* mapped = nullptr;

	explicit vulkan_allocation(VkDevice aDevice) : device(aDevice) {}
	vulkan_allocation(const vulkan_allocation&) = delete;

	~vulkan_allocation()
	{
		if (mapped) vkUnmapMemory(device, memory);
		if (image) vkDestroyImage(device, image, nullptr);
		if (buffer) vkDestroyBuffer(device, buffer, nullptr);
		if (memory) vkFreeMemory(device, memory, nullptr);
	}

	void bind(const vulkan_context& aContext, VkMemoryPropertyFlags aFlags)
	{
		VkMemoryRequirements requirements;
		if (buffer) vkGetBufferMemoryRequirements(device, buffer, &requirements);
		else vkGetImageMemoryRequirements(device, image, &requirements);

		VkPhysicalDeviceMemoryProperties properties;
		vkGetPhysicalDeviceMemoryProperties(aContext.physical_device, &properties);
		for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
			if ((requirements.memoryTypeBits & (1u << i)) &&
			    (properties.memoryTypes[i].propertyFlags & aFlags) == aFlags) {
				VkMemoryAllocateInfo info{};
				info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
				info.allocationSize = requirements.size;
				info.memoryTypeIndex = i;
				check_vulkan(vkAllocateMemory(device, &info, nullptr, &memory), "vkAllocateMemory");
				if (buffer) check_vulkan(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");
				else check_vulkan(vkBindImageMemory(device, image, memory, 0), "vkBindImageMemory");
				return;
			}
		}
		throw std::runtime_error("No compatible Vulkan memory type");
	}

	void create_buffer(const vulkan_context& aContext, VkDeviceSize aBytes,
		VkBufferUsageFlags aUsage, VkMemoryPropertyFlags aMemory)
	{
		VkBufferCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		info.size = aBytes;
		info.usage = aUsage | vulkan_transfer_usage;
		check_vulkan(vkCreateBuffer(device, &info, nullptr, &buffer), "vkCreateBuffer");
		bind(aContext, aMemory);
	}
};

// Release transient submission resources when recording or submission fails.
struct vulkan_submission {
	VkDevice device;
	VkCommandPool pool = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;

	~vulkan_submission()
	{
		if (fence) vkDestroyFence(device, fence, nullptr);
		if (pool) vkDestroyCommandPool(device, pool, nullptr);
	}
};

template<class TRecord>
void submit_vulkan(const vulkan_context& aContext, TRecord aRecord)
{
	vulkan_submission submission{aContext.device};
	VkCommandPoolCreateInfo pool{};
	pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	pool.queueFamilyIndex = aContext.queue_family;
	check_vulkan(vkCreateCommandPool(aContext.device, &pool, nullptr, &submission.pool), "vkCreateCommandPool");
	VkCommandBufferAllocateInfo allocation{};
	allocation.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	allocation.commandPool = submission.pool;
	allocation.commandBufferCount = 1;
	VkCommandBuffer command;
	check_vulkan(vkAllocateCommandBuffers(aContext.device, &allocation, &command), "vkAllocateCommandBuffers");
	VkCommandBufferBeginInfo begin{};
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	check_vulkan(vkBeginCommandBuffer(command, &begin), "vkBeginCommandBuffer");
	aRecord(command);
	check_vulkan(vkEndCommandBuffer(command), "vkEndCommandBuffer");
	VkFenceCreateInfo fence{};
	fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	check_vulkan(vkCreateFence(aContext.device, &fence, nullptr, &submission.fence), "vkCreateFence");
	VkSubmitInfo submit{};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &command;
	check_vulkan(vkQueueSubmit(aContext.queue, 1, &submit, submission.fence), "vkQueueSubmit");
	check_vulkan(vkWaitForFences(aContext.device, 1, &submission.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

inline void vulkan_barrier(VkCommandBuffer aCommand, VkPipelineStageFlags aSourceStage,
	VkAccessFlags aSourceAccess, VkPipelineStageFlags aDestinationStage, VkAccessFlags aDestinationAccess)
{
	VkMemoryBarrier barrier{};
	barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
	barrier.srcAccessMask = aSourceAccess;
	barrier.dstAccessMask = aDestinationAccess;
	vkCmdPipelineBarrier(aCommand, aSourceStage, aDestinationStage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

} // namespace detail

/**
 * @brief Borrow a packed VkBuffer region or a color VkImage for synchronous transfers.
 * @tparam TElement Element type, const-qualified for a read-only view.
 * @tparam tDim Rank from one to three.
 * @tparam tImage True for a VkImage, false for a VkBuffer.
 * @pre The context and bound resource outlive the view. Buffer offsets must be
 * four-byte aligned and the region must include padding to a multiple of four bytes.
 * Images must be in GENERAL layout and use the element's matching VkFormat.
 */
template<class TElement, int tDim, bool tImage>
requires (tDim >= 1 && tDim <= 3)
class vulkan_transfer_view {
	using handle_t = std::conditional_t<tImage, VkImage, VkBuffer>;

public:
	using value_type = std::remove_const_t<TElement>;
	using extents_t = typename math::dim_traits<tDim>::extents_t;
	static constexpr int dimension = tDim;

	vulkan_transfer_view(const vulkan_context& aContext, handle_t aHandle, extents_t aSize)
		: mContext(&aContext), mHandle(aHandle), mSize(aSize) {}

	vulkan_transfer_view(const vulkan_context& aContext, VkBuffer aHandle, extents_t aSize, VkDeviceSize aOffset)
		requires (!tImage)
		: mContext(&aContext), mHandle(aHandle), mSize(aSize), mOffset(aOffset) {}

	extents_t dimensions() const { return mSize; }
	handle_t handle() const { return mHandle; }
	const vulkan_context& context() const { return *mContext; }
	VkDeviceSize offset() const requires (!tImage) { return mOffset; }

private:
	const vulkan_context* mContext;
	handle_t mHandle;
	extents_t mSize;
	VkDeviceSize mOffset = 0;
};

/// Non-owning view of a packed Vulkan buffer region.
template<class TElement, int tDim = 2>
using vulkan_buffer_view = vulkan_transfer_view<TElement, tDim, false>;

/// Non-owning view of mip zero and array layer zero of a Vulkan color image.
template<class TElement, int tDim = 2>
using vulkan_image_view = vulkan_transfer_view<TElement, tDim, true>;

/**
 * @brief Own a device-local packed Vulkan buffer with transfer usage.
 * @pre The context outlives this owner and GPU access finishes before destruction.
 */
template<class TElement, int tDim = 2>
class vulkan_buffer_image {
public:
	using extents_t = typename vulkan_buffer_view<TElement, tDim>::extents_t;

	/// Allocate a nonempty image, adding any requested Vulkan buffer usage flags.
	vulkan_buffer_image(const vulkan_context& aContext, extents_t aSize, VkBufferUsageFlags aUsage = 0)
		: mContext(&aContext), mSize(aSize), mStorage(aContext.device)
	{
		const auto bytes = detail::vulkan_buffer_bytes<TElement, tDim>(aSize);
		if (!bytes) throw std::invalid_argument("Vulkan buffer dimensions must be positive");
		mStorage.create_buffer(aContext, bytes, aUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	}

	auto view() { return vulkan_buffer_view<TElement, tDim>{*mContext, mStorage.buffer, mSize}; }
	auto view() const { return const_view(); }
	auto const_view() const { return vulkan_buffer_view<const TElement, tDim>{*mContext, mStorage.buffer, mSize}; }
	VkBuffer handle() const { return mStorage.buffer; }
	extents_t dimensions() const { return mSize; }

private:
	const vulkan_context* mContext;
	extents_t mSize;
	detail::vulkan_allocation mStorage;
};

/**
 * @brief Own a device-local, optimal-tiling Vulkan color image in GENERAL layout.
 * @pre The context outlives this owner and GPU access finishes before destruction.
 */
template<class TElement, int tDim = 2>
requires (detail::vulkan_format<TElement> != VK_FORMAT_UNDEFINED)
class vulkan_image {
public:
	using extents_t = typename vulkan_image_view<TElement, tDim>::extents_t;
	static constexpr VkFormat format = detail::vulkan_format<TElement>;

	/// Allocate a nonempty image and wait for its initial layout transition.
	vulkan_image(const vulkan_context& aContext, extents_t aSize,
		VkImageUsageFlags aUsage = VK_IMAGE_USAGE_SAMPLED_BIT)
		: mContext(&aContext), mSize(aSize), mStorage(aContext.device)
	{
		if (!math::detail::element_count<tDim>(aSize)) {
			throw std::invalid_argument("Vulkan image dimensions must be positive");
		}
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
		info.usage = aUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		allocate_image(aContext, info);
	}

	auto view() { return vulkan_image_view<TElement, tDim>{*mContext, mStorage.image, mSize}; }
	auto view() const { return const_view(); }
	auto const_view() const { return vulkan_image_view<const TElement, tDim>{*mContext, mStorage.image, mSize}; }
	VkImage handle() const { return mStorage.image; }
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

namespace detail {

template<class THost, class TElement, int tDim>
concept VulkanHostTransfer = concepts::HostView<THost> && concepts::MemoryView<THost> &&
	THost::dimension == tDim && std::same_as<typename THost::value_type, std::remove_const_t<TElement>> &&
	std::is_trivially_copyable_v<std::remove_const_t<TElement>>;

template<bool tUpload, class THost, class TElement, int tDim, bool tImage>
cpu_execution copy_vulkan(THost aHost, vulkan_transfer_view<TElement, tDim, tImage> aVulkan)
{
	using value_t = std::remove_const_t<TElement>;
	const auto size = matching_dimensions(aHost, aVulkan);
	const auto count = math::detail::element_count<tDim>(size);
	if (!count) return {};
	const auto bytes = vulkan_buffer_bytes<value_t, tDim>(size);
	if constexpr (!tImage) {
		if (aVulkan.offset() % 4 != 0) {
			throw std::invalid_argument("Vulkan buffer view offset must be four-byte aligned");
		}
	} else {
		static_assert(vulkan_format<value_t> != VK_FORMAT_UNDEFINED, "Unsupported Vulkan image texel type");
	}

	const auto& context = aVulkan.context();
	vulkan_allocation staging(context.device);
	staging.create_buffer(context, bytes, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	check_vulkan(vkMapMemory(context.device, staging.memory, 0, VK_WHOLE_SIZE, 0, &staging.mapped), "vkMapMemory");
	auto* packed = static_cast<char*>(staging.mapped);
	const auto transfer_host = [&] {
		auto* host = reinterpret_cast<std::conditional_t<tUpload, const char, char>*>(aHost.pointer());
		const auto strides = aHost.strides();
		for (std::size_t i = 0; i < count; ++i) {
			const auto position = math::detail::coordinate_at<tDim, typename THost::coord_t>(i, size);
			auto* pixel = host + math::offset_in_strided_memory(strides, position);
			if constexpr (tUpload) std::memcpy(packed + i * sizeof(value_t), pixel, sizeof(value_t));
			else std::memcpy(pixel, packed + i * sizeof(value_t), sizeof(value_t));
		}
	};
	if constexpr (tUpload) {
		std::memset(packed, 0, bytes);
		transfer_host();
	}

	submit_vulkan(context, [&](VkCommandBuffer aCommand) {
		vulkan_barrier(aCommand, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
		if constexpr (!tImage) {
			const VkBufferCopy region{tUpload ? 0 : aVulkan.offset(), tUpload ? aVulkan.offset() : 0, bytes};
			vkCmdCopyBuffer(aCommand, tUpload ? staging.buffer : aVulkan.handle(),
				tUpload ? aVulkan.handle() : staging.buffer, 1, &region);
		} else {
			VkBufferImageCopy region{};
			region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
			region.imageExtent = vulkan_extent<tDim>(size);
			if constexpr (tUpload) {
				vkCmdCopyBufferToImage(aCommand, staging.buffer, aVulkan.handle(), VK_IMAGE_LAYOUT_GENERAL, 1, &region);
			} else {
				vkCmdCopyImageToBuffer(aCommand, aVulkan.handle(), VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &region);
			}
		}
		vulkan_barrier(aCommand, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
			VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
	});
	if constexpr (!tUpload) transfer_host();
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
