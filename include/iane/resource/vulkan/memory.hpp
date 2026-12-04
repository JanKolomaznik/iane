#pragma once
/**
 * @file memory.hpp
 * @brief Vulkan memory selection and ownership of bound resources.
 */

#include <iane/resource/vulkan/context.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace iane {

/**
 * @brief Select a memory type for an allocation.
 * @param aPhysicalDevice Device whose memory types are searched.
 * @param aTypeBits Allowed types, usually `VkMemoryRequirements::memoryTypeBits`.
 * @param aRequired Property flags the memory type must all have.
 * @return Lowest allowed memory type index with all required flags.
 * @throws std::runtime_error If no allowed memory type has the flags.
 */
inline uint32_t find_vulkan_memory_type(VkPhysicalDevice aPhysicalDevice, uint32_t aTypeBits,
	VkMemoryPropertyFlags aRequired)
{
	VkPhysicalDeviceMemoryProperties properties;
	vkGetPhysicalDeviceMemoryProperties(aPhysicalDevice, &properties);
	for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
		if ((aTypeBits & (1u << i)) && (properties.memoryTypes[i].propertyFlags & aRequired) == aRequired) {
			return i;
		}
	}
	throw std::runtime_error("No compatible Vulkan memory type");
}

namespace detail {

inline constexpr auto vulkan_transfer_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

// Resolve the distinct queue families of an owned resource and its sharing mode.
struct vulkan_sharing {
	VkSharingMode mode = VK_SHARING_MODE_EXCLUSIVE;
	std::vector<uint32_t> families;

	vulkan_sharing(const vulkan_context& aContext, std::span<const uint32_t> aFamilies)
		: families(aFamilies.begin(), aFamilies.end())
	{
		std::sort(families.begin(), families.end());
		families.erase(std::unique(families.begin(), families.end()), families.end());
		if (!families.empty() && !std::binary_search(families.begin(), families.end(), aContext.queue_family)) {
			throw std::invalid_argument("Vulkan queue families must include the context queue family");
		}
		if (families.size() > 1) {
			mode = VK_SHARING_MODE_CONCURRENT;
		} else {
			families.clear();
		}
	}

	template<class TCreateInfo>
	void apply(TCreateInfo& aInfo) const
	{
		aInfo.sharingMode = mode;
		aInfo.queueFamilyIndexCount = static_cast<uint32_t>(families.size());
		aInfo.pQueueFamilyIndices = families.empty() ? nullptr : families.data();
	}
};

// Own a bound resource and its allocation, including partially constructed resources.
struct vulkan_allocation {
	VkDevice device;
	VkBuffer buffer = VK_NULL_HANDLE;
	VkImage image = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	void* mapped = nullptr;

	explicit vulkan_allocation(VkDevice aDevice) : device(aDevice) {}
	vulkan_allocation(const vulkan_allocation&) = delete;
	vulkan_allocation& operator=(const vulkan_allocation&) = delete;

	// A moved-from allocation owns nothing. The mapping moves with the memory.
	vulkan_allocation(vulkan_allocation&& aOther) noexcept
		: device(aOther.device), buffer(std::exchange(aOther.buffer, VK_NULL_HANDLE)),
		  image(std::exchange(aOther.image, VK_NULL_HANDLE)), memory(std::exchange(aOther.memory, VK_NULL_HANDLE)),
		  mapped(std::exchange(aOther.mapped, nullptr)) {}

	vulkan_allocation& operator=(vulkan_allocation&& aOther) noexcept
	{
		if (this != &aOther) {
			release();
			device = aOther.device;
			buffer = std::exchange(aOther.buffer, VK_NULL_HANDLE);
			image = std::exchange(aOther.image, VK_NULL_HANDLE);
			memory = std::exchange(aOther.memory, VK_NULL_HANDLE);
			mapped = std::exchange(aOther.mapped, nullptr);
		}
		return *this;
	}

	~vulkan_allocation() { release(); }

	void release() noexcept
	{
		if (mapped) vkUnmapMemory(device, memory);
		if (image) vkDestroyImage(device, image, nullptr);
		if (buffer) vkDestroyBuffer(device, buffer, nullptr);
		if (memory) vkFreeMemory(device, memory, nullptr);
		buffer = VK_NULL_HANDLE;
		image = VK_NULL_HANDLE;
		memory = VK_NULL_HANDLE;
		mapped = nullptr;
	}

	void bind(const vulkan_context& aContext, VkMemoryPropertyFlags aFlags)
	{
		VkMemoryRequirements requirements;
		if (buffer) vkGetBufferMemoryRequirements(device, buffer, &requirements);
		else vkGetImageMemoryRequirements(device, image, &requirements);

		VkMemoryAllocateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		info.allocationSize = requirements.size;
		info.memoryTypeIndex = find_vulkan_memory_type(aContext.physical_device, requirements.memoryTypeBits, aFlags);
		check_vulkan(vkAllocateMemory(device, &info, nullptr, &memory), "vkAllocateMemory");
		if (buffer) check_vulkan(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");
		else check_vulkan(vkBindImageMemory(device, image, memory, 0), "vkBindImageMemory");
	}

	void create_buffer(const vulkan_context& aContext, VkDeviceSize aBytes, VkBufferUsageFlags aUsage,
		VkMemoryPropertyFlags aMemory, std::span<const uint32_t> aFamilies = {})
	{
		const vulkan_sharing sharing(aContext, aFamilies);
		VkBufferCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		info.size = aBytes;
		info.usage = aUsage | vulkan_transfer_usage;
		sharing.apply(info);
		check_vulkan(vkCreateBuffer(device, &info, nullptr, &buffer), "vkCreateBuffer");
		bind(aContext, aMemory);
	}

	void map()
	{
		check_vulkan(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
	}
};

} // namespace detail
} // namespace iane
