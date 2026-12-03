#pragma once
/**
 * @file context.hpp
 * @brief Borrowed Vulkan device and queue used by the Vulkan backend.
 */

#include <vulkan/vulkan.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace iane {

/**
 * @brief Borrowed Vulkan device and transfer-capable queue.
 *
 * IANE submits its own transfers to `queue`. The caller synchronizes access to
 * the queue with other threads and keeps the handles alive while IANE uses them.
 */
struct vulkan_context {
	VkPhysicalDevice physical_device; ///< Physical device that owns `device`.
	VkDevice device; ///< Logical device that creates and uses all resources.
	VkQueue queue; ///< Queue that supports transfer commands.
	uint32_t queue_family; ///< Queue family index of `queue`.
};

namespace detail {

// Turn a failed Vulkan call into an exception naming the operation.
inline void check_vulkan(VkResult aResult, const char* aOperation)
{
	if (aResult != VK_SUCCESS) {
		throw std::runtime_error(std::string(aOperation) + " failed (" + std::to_string(aResult) + ")");
	}
}

} // namespace detail
} // namespace iane
