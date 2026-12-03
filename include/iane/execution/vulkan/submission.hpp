#pragma once
/**
 * @file submission.hpp
 * @brief One-shot Vulkan command submission and transfer barriers.
 */

#include <iane/resource/vulkan/context.hpp>

#include <vulkan/vulkan.h>

#include <cstdint>

namespace iane::detail {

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

// Record commands into a transient command buffer, submit them on the context queue and wait.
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

// Make earlier writes visible to transfers, then make transfer writes visible to later work and the host.
template<class TRecord>
void record_fenced_transfer(VkCommandBuffer aCommand, TRecord aRecord)
{
	vulkan_barrier(aCommand, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
	aRecord(aCommand);
	vulkan_barrier(aCommand, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
		VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
}

} // namespace iane::detail
