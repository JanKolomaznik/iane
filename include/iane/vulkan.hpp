#pragma once
/**
 * @file vulkan.hpp
 * @brief Umbrella header for the Vulkan backend.
 *
 * Requires `IANE_ENABLE_VULKAN` and linking `iane_vulkan`. Generic IANE headers
 * never include Vulkan. Backend code lives in the `vulkan` subdirectories of
 * `resource`, `execution` and `algorithms`, and in `view/vulkan_image_view.hpp`.
 */

#include <iane/resource/vulkan/context.hpp>
#include <iane/resource/vulkan/format.hpp>
#include <iane/resource/vulkan/memory.hpp>
#include <iane/resource/vulkan/buffer_image.hpp>
#include <iane/resource/vulkan/image.hpp>
#include <iane/view/vulkan_image_view.hpp>
#include <iane/execution/vulkan/submission.hpp>
#include <iane/execution/vulkan/transfer.hpp>
#include <iane/execution/vulkan/upload_batch.hpp>
#include <iane/algorithms/vulkan/copy.hpp>
