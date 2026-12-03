#pragma once
/**
 * @file format.hpp
 * @brief Vulkan formats, extents and buffer sizes of IANE element types.
 */

#include <iane/math/coord_traits.hpp>
#include <iane/math/index.hpp>
#include <iane/math/vector.hpp>
#include <iane/resource/packed_layout.hpp>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace iane::detail {

// Map a scalar type and channel count to the matching unnormalized color format.
template<class TScalar, int tChannels>
constexpr VkFormat vulkan_channel_format = VK_FORMAT_UNDEFINED;

template<> inline constexpr VkFormat vulkan_channel_format<std::uint8_t, 1> = VK_FORMAT_R8_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint8_t, 2> = VK_FORMAT_R8G8_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint8_t, 4> = VK_FORMAT_R8G8B8A8_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int8_t, 1> = VK_FORMAT_R8_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int8_t, 2> = VK_FORMAT_R8G8_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int8_t, 4> = VK_FORMAT_R8G8B8A8_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint16_t, 1> = VK_FORMAT_R16_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint16_t, 2> = VK_FORMAT_R16G16_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint16_t, 4> = VK_FORMAT_R16G16B16A16_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int16_t, 1> = VK_FORMAT_R16_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int16_t, 2> = VK_FORMAT_R16G16_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int16_t, 4> = VK_FORMAT_R16G16B16A16_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint32_t, 1> = VK_FORMAT_R32_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint32_t, 2> = VK_FORMAT_R32G32_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::uint32_t, 4> = VK_FORMAT_R32G32B32A32_UINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int32_t, 1> = VK_FORMAT_R32_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int32_t, 2> = VK_FORMAT_R32G32_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<std::int32_t, 4> = VK_FORMAT_R32G32B32A32_SINT;
template<> inline constexpr VkFormat vulkan_channel_format<float, 1> = VK_FORMAT_R32_SFLOAT;
template<> inline constexpr VkFormat vulkan_channel_format<float, 2> = VK_FORMAT_R32G32_SFLOAT;
template<> inline constexpr VkFormat vulkan_channel_format<float, 4> = VK_FORMAT_R32G32B32A32_SFLOAT;

// Scalars use one channel and math::vector texels use one channel per component.
template<class TElement>
constexpr VkFormat vulkan_format = vulkan_channel_format<TElement, 1>;

template<class TScalar, int tChannels>
inline constexpr VkFormat vulkan_format<math::vector<TScalar, tChannels>> =
	sizeof(math::vector<TScalar, tChannels>) == tChannels * sizeof(TScalar)
		? vulkan_channel_format<TScalar, tChannels> : VK_FORMAT_UNDEFINED;

// Size of a packed buffer region rounded up to the four bytes Vulkan buffer copies need.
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

template<int tDim>
VkOffset3D vulkan_offset(const typename math::dim_traits<tDim>::coord_t& aPosition)
{
	VkOffset3D offset{static_cast<int32_t>(math::detail::axis(aPosition, 0)), 0, 0};
	if constexpr (tDim >= 2) offset.y = static_cast<int32_t>(aPosition[1]);
	if constexpr (tDim == 3) offset.z = static_cast<int32_t>(aPosition[2]);
	return offset;
}

} // namespace iane::detail
