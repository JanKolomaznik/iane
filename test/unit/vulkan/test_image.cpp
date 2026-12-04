#define BOOST_TEST_MODULE iane_vulkan_image
#include "vulkan_test_main.hpp"

BOOST_AUTO_TEST_CASE(rgba_image_round_trip)
{
	static_assert(iane::vulkan_image<rgba, 1>::format == VK_FORMAT_R32G32B32A32_SFLOAT);
	static_assert(iane::detail::vulkan_format<iane::math::vector<std::uint8_t, 4>> == VK_FORMAT_R8G8B8A8_UINT);
	static_assert(iane::detail::vulkan_format<iane::math::vector<std::int16_t, 2>> == VK_FORMAT_R16G16_SINT);
	static_assert(iane::detail::vulkan_format<iane::math::vector<float, 3>> == VK_FORMAT_UNDEFINED);

	iane::host_image<rgba, 1> input(7);
	for (int i = 0; i < 7; ++i) input.view()[i] = rgba{float(i), float(2 * i), float(3 * i), 1.0f};
	iane::vulkan_image<rgba, 1> table(context(), 7);
	iane::copy(input.const_view(), table.view()).wait();
	iane::host_image<rgba, 1> output(7);
	iane::copy(table.const_view(), output.view()).wait();
	for (int i = 0; i < 7; ++i) {
		for (int c = 0; c < 4; ++c) BOOST_TEST(output.const_view()[i][c] == input.const_view()[i][c]);
	}
}

BOOST_AUTO_TEST_CASE(image_subview_must_lie_inside_the_view)
{
	iane::vulkan_image<float, 2> image(context(), iane::math::size2_t{4, 4});
	const auto view = image.view();
	BOOST_CHECK_THROW(view.subview(iane::math::vec2i{3, 0}, iane::math::size2_t{2, 1}), std::invalid_argument);
	BOOST_CHECK_THROW(view.subview(iane::math::vec2i{-1, 0}, iane::math::size2_t{1, 1}), std::invalid_argument);
	const auto nested = view.subview(iane::math::vec2i{1, 1}, iane::math::size2_t{3, 3})
		.subview(iane::math::vec2i{1, 2}, iane::math::size2_t{2, 1});
	BOOST_TEST((nested.origin() == iane::math::vec2i{2, 3}));
}

BOOST_AUTO_TEST_CASE(owner_queue_family_options)
{
	const std::array<uint32_t, 2> repeated{context().queue_family, context().queue_family};
	iane::vulkan_image<float, 2> image(context(), iane::math::size2_t{4, 4},
		iane::vulkan_image_options{.queue_families = repeated});
	iane::vulkan_buffer_image<float, 1> buffer(context(), 8,
		iane::vulkan_buffer_options{.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .queue_families = repeated});

	const auto& families = gDevice->families();
	if (families.size() > 1) {
		iane::vulkan_image<float, 3> shared(context(), size3_t{4, 4, 4},
			iane::vulkan_image_options{.queue_families = families});
		const auto input = numbered_volume(size3_t{4, 4, 4}, 0.0f);
		iane::copy(input.const_view(), shared.view()).wait();
		const vec3i probe{3, 2, 1};
		BOOST_TEST(download(shared).const_view()[probe] == input.const_view()[probe]);

		const auto other = families.front() == context().queue_family ? families.back() : families.front();
		const std::array<uint32_t, 1> missing{other};
		BOOST_CHECK_THROW((iane::vulkan_image<float, 2>(context(), iane::math::size2_t{4, 4},
			iane::vulkan_image_options{.queue_families = missing})), std::invalid_argument);
	}
}

BOOST_AUTO_TEST_CASE(memory_type_selection)
{
	VkPhysicalDeviceMemoryProperties properties;
	vkGetPhysicalDeviceMemoryProperties(context().physical_device, &properties);
	const uint32_t all = properties.memoryTypeCount == 32 ? ~0u : (1u << properties.memoryTypeCount) - 1;
	const auto index = iane::find_vulkan_memory_type(context().physical_device, all,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
	BOOST_TEST((properties.memoryTypes[index].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u);
	BOOST_CHECK_THROW(iane::find_vulkan_memory_type(context().physical_device, 0, 0), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(vulkan_views_are_tagged_but_not_generic_views)
{
	using image_view = iane::vulkan_image_view<float, 3>;
	using buffer_view = iane::vulkan_buffer_view<const float, 1>;
	static_assert(iane::concepts::VulkanView<image_view> && iane::concepts::VulkanView<buffer_view>);
	static_assert(!iane::concepts::AnyView<image_view> && !iane::concepts::AnyView<buffer_view>);
	static_assert(!iane::concepts::VulkanView<iane::host_image_view<float, 3>>);
	BOOST_TEST(true);
}

BOOST_AUTO_TEST_CASE(owners_move_their_resources)
{
	iane::vulkan_buffer_image<float, 1> buffer(context(), 4, iane::vulkan_buffer_options{
		.memory = iane::vulkan_memory::host_visible});
	const VkBuffer handle = buffer.handle();
	float* const mapped = buffer.host_view().pointer();
	mapped[2] = 7.0f;

	auto moved = std::move(buffer);
	BOOST_TEST((moved.handle() == handle));
	BOOST_TEST(moved.host_view().pointer() == mapped);
	BOOST_TEST(moved.const_host_view()[2] == 7.0f);

	iane::vulkan_buffer_image<float, 1> replacement(context(), 8, iane::vulkan_buffer_options{
		.memory = iane::vulkan_memory::host_visible});
	moved = std::move(replacement);
	BOOST_TEST(moved.dimensions() == 8);
	BOOST_TEST((moved.memory() == iane::vulkan_memory::host_visible));

	std::optional<iane::vulkan_image<float, 2>> image;
	image.emplace(context(), iane::math::size2_t{4, 4});
	const VkImage image_handle = image->handle();
	auto taken = std::move(*image);
	image.reset();
	BOOST_TEST((taken.handle() == image_handle));
}
