#define BOOST_TEST_MODULE iane_vulkan_copy
#include "vulkan_test_main.hpp"

BOOST_AUTO_TEST_CASE(image_round_trip_3d)
{
	const size3_t size{5, 4, 3};
	const auto input = numbered_volume(size, 1.0f);
	iane::vulkan_image<float, 3> image(context(), size);
	iane::copy(input.const_view(), image.view()).wait();
	const auto output = download(image);
	iane::for_each_position(output.const_view(), [&](float aValue, const vec3i& aPosition) {
		BOOST_TEST(aValue == input.const_view()[aPosition]);
	}).wait();
}

BOOST_AUTO_TEST_CASE(image_subview_copy_writes_only_the_box)
{
	const size3_t size{6, 5, 4};
	const vec3i corner{1, 2, 1};
	const size3_t box{3, 2, 2};
	iane::vulkan_image<float, 3> image(context(), size);
	iane::host_image<float, 3> zeros(size);
	iane::fill(zeros.view(), 0.0f).wait();
	iane::copy(zeros.const_view(), image.view()).wait();
	const auto brick = numbered_volume(box, 10.0f);
	const auto slot = image.view().subview(corner, box);
	BOOST_TEST((slot.origin() == corner));
	iane::copy(brick.const_view(), slot).wait();

	const auto output = download(image);
	iane::for_each_position(output.const_view(), [&](float aValue, const vec3i& aPosition) {
		const auto expected = inside(aPosition, corner, box) ? brick.const_view()[aPosition - corner] : 0.0f;
		BOOST_TEST(aValue == expected);
	}).wait();

	iane::host_image<float, 3> read_back(box);
	iane::copy(image.const_view().subview(corner, box), read_back.view()).wait();
	const vec3i probe{2, 1, 1};
	BOOST_TEST(read_back.const_view()[probe] == brick.const_view()[probe]);
}

BOOST_AUTO_TEST_CASE(host_visible_buffer_round_trip)
{
	const size3_t size{5, 3, 2};
	iane::vulkan_buffer_image<float, 3> buffer(context(), size, iane::vulkan_buffer_options{
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .memory = iane::vulkan_memory::host_visible});
	BOOST_TEST((buffer.memory() == iane::vulkan_memory::host_visible));
	BOOST_TEST(buffer.size_bytes() == 5u * 3u * 2u * sizeof(float));

	// Host writes through the mapping are visible to a later transfer.
	const auto input = numbered_volume(size, 1.0f);
	iane::copy(input.const_view(), buffer.host_view()).wait();
	iane::host_image<float, 3> through_gpu(size);
	iane::copy(buffer.const_view(), through_gpu.view()).wait();
	iane::for_each_position(through_gpu.const_view(), [&](float aValue, const vec3i& aPosition) {
		BOOST_TEST(aValue == input.const_view()[aPosition]);
	}).wait();

	// A completed transfer is visible through the mapping.
	const auto update = numbered_volume(size, 100.0f);
	iane::copy(update.const_view(), buffer.view()).wait();
	const auto mapped = buffer.const_host_view();
	iane::for_each_position(update.const_view(), [&](float aValue, const vec3i& aPosition) {
		BOOST_TEST(mapped[aPosition] == aValue);
	}).wait();
}

BOOST_AUTO_TEST_CASE(device_local_buffer_has_no_host_view)
{
	iane::vulkan_buffer_image<std::uint32_t, 1> buffer(context(), 3);
	BOOST_TEST((buffer.memory() == iane::vulkan_memory::device_local));
	BOOST_TEST(buffer.size_bytes() == 12u);
	BOOST_CHECK_THROW(buffer.host_view(), std::logic_error);
	const auto& readonly = buffer;
	BOOST_CHECK_THROW(readonly.const_host_view(), std::logic_error);

	iane::vulkan_buffer_image<std::uint8_t, 1> padded(context(), 5, iane::vulkan_buffer_options{
		.memory = iane::vulkan_memory::host_visible});
	BOOST_TEST(padded.size_bytes() == 8u);
	BOOST_TEST(padded.host_view().dimensions() == 5);
}
