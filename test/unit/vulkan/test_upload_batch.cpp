#define BOOST_TEST_MODULE iane_vulkan_upload_batch
#include "vulkan_test_main.hpp"

BOOST_AUTO_TEST_CASE(upload_batch_records_into_caller_command_buffer)
{
	const size3_t tile{3, 3, 2};
	iane::vulkan_image<float, 3> atlas(context(), size3_t{6, 3, 4});
	iane::vulkan_buffer_image<float, 1> buffer(context(), 16);
	iane::vulkan_upload_batch batch(context(), 4096);

	const std::array<vec3i, 3> corners{vec3i{0, 0, 0}, vec3i{3, 0, 0}, vec3i{3, 0, 2}};
	std::vector<iane::host_image_view<float, 3>> staging;
	for (const auto& corner : corners) staging.push_back(batch.add(atlas.view().subview(corner, tile)));
	const iane::vulkan_buffer_view<float, 1> tail(context(), buffer.handle(), 5, 8 * sizeof(float));
	auto buffer_staging = batch.add(tail);
	BOOST_TEST(batch.size() == 4u);
	BOOST_TEST(batch.used_bytes() % 4 == 0u);

	iane::for_each_position(iane::index_view<1>(int(staging.size())), [&](int, int aItem) {
		iane::copy(numbered_volume(tile, 100.0f * float(aItem + 1)).const_view(), staging[aItem]).wait();
	}, iane::cpu_policy{.threads = 2, .grain_size = 1}).wait();
	for (int i = 0; i < 5; ++i) buffer_staging[i] = float(-i);

	gDevice->run([&](VkCommandBuffer aCommand) {
		batch.record(aCommand);
		iane::detail::vulkan_barrier(aCommand, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	});
	batch.clear();
	BOOST_TEST(batch.empty());
	BOOST_TEST(batch.used_bytes() == 0u);

	const auto output = download(atlas);
	for (std::size_t item = 0; item < corners.size(); ++item) {
		const auto expected = numbered_volume(tile, 100.0f * float(item + 1));
		iane::for_each_position(expected.const_view(), [&](float aValue, const vec3i& aPosition) {
			BOOST_TEST(output.const_view()[corners[item] + aPosition] == aValue);
		}).wait();
	}
	iane::host_image<float, 1> values(5);
	iane::copy(iane::vulkan_buffer_view<const float, 1>(context(), buffer.handle(), 5, 8 * sizeof(float)),
		values.view()).wait();
	for (int i = 0; i < 5; ++i) BOOST_TEST(values.const_view()[i] == float(-i));
}

BOOST_AUTO_TEST_CASE(upload_batch_stage_and_submit)
{
	const size3_t size{4, 3, 2};
	const auto volume = numbered_volume(size3_t{6, 5, 4}, 0.0f);
	const auto strided = volume.const_view().subview(vec3i{1, 1, 1}, size);
	iane::vulkan_image<float, 3> image(context(), size);
	iane::vulkan_upload_batch batch(context(), 1024);
	batch.stage(strided, image.view());
	BOOST_TEST(batch.size() == 1u);
	batch.submit();
	BOOST_TEST(batch.empty());

	const auto output = download(image);
	iane::for_each_position(output.const_view(), [&](float aValue, const vec3i& aPosition) {
		BOOST_TEST(aValue == strided[aPosition]);
	}).wait();
	BOOST_CHECK_THROW(batch.stage(volume.const_view(), image.view()), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(upload_batch_capacity_and_padding)
{
	iane::vulkan_buffer_image<std::uint8_t, 1> bytes(context(), 8);
	iane::vulkan_upload_batch batch(context(), 32);
	const iane::vulkan_buffer_view<std::uint8_t, 1> first(context(), bytes.handle(), 3);
	BOOST_TEST(batch.fits(first));
	auto staged = batch.add(first);
	BOOST_TEST(batch.used_bytes() == 4u);
	BOOST_TEST(static_cast<unsigned>(staged.pointer()[3]) == 0u);

	const iane::vulkan_buffer_view<std::uint8_t, 1> large(context(), bytes.handle(), 17, 4);
	BOOST_TEST(!batch.fits(large));
	BOOST_CHECK_THROW(batch.add(large), std::length_error);
	BOOST_TEST(batch.size() == 1u);

	const iane::vulkan_buffer_view<std::uint8_t, 1> empty(context(), bytes.handle(), 0);
	BOOST_TEST(batch.add(empty).dimensions() == 0);
	BOOST_TEST(batch.size() == 1u);

	const iane::vulkan_buffer_view<std::uint8_t, 1> misaligned(context(), bytes.handle(), 2, 2);
	BOOST_CHECK_THROW(batch.add(misaligned), std::invalid_argument);
	BOOST_CHECK_THROW(iane::vulkan_upload_batch(context(), 0), std::invalid_argument);
}
