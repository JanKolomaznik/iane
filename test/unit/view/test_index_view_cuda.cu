#define BOOST_TEST_MODULE iane_index_view_cuda
#include "../algorithms/cuda_test_main.hpp"

#include <iane/algorithms/copy.hpp>
#include <iane/image/image.hpp>
#include <iane/math/linear_index.hpp>
#include <iane/resource/cuda/resource_cuda.hpp>
#include <iane/resource/host/resource_host.hpp>
#include <iane/view/procedural.hpp>

namespace {

// Store the packed linear index of each coordinate.
struct linear_pixel {
	iane::math::size3_t size;

	IANE_DECL_HYBRID int operator()(const iane::math::vec3i& aPosition) const
	{
		return int(iane::math::linear_index(aPosition, size));
	}
};

} // namespace

BOOST_AUTO_TEST_CASE(device_index_view_drives_generate_view)
{
	const iane::math::size3_t size{5, 3, 2};
	static_assert(iane::concepts::DeviceView<decltype(iane::device_index_view<3>(size))>);
	iane::device_image<int, 3> device(size);
	const auto ramp = iane::generate_view(iane::device_index_view<3>(size), linear_pixel{size});
	iane::copy(ramp, device.view()).wait();
	iane::host_image<int, 3> host(size);
	iane::copy(device.const_view(), host.view()).wait();
	for (int i = 0; i < 30; ++i) {
		BOOST_TEST(host.const_view()[iane::math::coordinate_at<3>(i, size)] == i);
	}
}

BOOST_AUTO_TEST_CASE(cuda_backend_traits)
{
	using device_domain = decltype(iane::device_index_view<1>(1));
	static_assert(std::is_same_v<iane::view_policy<device_domain>, iane::cuda_policy>);
	static_assert(std::is_same_v<iane::view_execution<device_domain>, iane::cuda_execution>);
	BOOST_TEST(true);
}
