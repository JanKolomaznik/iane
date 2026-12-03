#define BOOST_TEST_MODULE iane_index_view_tests
#include <boost/test/included/unit_test.hpp>

#include <iane/algorithms/copy.hpp>
#include <iane/algorithms/for_each.hpp>
#include <iane/execution/cpu_executor.hpp>
#include <iane/image/image.hpp>
#include <iane/math/linear_index.hpp>
#include <iane/resource/host/resource_host.hpp>
#include <iane/view/procedural.hpp>

#include <atomic>
#include <concepts>
#include <vector>

using iane::math::size3_t;
using iane::math::vec3i;

BOOST_AUTO_TEST_CASE(index_view_yields_coordinates)
{
	const auto domain = iane::index_view<3>(size3_t{4, 3, 2});
	static_assert(iane::concepts::ReadableView<decltype(domain)>);
	static_assert(iane::concepts::HostView<decltype(domain)>);
	BOOST_TEST((domain.dimensions() == size3_t{4, 3, 2}));
	const vec3i probe{3, 1, 1};
	BOOST_TEST((domain[probe] == probe));
	BOOST_CHECK_THROW(iane::index_view<2>(iane::math::size2_t{-1, 2}), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(index_view_runs_parallel_tasks)
{
	constexpr int tasks = 37;
	std::vector<std::atomic<int>> visits(tasks);
	iane::cpu_executor executor(3);
	const iane::cpu_policy policy{.threads = 3, .grain_size = 1, .executor = &executor};
	iane::for_each_position(iane::index_view<1>(tasks), [&](int aValue, int aTask) {
		BOOST_TEST(aValue == aTask);
		++visits[aTask];
	}, policy).wait();
	for (const auto& count : visits) BOOST_TEST(count.load() == 1);

	iane::for_each_position(iane::index_view<1>(0), [&](int, int) { BOOST_FAIL("empty domain"); }).wait();
}

BOOST_AUTO_TEST_CASE(index_view_drives_generate_view)
{
	const size3_t size{3, 2, 2};
	iane::host_image<int, 3> output(size);
	const auto ramp = iane::generate_view(iane::index_view<3>(size), [size](const vec3i& aPosition) {
		return int(iane::math::linear_index(aPosition, size));
	});
	iane::copy(ramp, output.view()).wait();
	for (int i = 0; i < 12; ++i) {
		BOOST_TEST(output.const_view()[iane::math::coordinate_at<3>(i, size)] == i);
	}
}

BOOST_AUTO_TEST_CASE(linear_index_round_trip)
{
	const size3_t size{5, 4, 3};
	BOOST_TEST(iane::math::linear_index(vec3i{0, 0, 0}, size) == 0u);
	BOOST_TEST(iane::math::linear_index(vec3i{1, 0, 0}, size) == 1u);
	BOOST_TEST(iane::math::linear_index(vec3i{0, 1, 0}, size) == 5u);
	BOOST_TEST(iane::math::linear_index(vec3i{4, 3, 2}, size) == 59u);
	for (std::size_t i = 0; i < 60; ++i) {
		BOOST_TEST(iane::math::linear_index(iane::math::coordinate_at<3>(i, size), size) == i);
	}
	BOOST_TEST(iane::math::linear_index(7, 10) == 7u);
	BOOST_TEST(iane::math::coordinate_at<1>(7, 10) == 7);
}

BOOST_AUTO_TEST_CASE(backend_traits_follow_view_tags)
{
	using host_domain = decltype(iane::index_view<2>(iane::math::size2_t{1, 1}));
	using device_domain = decltype(iane::device_index_view<2>(iane::math::size2_t{1, 1}));
	static_assert(std::same_as<iane::view_backend<host_domain>, iane::cpu_backend>);
	static_assert(std::same_as<iane::view_backend<device_domain>, iane::cuda_backend>);
	static_assert(std::same_as<iane::view_policy<host_domain>, iane::cpu_policy>);
	static_assert(std::same_as<iane::view_execution<iane::host_image_view<float, 3>>, iane::cpu_execution>);
	BOOST_TEST(true);
}
