#define BOOST_TEST_MODULE iane_for_each_cpu
#include <boost/test/included/unit_test.hpp>

#include "for_each_cases.hpp"

#include <iane/algorithms/transform.hpp>
#include <iane/view/make_view.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <set>

BOOST_AUTO_TEST_CASE(images_2d) { meta_tests::check_for_each<2>(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(images_3d) { meta_tests::check_for_each<3>(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(images_4d) { meta_tests::check_for_each<4>(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(empty_domain)
{
	using image_t = iane::host_image<int, 4>;
	image_t empty(image_t::extents_t{2, 2, 0, 3});
	int visits = 0;
	iane::for_each(empty.view(), [&](int&) { ++visits; });
	BOOST_TEST(visits == 0);
}

BOOST_AUTO_TEST_CASE(parallel_policy_visits_each_strided_pixel_once)
{
	using coord_t = iane::math::vec2i;
	iane::host_image<int, 2> image(coord_t{7, 5});
	iane::for_each(image.view(), [](int& aPixel) { aPixel = 0; });
	auto crop = image.view().subview(coord_t{1, 1}, coord_t{5, 3});
	std::thread::id workers[15];
	iane::for_each_position(crop, [&](int& aPixel, const coord_t& aPosition) {
		++aPixel;
		workers[aPosition[0] + 5 * aPosition[1]] = std::this_thread::get_id();
	}, iane::cpu_policy{.threads = 3, .grain_size = 4}).wait();

	for (int y = 0; y < 5; ++y) {
		for (int x = 0; x < 7; ++x) {
			const coord_t position{x, y};
			BOOST_TEST(image.const_view()[position] == (x >= 1 && x <= 5 && y >= 1 && y <= 3 ? 1 : 0));
		}
	}
	const std::set<std::thread::id> distinct_workers(std::begin(workers), std::end(workers));
	BOOST_TEST(distinct_workers.size() == 3u);
}

BOOST_AUTO_TEST_CASE(cpu_policy_errors_reach_the_caller)
{
	iane::host_image<int, 1> image(17);
	iane::host_image<int, 1> output(17);
	BOOST_CHECK_THROW(iane::copy(image.const_view(), output.view(),
		iane::cpu_policy{.threads = 0}), std::invalid_argument);
	BOOST_CHECK_THROW(iane::for_each(image.view(), [](int&) {},
		iane::cpu_policy{.grain_size = 0}), std::invalid_argument);
	BOOST_CHECK_THROW(iane::for_each_position(image.view(), [](int&, int aPosition) {
		if (aPosition == 16) {
			throw std::logic_error("worker failure");
		}
	}, (iane::cpu_policy{.threads = 3, .grain_size = 4})), std::logic_error);
}

BOOST_AUTO_TEST_CASE(executor_reuses_workers_for_traversal_and_transforms)
{
	iane::cpu_executor executor(3);
	const iane::cpu_policy policy{.threads = 4, .grain_size = 1, .executor = &executor};
	iane::host_image<int, 1> source(3);
	iane::host_image<int, 1> middle(3);
	iane::host_image<int, 1> output(3);
	std::barrier ready(3);
	using threads_t = std::array<std::thread::id, 3>;
	threads_t traversal{}, transform{}, positioned{};
	iane::for_each_position(source.view(), [&](int& aValue, int aPosition) {
		ready.arrive_and_wait();
		traversal[aPosition] = std::this_thread::get_id();
		aValue = aPosition;
	}, policy);
	iane::transform(source.const_view(), middle.view(), [&](int aValue) {
		ready.arrive_and_wait();
		transform[aValue] = std::this_thread::get_id();
		return aValue;
	}, policy);
	iane::transform_position(middle.const_view(), output.view(), [&](int aValue, int aPosition) {
		ready.arrive_and_wait();
		positioned[aPosition] = std::this_thread::get_id();
		return aValue + aPosition;
	}, policy);

	for (int i = 0; i < 3; ++i) {
		BOOST_TEST(output.view()[i] == 2 * i);
	}
	BOOST_TEST((traversal.front() == std::this_thread::get_id()));
	const auto thread_set = [](const threads_t& aIds) {
		return std::set(aIds.begin(), aIds.end());
	};
	BOOST_TEST(thread_set(traversal).size() == 3u);
	BOOST_TEST((thread_set(traversal) == thread_set(transform)));
	BOOST_TEST((thread_set(traversal) == thread_set(positioned)));
}

BOOST_AUTO_TEST_CASE(executor_reentrant_calls_and_callback_copies)
{
	iane::cpu_executor executor(3);
	const iane::cpu_policy policy{.threads = 3, .grain_size = 2, .executor = &executor};
	iane::host_image<int, 1> output(6);
	std::barrier ready(3);
	iane::for_each(output.view(), [&, calls = 0](int& aValue) mutable {
		if (calls == 0) {
			ready.arrive_and_wait();
		}
		++calls;
		int storage[8]{};
		auto nested = iane::host::make_view<int, 1>(storage, 8);
		int index = 0;
		iane::for_each(nested, [&](int& aPixel) { aPixel = ++index; }, policy);
		aValue = calls == 1 ? storage[0] : storage[7];
	}, policy);
	for (int i = 0; i < 6; ++i) {
		BOOST_TEST(output.view()[i] == (i % 2 == 0 ? 1 : 8));
	}
}

BOOST_AUTO_TEST_CASE(executor_drains_workers_on_callback_exception_and_can_be_reused)
{
	iane::cpu_executor executor(3);
	const iane::cpu_policy policy{.threads = 3, .grain_size = 1, .executor = &executor};
	iane::host_image<int, 1> output(3);
	for (int failing_worker : {0, 1}) {
		std::barrier ready(3);
		std::atomic<int> completed = 0;
		BOOST_CHECK_THROW(iane::for_each_position(output.view(), [&](int&, int aPosition) {
			ready.arrive_and_wait();
			if (aPosition == failing_worker) {
				throw std::logic_error("executor callback failure");
			}
			completed.fetch_add(1, std::memory_order_relaxed);
		}, policy), std::logic_error);
		BOOST_TEST(completed.load() == 2);
	}
}
