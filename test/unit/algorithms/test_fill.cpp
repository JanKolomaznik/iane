#define BOOST_TEST_MODULE iane_fill_cpu
#include <boost/test/included/unit_test.hpp>

#include "fill_cases.hpp"
#include <iane/view/make_view.hpp>

namespace {

// Check that invalid destinations and values are rejected during overload resolution.
template<class TView, class TValue>
concept can_fill = requires(TView aView, TValue aValue) { iane::fill(aView, aValue); };

static_assert(can_fill<iane::host_image_view<int, 1>, int>);
static_assert(!can_fill<iane::const_host_image_view<int, 1>, int>);
static_assert(!can_fill<iane::host_image_view<int, 1>, meta_tests::pixel>);

} // namespace

BOOST_AUTO_TEST_CASE(images_2d) { meta_tests::check_fill<2>(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(images_3d) { meta_tests::check_fill<3>(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(images_4d) { meta_tests::check_fill<4>(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(subview) { meta_tests::check_fill_subview(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(strided_parallel_assignment_and_conversion)
{
	int storage[18];
	std::fill_n(storage, 18, -1);
	iane::host_image_view<int, 2> view(storage, iane::math::vec2i{3, 3},
		iane::math::vec2i{2 * sizeof(int), 6 * sizeof(int)});
	iane::fill(view, 7.5, iane::cpu_policy{.threads = 3, .grain_size = 2}).wait();
	for (int i = 0; i < 18; ++i) {
		BOOST_TEST(storage[i] == (i % 2 == 0 ? 7 : -1));
	}
}

BOOST_AUTO_TEST_CASE(empty_and_aliased_value)
{
	iane::fill(iane::host::make_view<int, 1>(nullptr, 0), 42).wait();
	int storage[]{3, 5, 7};
	iane::fill(iane::host::make_view<int, 1>(storage, 3), storage[1]).wait();
	for (auto value : storage) {
		BOOST_TEST(value == 5);
	}
}
