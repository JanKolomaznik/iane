#define BOOST_TEST_MODULE iane_copy_cpu
#include <boost/test/included/unit_test.hpp>

#include "copy_cases.hpp"

#include <iane/concepts.hpp>
#include <iane/view/device_image_view.hpp>
#include <iane/algorithms/fill.hpp>
#include <iane/algorithms/for_each.hpp>

#include <array>

namespace {

using host_image_t = iane::host_image<int, 3>;
using host_view_t = host_image_t::view_t;
using const_host_view_t = host_image_t::const_view_t;
using device_view_t = iane::device_image_view<int, 3>;
using generated_view_t = meta_tests::host_pattern<host_view_t>;

static_assert(iane::concepts::WritableImage<host_image_t>);
static_assert(iane::concepts::ReadableView<generated_view_t>);
static_assert(!iane::concepts::MemoryView<generated_view_t>);
static_assert(!iane::concepts::WritableView<const_host_view_t>);
static_assert(iane::concepts::TransformViews<const_host_view_t, host_view_t>);
static_assert(!iane::concepts::TransformViews<const_host_view_t, device_view_t>);
static_assert(iane::concepts::TransferViews<const_host_view_t, device_view_t>);
static_assert(!iane::concepts::TransferViews<device_view_t, const_host_view_t>);
static_assert(!iane::concepts::MatchingViewRank<host_view_t, iane::host_image<int, 2>::view_t>);

} // namespace

BOOST_AUTO_TEST_CASE(images_2d) { meta_tests::check_copy<2>(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(images_3d) { meta_tests::check_copy<3>(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(images_4d) { meta_tests::check_copy<4>(iane::backend::cpu); }

template<class TLeft, class TRight>
concept can_zip = requires(TLeft aLeft, TRight aRight) {
	iane::zip_view(aLeft, aRight, meta_tests::add_pixels{});
};

using host_expression = decltype(iane::constant_view(const_host_view_t{}, 1));
using vector_expression = decltype(iane::constant_view(const_host_view_t{}, iane::math::vec2i{}));
static_assert(!iane::concepts::WritableView<vector_expression>);
using device_expression = decltype(iane::constant_view(device_view_t{}, 1));
static_assert(can_zip<host_expression, const_host_view_t>);
static_assert(!can_zip<host_expression, device_expression>);
static_assert(!can_zip<host_expression, iane::const_host_image_view<int, 2>>);

BOOST_AUTO_TEST_CASE(procedural_copy)
{
	meta_tests::check_procedural_copy(iane::backend::cpu);
}

BOOST_AUTO_TEST_CASE(procedural_views_are_lazy_and_check_zip_extents)
{
	iane::host_image<int, 1> input(3);
	auto mapped = iane::map_view(input.const_view(), meta_tests::double_pixel{});
	input.pointer()[1] = 4;
	BOOST_TEST(mapped[1] == 8);
	input.pointer()[1] = 9;
	BOOST_TEST(mapped[1] == 18);

	iane::host_image<int, 1> short_input(2);
	auto constant = iane::constant_view(short_input.const_view(), 1);
	BOOST_CHECK_THROW(iane::zip_view(mapped, constant, meta_tests::add_pixels{}), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(view_algebra)
{
	meta_tests::check_view_algebra(iane::backend::cpu);
}

template<class TLeft, class TRight>
concept can_add_views = requires(TLeft aLeft, TRight aRight) { aLeft + aRight; };

static_assert(can_add_views<host_expression, const_host_view_t>);
static_assert(!can_add_views<host_expression, device_expression>);

BOOST_AUTO_TEST_CASE(view_algebra_checks_extents)
{
	iane::host_image<int, 1> input(3);
	iane::host_image<int, 1> short_input(2);
	BOOST_CHECK_THROW(input.const_view() + short_input.const_view(), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(contiguous_rows_of_subviews)
{
	using extents_t = iane::host_image<int, 3>::extents_t;
	iane::host_image<int, 3> input(extents_t{6, 5, 4});
	for (int i = 0; i < 6 * 5 * 4; ++i) {
		input.pointer()[i] = i;
	}
	iane::host_image<int, 3> output(extents_t{7, 6, 5});
	iane::fill(output.view(), -1).wait();
	const extents_t box{3, 2, 2};
	const auto from = extents_t{2, 1, 1};
	const auto to = extents_t{1, 3, 2};
	iane::copy(input.const_view().subview(from, box), output.view().subview(to, box)).wait();
	iane::for_each_position(output.const_view(), [&](int aValue, const iane::math::vec3i& aPosition) {
		bool inside = true;
		for (int i = 0; i < 3; ++i) inside &= aPosition[i] >= to[i] && aPosition[i] < to[i] + box[i];
		const auto expected = inside ? input.const_view()[aPosition - to + from] : -1;
		BOOST_TEST(aValue == expected);
	}).wait();
}

BOOST_AUTO_TEST_CASE(strided_rows_copy_pixel_by_pixel)
{
	// Every other element of a packed row forms a row with a strided first axis.
	std::array<int, 8> storage{0, 10, 1, 11, 2, 12, 3, 13};
	const iane::const_host_image_view<int, 1> even(storage.data(), 4, 2 * int(sizeof(int)));
	iane::host_image<int, 1> output(4);
	iane::copy(even, output.view()).wait();
	for (int i = 0; i < 4; ++i) {
		BOOST_TEST(output.const_view()[i] == i);
	}

	std::array<int, 8> target{};
	const iane::host_image_view<int, 1> odd(target.data() + 1, 4, 2 * int(sizeof(int)));
	iane::copy(output.const_view(), odd).wait();
	BOOST_TEST((target == std::array<int, 8>{0, 0, 0, 1, 0, 2, 0, 3}));
}

BOOST_AUTO_TEST_CASE(copy_onto_the_same_view_keeps_pixels)
{
	iane::host_image<int, 2> image(iane::host_image<int, 2>::extents_t{3, 2});
	for (int i = 0; i < 6; ++i) {
		image.pointer()[i] = i + 1;
	}
	iane::copy(image.const_view(), image.view()).wait();
	for (int i = 0; i < 6; ++i) {
		BOOST_TEST(image.pointer()[i] == i + 1);
	}
}
