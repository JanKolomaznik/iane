#define BOOST_TEST_MODULE iane_integral_image_cpu
#include <boost/test/included/unit_test.hpp>

#include "integral_image_cases.hpp"
#include <iane/view/make_view.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

BOOST_AUTO_TEST_CASE(tables_and_box_sums_in_one_to_three_dimensions)
{
	meta_tests::check_integral_images(iane::backend::cpu);
}

BOOST_AUTO_TEST_CASE(box_sum_in_a_transform) { meta_tests::check_box_filter(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(documented_example_schedules_and_table_padding)
{
	using coord_t = iane::math::vec2i;
	const std::uint32_t input[]{1, 2, 3, 4, 5, 6};
	const std::uint32_t expected[]{0, 0, 0, 0, 0, 1, 3, 6, 0, 5, 12, 21};
	const auto source = iane::host::make_const_view<std::uint32_t, 2>(input, coord_t{3, 2});
	iane::cpu_executor executor(4);
	for (const auto policy : {iane::cpu_policy{}, iane::cpu_policy{4, 1, &executor}}) {
		iane::host_image<std::uint32_t, 2> storage(coord_t{6, 5});
		iane::fill(storage.view(), 77u);
		const auto table = storage.view().subview(coord_t{1, 1}, coord_t{4, 3});
		iane::integral_image(source, table, meta_tests::add_u32{}, 0u, policy).wait();
		for (int y = 0; y < 5; ++y) {
			for (int x = 0; x < 6; ++x) {
				const bool inside = x >= 1 && x < 5 && y >= 1 && y < 4;
				BOOST_TEST((storage.const_view()[coord_t{x, y}]) == (inside ? expected[x - 1 + 4 * (y - 1)] : 77u));
			}
		}
		BOOST_TEST(iane::box_sum(table, coord_t{1, 0}, coord_t{3, 2}, meta_tests::subtract_u32{}) == 16u);
	}
}

BOOST_AUTO_TEST_CASE(empty_sources_and_invalid_extents)
{
	using coord_t = iane::math::vec2i;
	for (auto extent : {coord_t{0, 3}, coord_t{3, 0}, coord_t{0, 0}}) {
		const auto source = iane::host::make_const_view<std::uint32_t, 2>(nullptr, extent);
		iane::host_image<std::uint32_t, 2> table(coord_t{extent[0] + 1, extent[1] + 1});
		iane::fill(table.view(), 9u);
		iane::integral_image(source, table.view(), meta_tests::add_u32{}, 0u).wait();
		const auto count = static_cast<std::size_t>(extent[0] + 1) * (extent[1] + 1);
		BOOST_TEST(std::all_of(table.pointer(), table.pointer() + count, [](auto aValue) { return aValue == 0; }));
	}
	iane::host_image<std::uint32_t, 2> source(coord_t{3, 2});
	for (auto extent : {coord_t{3, 2}, coord_t{4, 2}, coord_t{5, 3}, coord_t{0, 3}}) {
		iane::host_image<std::uint32_t, 2> table(extent);
		BOOST_CHECK_THROW(iane::integral_image(source.const_view(), table.view(), meta_tests::add_u32{}, 0u),
			std::invalid_argument);
	}
}
