#define BOOST_TEST_MODULE iane_scan_cpu
#include <boost/test/included/unit_test.hpp>

#include "scan_cases.hpp"
#include <iane/view/make_view.hpp>

#include <limits>
#include <stdexcept>

BOOST_AUTO_TEST_CASE(shapes_and_modes_with_different_schedules)
{
	iane::cpu_executor executor(8);
	for (const auto policy : {iane::cpu_policy{}, iane::cpu_policy{2, 1, nullptr}, iane::cpu_policy{8, 1, &executor},
			iane::cpu_policy{8, 31, &executor}, iane::cpu_policy{16, 4096, &executor}}) {
		meta_tests::check_scan_shapes(iane::backend::cpu, policy);
	}
}

BOOST_AUTO_TEST_CASE(subview_expression) { meta_tests::check_scan_subview_expression(iane::backend::cpu); }
BOOST_AUTO_TEST_CASE(large_reductions) { meta_tests::check_large_reductions(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(readable_inclusive_scans_need_no_scratch_and_chunk_count_is_bounded)
{
	using meta_tests::plus_u64;
	iane::host_image<std::uint64_t, 1> image(100000);
	iane::fill(image.view(), std::uint64_t{1});
	// A tiny grain must not create one scratch value per source element.
	auto context = iane::make_execution_context(iane::cpu_policy{8, 1, nullptr});
	auto inclusive = context.prepare(iane::inclusive_scan(plus_u64{}, std::uint64_t{}), image.view(), image.view());
	BOOST_TEST(context.scratch_capacity() == 0u);
	context.run(inclusive, image.view(), image.view()).wait();
	BOOST_TEST(image.view()[99999] == 100000u);
	auto exclusive = context.prepare(iane::exclusive_scan(plus_u64{}, std::uint64_t{}), image.view(), image.view());
	BOOST_TEST(context.scratch_capacity() > 0u);
	BOOST_TEST(context.scratch_capacity() <= 32 * sizeof(std::uint64_t));
	context.run(exclusive, image.view(), image.view()).wait();
	BOOST_TEST(image.view()[0] == 0u);
	BOOST_TEST(image.view()[2] == 3u);
}

BOOST_AUTO_TEST_CASE(empty_views_and_invalid_arguments)
{
	using coord_t = iane::math::vec2i;
	const meta_tests::plus_u64 plus;
	const auto no_rows = iane::host::make_view<std::uint64_t, 2>(nullptr, coord_t{3, 0});
	const auto no_columns = iane::host::make_view<std::uint64_t, 2>(nullptr, coord_t{0, 3});
	for (const auto view : {no_rows, no_columns}) {
		for (const auto policy : {iane::cpu_policy{}, iane::cpu_policy{8, 1, nullptr}}) {
			iane::inclusive_scan(view, view, plus, std::uint64_t{}, policy).wait();
			iane::inclusive_scan_along<0>(view, view, plus, std::uint64_t{}, policy).wait();
			iane::inclusive_scan_along<1>(view, view, plus, std::uint64_t{}, policy).wait();
		}
	}
	BOOST_CHECK_THROW(iane::inclusive_scan(no_rows, no_columns, plus, std::uint64_t{}), std::invalid_argument);
	std::uint64_t values[]{2, 3, 5};
	const auto line = iane::host::make_view<std::uint64_t, 1>(values, 3);
	BOOST_CHECK_THROW(iane::inclusive_scan(line, line, plus, std::uint64_t{}, iane::cpu_policy{0, 1, nullptr}),
		std::invalid_argument);
	BOOST_CHECK_THROW(iane::inclusive_scan(line, line, plus, std::uint64_t{}, iane::cpu_policy{1, 0, nullptr}),
		std::invalid_argument);
	// Partition arithmetic must remain valid for extreme scheduling values.
	constexpr auto largest = std::numeric_limits<std::size_t>::max();
	auto context = iane::make_execution_context(iane::cpu_policy{largest, 1, nullptr});
	BOOST_CHECK_NO_THROW(context.prepare(iane::reduce(plus, std::uint64_t{}), line, line.subview(0, 1)));
}
