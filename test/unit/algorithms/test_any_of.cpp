#define BOOST_TEST_MODULE iane_any_of_cpu
#include <boost/test/included/unit_test.hpp>

#include "any_of_cases.hpp"
#include <iane/view/make_view.hpp>

#include <stdexcept>

BOOST_AUTO_TEST_CASE(expressions_and_subviews) { meta_tests::check_any_of(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(parallel_matches_empty_sources_and_invalid_results)
{
	int values[1000]{};
	int result = 5;
	const auto source = iane::host::make_view<int, 1>(values, 1000);
	const auto flag = iane::host::make_view<int, 1>(&result, 1);
	const iane::cpu_policy policy{4, 8, nullptr};
	iane::any_of(source, meta_tests::is_negative{}, flag, policy).wait();
	BOOST_TEST(result == 0);
	std::fill_n(values, 1000, -1);
	iane::any_of(source, meta_tests::is_negative{}, flag, policy).wait();
	BOOST_TEST(result == 1);
	iane::any_of(iane::host::make_view<int, 1>(nullptr, 0), meta_tests::is_negative{}, flag).wait();
	BOOST_TEST(result == 0);
	BOOST_CHECK_THROW(iane::any_of(source, meta_tests::is_negative{}, source), std::invalid_argument);
	BOOST_CHECK_THROW(iane::any_of(source, meta_tests::is_negative{},
		iane::host::make_view<int, 1>(nullptr, 0)), std::invalid_argument);
}
