#pragma once

#include "algorithm_test_views.hpp"
#include <iane/algorithms/any_of.hpp>
#include <iane/view/procedural.hpp>

namespace meta_tests {

struct is_negative {
	IANE_DECL_HYBRID bool operator()(int aValue) const { return aValue < 0; }
};

struct subtract {
	IANE_DECL_HYBRID int operator()(int aLeft, int aRight) const { return aLeft - aRight; }
};

// Check expressions and subviews, including matches excluded by a subview.
inline void check_any_of(iane::backend aBackend)
{
	using coord_t = iane::math::vec2i;
	iane::host_image<int, 2> input(coord_t{301, 17});
	iane::host_image<int, 2> result(coord_t{1, 1});
	const auto run = [&](bool aInnerOnly) {
		result.pointer()[0] = 42;
		iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), result.view(),
			[aInnerOnly](auto aSource, auto aResult, auto aExecution) {
				const auto selected = aInnerOnly ? aSource.subview(coord_t{1, 1}, coord_t{299, 15}) : aSource;
				const auto difference = iane::zip_view(selected, iane::constant_view(selected, 1), subtract{});
				return iane::any_of(difference, is_negative{}, aResult, aExecution);
			});
		return result.pointer()[0];
	};
	std::fill_n(input.pointer(), 301 * 17, 1);
	BOOST_TEST(run(false) == 0);
	input.view()[coord_t{300, 16}] = 0;
	BOOST_TEST(run(false) == 1);
	BOOST_TEST(run(true) == 0);
	std::fill_n(input.pointer(), 301 * 17, 0);
	BOOST_TEST(run(true) == 1);
}

} // namespace meta_tests
