#pragma once

#include "algorithm_test_views.hpp"
#include <iane/algorithms/fill.hpp>

namespace meta_tests {

template<int tDim>
void check_fill(iane::backend aBackend)
{
	auto output = make_input<tDim>();
	iane::run_on(iane::run_options{.backend = aBackend}, output.view(),
		[](auto aDestination, auto aExecution) {
			return iane::fill(aDestination, pixel{17, -9}, aExecution);
		});
	check_pixels(output, [](int, int, int) { return pixel{17, -9}; });
}

inline void check_fill_subview(iane::backend aBackend)
{
	using coord_t = iane::math::vec2i;
	iane::host_image<int, 2> output(coord_t{7, 5});
	iane::run_on(iane::run_options{.backend = aBackend}, output.view(),
		[](auto aDestination, auto aExecution) {
			iane::fill(aDestination, -1, aExecution);
			return iane::fill(aDestination.subview(coord_t{1, 1}, coord_t{3, 2}), 42, aExecution);
		});
	for (int y = 0; y < 5; ++y) {
		for (int x = 0; x < 7; ++x) {
			BOOST_TEST(output.pointer()[x + 7 * y] ==
				(x >= 1 && x < 4 && y >= 1 && y < 3 ? 42 : -1));
		}
	}
}

} // namespace meta_tests
