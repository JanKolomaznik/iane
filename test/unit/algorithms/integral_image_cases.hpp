#pragma once

#include "algorithm_test_views.hpp"
#include <iane/algorithms/integral_image.hpp>
#include <iane/algorithms/transform.hpp>
#include <iane/view/procedural.hpp>

#include <cstdint>

namespace meta_tests {

struct add_u32 {
	IANE_DECL_HYBRID std::uint32_t operator()(std::uint32_t aLeft, std::uint32_t aRight) const
	{
		return aLeft + aRight;
	}
};

struct subtract_u32 {
	IANE_DECL_HYBRID std::uint32_t operator()(std::uint32_t aLeft, std::uint32_t aRight) const
	{
		return aLeft - aRight;
	}
};

// Make complete table sums wrap while keeping every tested box sum representable.
struct large_sample {
	IANE_DECL_HYBRID std::uint32_t operator()(std::uint32_t aValue) const { return 10000000u + aValue; }
};

inline int test_min(int aLeft, int aRight) { return aLeft < aRight ? aLeft : aRight; }

template<int tDim>
void check_integral_image(iane::backend aBackend, typename iane::host_image<std::uint32_t, tDim>::extents_t aExtent)
{
	using image_t = iane::host_image<std::uint32_t, tDim>;
	using coord_t = typename image_t::view_t::coord_t;
	using iane::math::detail::axis;
	auto table_extent = aExtent;
	for (int i = 0; i < tDim; ++i) {
		++axis(table_extent, i);
	}
	image_t input(aExtent);
	image_t table(table_extent);
	const auto count = iane::math::detail::element_count<tDim>(aExtent);
	for (std::size_t i = 0; i < count; ++i) {
		input.pointer()[i] = static_cast<std::uint32_t>(i * 29 % 1009);
	}
	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), table.view(),
		[](auto aSource, auto aTable, auto aExecution) {
			// Initial values must not survive in the border or affect the result.
			iane::fill(aTable, 12345u, aExecution);
			return iane::integral_image(iane::map_view(aSource, large_sample{}), aTable,
				add_u32{}, 0u, aExecution);
		});

	std::size_t border_errors = 0;
	std::size_t box_errors = 0;
	coord_t position{};
	do {
		bool border = false;
		for (int i = 0; i < tDim; ++i) {
			border |= axis(position, i) == 0;
		}
		border_errors += border && table.const_view()[position] != 0;
	} while (iane::math::detail::advance<tDim>(position, table_extent));
	for (std::size_t sample = 0; sample < count; sample += 1 + count / 97) {
		const auto begin = iane::math::detail::coordinate_at<tDim, coord_t>(sample, aExtent);
		auto end = begin;
		auto size = aExtent;
		for (int i = 0; i < tDim; ++i) {
			axis(end, i) = test_min(axis(begin, i) + 1 + static_cast<int>((sample + i) % 5), axis(aExtent, i));
			axis(size, i) = axis(end, i) - axis(begin, i);
		}
		std::uint32_t expected = 0;
		coord_t offset{};
		do {
			auto element = begin;
			for (int i = 0; i < tDim; ++i) {
				axis(element, i) += axis(offset, i);
			}
			expected += large_sample{}(input.const_view()[element]);
		} while (iane::math::detail::advance<tDim>(offset, size));
		box_errors += iane::box_sum(table.const_view(), begin, end, subtract_u32{}) != expected;
		box_errors += iane::box_sum(table.const_view(), begin, begin, subtract_u32{}) != 0;
	}
	BOOST_TEST(border_errors == 0u);
	BOOST_TEST(box_errors == 0u);
}

inline void check_integral_images(iane::backend aBackend)
{
	check_integral_image<1>(aBackend, 1);
	check_integral_image<1>(aBackend, 5000);
	check_integral_image<2>(aBackend, iane::math::vec2i{1, 1});
	check_integral_image<2>(aBackend, iane::math::vec2i{301, 211});
	check_integral_image<2>(aBackend, iane::math::vec2i{3001, 2});
	check_integral_image<2>(aBackend, iane::math::vec2i{2, 3001});
	check_integral_image<3>(aBackend, iane::math::vector<int, 3>{71, 13, 7});
}

// Evaluate a clipped 3 x 3 box on the selected backend.
template<class TTable>
struct box_filter {
	TTable table;
	iane::math::vec2i size;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID std::uint32_t operator()(std::uint32_t, const iane::math::vec2i& aPosition) const
	{
		iane::math::vec2i begin{};
		iane::math::vec2i end{};
		for (int i = 0; i < 2; ++i) {
			begin[i] = aPosition[i] > 0 ? aPosition[i] - 1 : 0;
			end[i] = aPosition[i] + 2 < size[i] ? aPosition[i] + 2 : size[i];
		}
		return iane::box_sum(table, begin, end, subtract_u32{});
	}
};

inline void check_box_filter(iane::backend aBackend)
{
	using coord_t = iane::math::vec2i;
	const coord_t size{67, 43};
	iane::host_image<std::uint32_t, 2> input(size);
	iane::host_image<std::uint32_t, 2> table(coord_t{68, 44});
	iane::host_image<std::uint32_t, 2> output(size);
	for (int i = 0; i < 67 * 43; ++i) {
		input.pointer()[i] = static_cast<std::uint32_t>(i * 7 % 101);
	}
	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), table.view(),
		[](auto aSource, auto aTable, auto aExecution) {
			return iane::integral_image(aSource, aTable, add_u32{}, 0u, aExecution);
		});
	iane::run_on(iane::run_options{.backend = aBackend},
		std::tuple{input.const_view(), table.const_view()}, output.view(),
		[size](auto aSource, auto aTable, auto aDestination, auto aExecution) {
			return iane::transform_position(aSource, aDestination,
				box_filter<decltype(aTable)>{aTable, size}, aExecution);
		});
	std::size_t mismatches = 0;
	for (int y = 0; y < 43; ++y) {
		for (int x = 0; x < 67; ++x) {
			std::uint32_t expected = 0;
			for (int yy = y > 0 ? y - 1 : 0; yy <= test_min(y + 1, 42); ++yy) {
				for (int xx = x > 0 ? x - 1 : 0; xx <= test_min(x + 1, 66); ++xx) {
					expected += input.const_view()[coord_t{xx, yy}];
				}
			}
			mismatches += output.const_view()[coord_t{x, y}] != expected;
		}
	}
	BOOST_TEST(mismatches == 0u);
}

} // namespace meta_tests
