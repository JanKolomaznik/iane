#pragma once

#include "algorithm_test_views.hpp"
#include <iane/algorithms/fill.hpp>
#include <iane/algorithms/reduce.hpp>
#include <iane/algorithms/scan.hpp>
#include <iane/view/procedural.hpp>

#include <cstdint>
#include <vector>

namespace meta_tests {

// Compose modular affine functions. This is associative but not commutative, so it detects reordering.
struct affine {
	std::uint32_t scale;
	std::uint32_t offset;
};

IANE_DECL_HYBRID inline bool operator==(affine aLeft, affine aRight)
{
	return aLeft.scale == aRight.scale && aLeft.offset == aRight.offset;
}

struct compose {
	IANE_DECL_HYBRID affine operator()(affine aFirst, affine aSecond) const
	{
		return {aFirst.scale * aSecond.scale, aFirst.offset * aSecond.scale + aSecond.offset};
	}
};

struct make_affine {
	IANE_DECL_HYBRID affine operator()(std::uint32_t aValue) const { return {2 * aValue + 1, aValue + 3}; }
};

struct plus_u64 {
	IANE_DECL_HYBRID std::uint64_t operator()(std::uint64_t aLeft, std::uint64_t aRight) const
	{
		return aLeft + aRight;
	}
};

// Hide reads through this destination to select the scratch-based implementation.
template<class TView>
struct write_only_base {
	using value_type = typename TView::value_type;
	using coord_t = typename TView::coord_t;
	using extents_t = typename TView::extents_t;
	static constexpr int dimension = TView::dimension;

	struct reference {
		value_type* target;

		IANE_CUDA_HD_WARNING_DISABLE
		IANE_DECL_HYBRID void operator=(const value_type& aValue) const { *target = aValue; }
	};

	TView view;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID extents_t dimensions() const { return view.dimensions(); }

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID reference operator[](const coord_t& aPosition) const { return {&view[aPosition]}; }
};

template<class TView>
struct write_only_host : write_only_base<TView> {
	using is_host_view_tag = void;
};

template<class TView>
struct write_only_device : write_only_base<TView> {
	using is_device_view_tag = void;
};

template<class TView>
auto make_write_only(TView aView)
{
	using result_t = std::conditional_t<iane::concepts::HostView<TView>,
		write_only_host<TView>, write_only_device<TView>>;
	static_assert(!iane::concepts::ReadableView<result_t>);
	return result_t{{aView}};
}

constexpr affine scan_seed{5, 7};

// Calculate a reference along one axis, or over the complete image when the axis is negative.
template<int tAxis, int tDim>
std::vector<affine> scan_reference(const iane::host_image<affine, tDim>& aInput, bool aInclusive)
{
	using coord_t = typename iane::host_image<affine, tDim>::view_t::coord_t;
	const auto extent = aInput.dimensions();
	const auto count = iane::math::detail::element_count<tDim>(extent);
	std::vector<affine> result(count);
	std::size_t step = 1;
	for (int i = 0; i < tAxis; ++i) {
		step *= iane::math::detail::axis(extent, i);
	}
	for (std::size_t i = 0; i < count; ++i) {
		const auto position = iane::math::detail::coordinate_at<tDim, coord_t>(i, extent);
		bool first = i == 0;
		if constexpr (tAxis >= 0) {
			first = iane::math::detail::axis(position, tAxis) == 0;
		}
		const auto before = first ? scan_seed :
			(aInclusive ? result[i - step] : compose{}(result[i - step], aInput.pointer()[i - step]));
		result[i] = aInclusive ? compose{}(before, aInput.pointer()[i]) : before;
	}
	return result;
}

enum class scan_mode { direct, in_place, write_only, exclusive, exclusive_in_place };

template<int tAxis, int tDim>
void check_scan_mode(iane::backend aBackend, typename iane::host_image<affine, tDim>::extents_t aExtent,
	iane::cpu_policy aCpuPolicy, scan_mode aMode)
{
	iane::host_image<affine, tDim> input(aExtent);
	iane::host_image<affine, tDim> output(aExtent);
	const auto count = iane::math::detail::element_count<tDim>(aExtent);
	for (std::size_t i = 0; i < count; ++i) {
		input.pointer()[i] = make_affine{}(static_cast<std::uint32_t>(i * 17 + i / 11));
	}
	const bool inclusive = aMode == scan_mode::direct || aMode == scan_mode::in_place ||
		aMode == scan_mode::write_only;
	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), output.view(),
		[=](auto aSource, auto aDestination, auto aExecution) {
			using view_t = decltype(aDestination);
			auto policy = static_cast<iane::view_policy<view_t>>(aExecution);
			if constexpr (iane::concepts::HostView<view_t>) {
				policy = aCpuPolicy;
			}
			const bool in_place = aMode == scan_mode::in_place || aMode == scan_mode::exclusive_in_place;
			if (in_place) {
				iane::copy(aSource, aDestination, policy).wait();
			}
			if (aMode == scan_mode::direct || aMode == scan_mode::in_place) {
				const auto scan = [&](auto aInput) {
					if constexpr (tAxis < 0) {
						return iane::inclusive_scan(aInput, aDestination, compose{}, scan_seed, policy);
					} else {
						return iane::inclusive_scan_along<tAxis>(aInput, aDestination, compose{}, scan_seed, policy);
					}
				};
				return in_place ? scan(aDestination) : scan(aSource);
			}
			auto context = iane::make_execution_context(policy);
			const auto run = [&](auto aAlgorithm, auto aInput, auto aOutput) {
				auto operation = context.prepare(aAlgorithm, aInput, aOutput);
				const auto result = context.run(operation, aInput, aOutput);
				result.wait();
				return result;
			};
			if (aMode == scan_mode::write_only) {
				const auto target = make_write_only(aDestination);
				if constexpr (tAxis < 0) {
					return run(iane::inclusive_scan(compose{}, scan_seed), aSource, target);
				} else {
					return run(iane::inclusive_scan_along<tAxis>(compose{}, scan_seed), aSource, target);
				}
			}
			const auto exclusive = [&](auto aInput) {
				if constexpr (tAxis < 0) {
					return run(iane::exclusive_scan(compose{}, scan_seed), aInput, aDestination);
				} else {
					return run(iane::exclusive_scan_along<tAxis>(compose{}, scan_seed), aInput, aDestination);
				}
			};
			return in_place ? exclusive(aDestination) : exclusive(aSource);
		});

	const auto expected = scan_reference<tAxis>(input, inclusive);
	std::size_t mismatches = 0;
	for (std::size_t i = 0; i < count; ++i) {
		mismatches += !(output.pointer()[i] == expected[i]);
	}
	BOOST_TEST(mismatches == 0u);
}

template<int tAxis, int tDim>
void check_scan_modes(iane::backend aBackend, typename iane::host_image<affine, tDim>::extents_t aExtent,
	iane::cpu_policy aCpuPolicy = {})
{
	for (auto mode : {scan_mode::direct, scan_mode::in_place, scan_mode::write_only,
			scan_mode::exclusive, scan_mode::exclusive_in_place}) {
		BOOST_TEST_CONTEXT("axis " << tAxis << ", mode " << static_cast<int>(mode) << ", threads "
			<< aCpuPolicy.threads << ", grain " << aCpuPolicy.grain_size) {
			check_scan_mode<tAxis, tDim>(aBackend, aExtent, aCpuPolicy, mode);
		}
	}
}

inline void check_scan_shapes(iane::backend aBackend, iane::cpu_policy aCpuPolicy = {})
{
	using coord2 = iane::math::vec2i;
	using coord3 = iane::math::vector<int, 3>;
	// Cover exact chunk boundaries, uneven tails, few long lines, many short lines, and rank three.
	for (int length : {1, 2, 127, 128, 129, 255, 256, 257, 5000}) {
		check_scan_modes<-1, 1>(aBackend, length, aCpuPolicy);
		check_scan_modes<0, 1>(aBackend, length, aCpuPolicy);
	}
	for (auto extent : {coord2{1031, 3}, coord2{3, 1031}, coord2{129, 70}, coord2{1, 257}, coord2{2500, 2}}) {
		check_scan_modes<-1, 2>(aBackend, extent, aCpuPolicy);
		check_scan_modes<0, 2>(aBackend, extent, aCpuPolicy);
		check_scan_modes<1, 2>(aBackend, extent, aCpuPolicy);
	}
	check_scan_modes<-1, 3>(aBackend, coord3{67, 5, 4}, aCpuPolicy);
	check_scan_modes<0, 3>(aBackend, coord3{307, 2, 3}, aCpuPolicy);
	check_scan_modes<1, 3>(aBackend, coord3{70, 9, 3}, aCpuPolicy);
	check_scan_modes<2, 3>(aBackend, coord3{70, 3, 9}, aCpuPolicy);
}

// Preserve padding around the destination and evaluate an expression without storing it first.
inline void check_scan_subview_expression(iane::backend aBackend)
{
	using coord_t = iane::math::vec2i;
	iane::host_image<std::uint32_t, 2> input(coord_t{700, 3});
	iane::host_image<affine, 2> output(coord_t{703, 6});
	for (int i = 0; i < 700 * 3; ++i) {
		input.pointer()[i] = static_cast<std::uint32_t>(i);
	}
	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), output.view(),
		[](auto aSource, auto aDestination, auto aExecution) {
			iane::fill(aDestination, affine{91, 93}, aExecution);
			return iane::inclusive_scan_along<0>(iane::map_view(aSource, make_affine{}),
				aDestination.subview(coord_t{1, 2}, coord_t{700, 3}), compose{}, scan_seed, aExecution);
		});
	std::size_t mismatches = 0;
	for (int y = 0; y < 6; ++y) {
		auto total = scan_seed;
		for (int x = 0; x < 703; ++x) {
			auto expected = affine{91, 93};
			if (x >= 1 && x < 701 && y >= 2 && y < 5) {
				total = compose{}(total, make_affine{}(input.const_view()[coord_t{x - 1, y - 2}]));
				expected = total;
			}
			mismatches += !(output.const_view()[coord_t{x, y}] == expected);
		}
	}
	BOOST_TEST(mismatches == 0u);
}

// Exercise full and per-line reductions with many chunks.
inline void check_large_reductions(iane::backend aBackend)
{
	using coord_t = iane::math::vec2i;
	const coord_t extent{300007, 3};
	iane::host_image<std::uint32_t, 2> input(extent);
	iane::host_image<std::uint64_t, 1> totals(4);
	std::uint64_t expected[4]{11, 11, 11, 11};
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const auto value = static_cast<std::uint32_t>(x * 13 + y);
			input.view()[coord_t{x, y}] = value;
			expected[y] += value;
			expected[3] += value;
		}
	}
	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), totals.view(),
		[](auto aSource, auto aTotals, auto aExecution) {
			auto context = iane::make_execution_context(static_cast<iane::view_policy<decltype(aTotals)>>(aExecution));
			const auto lines = aTotals.subview(0, 3);
			const auto scalar = aTotals.subview(3, 1);
			auto per_line = context.prepare(iane::reduce_along<0>(plus_u64{}, std::uint64_t{11}), aSource, lines);
			auto complete = context.prepare(iane::reduce(plus_u64{}, std::uint64_t{11}), aSource, scalar);
			context.run(per_line, aSource, lines);
			const auto result = context.run(complete, aSource, scalar);
			result.wait();
			return result;
		});
	for (int i = 0; i < 4; ++i) {
		BOOST_TEST(totals.pointer()[i] == expected[i]);
	}
}

} // namespace meta_tests
