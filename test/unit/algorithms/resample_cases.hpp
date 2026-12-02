#pragma once

#include <iane/algorithms/resample.hpp>
#include <iane/execution/run_on.hpp>
#include <iane/image/image.hpp>
#include <iane/locator/sampling_image_locator.hpp>
#include <iane/resource/host/resource_host.hpp>
#include <iane/view/interpolated_view.hpp>

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace resample_tests {

// Map destination centers to edge-aligned source positions at twice the scale.
struct scale_x {
	IANE_DECL_HYBRID iane::math::vec2f operator()(iane::math::vec2f aPosition) const
	{
		aPosition[0] *= 2;
		return aPosition;
	}
};

// Select the plane midway between the two source slices.
struct middle_plane {
	IANE_DECL_HYBRID iane::math::vec3f operator()(iane::math::vec2f aPosition) const
	{
		return iane::math::vec3f{aPosition[0], aPosition[1], 1.0f};
	}
};

// Sample a subpixel offset on the backend executing the traversal.
template<iane::concepts::InterpolatedView TView>
struct sample_neighborhood {
	TView source;

	IANE_DECL_HYBRID void operator()(float& aOutput, iane::math::vec2i aIndex) const
	{
		const iane::sampling_image_locator locator(source,
			iane::math::vec2f{0.5f + aIndex[0], 0.5f + aIndex[1]});
		static_assert(iane::concepts::SamplingLocator<decltype(locator)>);
		aOutput = locator.sample(iane::math::vec2f{-0.5f, -0.5f});
	}
};

inline void check_resampling(iane::backend aBackend)
{
	using coord_t = iane::math::vec2i;
	iane::host_image<int, 2> input(6, 2);
	iane::host_image<float, 2> output(2, 2);
	for (int y = 0; y < 2; ++y) {
		for (int x = 0; x < 6; ++x) {
			input.view()[coord_t{x, y}] = 10 * (x + 4 * y);
		}
	}
	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), output.view(),
		[](auto aSource, auto aDestination, auto aExecution) {
			const auto crop = aSource.subview(coord_t{1, 0}, coord_t{4, 2});
			const auto linear = iane::make_interpolated_view(crop, iane::linear);
			static_assert(iane::concepts::InterpolatedView<decltype(linear)>);
			static_assert(std::same_as<typename decltype(linear)::value_type, int>);
			static_assert(std::same_as<decltype(linear.sample(iane::math::vec2f{})), float>);
			return iane::resample(linear, aDestination, scale_x{}, aExecution);
		});
	const float expected[]{15, 35, 55, 75};
	for (int i = 0; i < 4; ++i) {
		BOOST_TEST(output.pointer()[i] == expected[i]);
	}

	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), output.view(),
		[](auto aSource, auto aDestination, auto aExecution) {
			const auto crop = aSource.subview(coord_t{1, 0}, coord_t{4, 2});
			const auto linear = iane::make_interpolated_view(crop, iane::linear, iane::border_mode::zero);
			return iane::for_each_position(aDestination, sample_neighborhood{linear}, aExecution);
		});
	const float neighborhood[]{2.5f, 7.5f, 15.0f, 35.0f};
	for (int i = 0; i < 4; ++i) {
		BOOST_TEST(output.pointer()[i] == neighborhood[i]);
	}
}

inline void check_plane(iane::backend aBackend)
{
	iane::host_image<float, 3> volume(2, 2, 2);
	iane::host_image<float, 2> output(2, 2);
	for (int i = 0; i < 8; ++i) {
		volume.pointer()[i] = static_cast<float>(i);
	}
	iane::run_on(iane::run_options{.backend = aBackend}, volume.const_view(), output.view(),
		[](auto aSource, auto aDestination, auto aExecution) {
			return iane::resample(iane::make_interpolated_view(aSource, iane::linear),
				aDestination, middle_plane{}, aExecution);
		});
	for (int i = 0; i < 4; ++i) {
		BOOST_TEST(output.pointer()[i] == i + 2.0f);
	}
}

// Sample every position on the backend executing the traversal.
template<class TView>
struct sample_at {
	TView source;
	float offset;

	IANE_DECL_HYBRID void operator()(float& aOutput, iane::math::vec2i aIndex) const
	{
		aOutput = source.sample(iane::math::vec2f{0.25f * aIndex[0] + offset, 0.5f + 0.25f * aIndex[1]});
	}
};

// Kernel samplers: triangle equals linear, interpolating kernels reproduce texel centers.
inline void check_kernel_sampling(iane::backend aBackend)
{
	using coord_t = iane::math::vec2i;
	iane::host_image<float, 2> input(6, 4);
	for (int y = 0; y < 4; ++y) {
		for (int x = 0; x < 6; ++x) {
			input.view()[coord_t{x, y}] = static_cast<float>((x * 5 + y * 3) % 7);
		}
	}
	const auto sampled = [&](auto aMethod, float aOffset) {
		iane::host_image<float, 2> output(24, 12);
		iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), output.view(),
			[=](auto aSource, auto aDestination, auto aExecution) {
				const auto view = iane::make_interpolated_view(aSource, aMethod);
				return iane::for_each_position(aDestination, sample_at<decltype(view)>{view, aOffset}, aExecution);
			});
		return output;
	};
	const auto linear = sampled(iane::linear, 0.0f);
	const auto triangle = sampled(iane::triangle_kernel{}, 0.0f);
	float largest = 0.0f;
	for (int i = 0; i < 24 * 12; ++i) {
		largest = std::max(largest, std::abs(linear.pointer()[i] - triangle.pointer()[i]));
	}
	BOOST_TEST(largest < 1e-5f);
	// Columns 2, 6, 10, ... and every second row sample texel centers.
	for (const auto& [name, values] : {std::pair{"lanczos", sampled(iane::lanczos_kernel{3}, 0.0f)},
			 std::pair{"catmull_rom", sampled(iane::cubic_kernel::catmull_rom(), 0.0f)}}) {
		float error = 0.0f;
		for (int y = 0; y < 12; y += 4) {
			for (int x = 2; x < 24; x += 4) {
				error = std::max(error, std::abs(values.const_view()[coord_t{x, y}] -
					input.const_view()[coord_t{x / 4, y / 4}]));
			}
		}
		BOOST_TEST_CONTEXT(name) {
			BOOST_TEST(error < 1e-5f);
		}
	}
	BOOST_CHECK_THROW((void)iane::make_interpolated_view(input.const_view(), iane::gaussian_kernel{0.0f}),
		std::invalid_argument);
}

} // namespace resample_tests
