#pragma once

#include <iane/algorithms/copy.hpp>
#include <iane/algorithms/resize.hpp>
#include <iane/execution/run_on.hpp>
#include <iane/image/image.hpp>
#include <iane/resource/host/resource_host.hpp>

#include <boost/test/unit_test.hpp>

#include <cmath>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace resize_tests {

using coord_t = iane::math::vec2i;
using rgb_t = iane::math::vector<float, 3>;

// Resize on the selected backend through a prepared operation and an execution context.
template<class TPixel, int tDim, class TKernel>
iane::host_image<TPixel, tDim> resized(iane::backend aBackend, const iane::host_image<TPixel, tDim>& aInput,
	typename iane::math::dim_traits<tDim>::extents_t aSize, TKernel aKernel, iane::resize_options aOptions = {})
{
	iane::host_image<TPixel, tDim> output(aSize);
	iane::run_prepared_on(iane::run_options{.backend = aBackend}, std::tuple{aInput.const_view()}, output.view(),
		[&](auto aSource, auto aDestination, auto aExecution) {
			using policy_t = iane::view_policy<decltype(aDestination)>;
			auto context = std::make_shared<iane::execution_context<policy_t>>(static_cast<policy_t>(aExecution));
			auto operation = std::make_shared<decltype(context->prepare(iane::resize(aKernel, aOptions), aSource,
				aDestination))>(context->prepare(iane::resize(aKernel, aOptions), aSource, aDestination));
			return [=] { return context->run(*operation, aSource, aDestination); };
		});
	return output;
}

// Every kernel of the library with a printable name.
template<class TFunction>
void for_each_kernel(TFunction aFunction)
{
	aFunction("box", iane::box_kernel{});
	aFunction("triangle", iane::triangle_kernel{});
	aFunction("catmull_rom", iane::cubic_kernel::catmull_rom());
	aFunction("mitchell", iane::cubic_kernel::mitchell());
	aFunction("lanczos3", iane::lanczos_kernel{3});
	aFunction("lanczos2", iane::lanczos_kernel{2});
	aFunction("gaussian", iane::gaussian_kernel{0.6f});
}

inline void check_constants(iane::backend aBackend)
{
	iane::host_image<float, 2> constant(17, 9);
	for (int y = 0; y < 9; ++y) {
		for (int x = 0; x < 17; ++x) {
			constant.view()[coord_t{x, y}] = 0.75f;
		}
	}
	for_each_kernel([&](const char* aName, auto aKernel) {
		for (const coord_t size : {coord_t{5, 4}, coord_t{40, 21}, coord_t{17, 9}}) {
			const auto output = resized(aBackend, constant, size, aKernel);
			float largest = 0.0f;
			for (int y = 0; y < size[1]; ++y) {
				for (int x = 0; x < size[0]; ++x) {
					largest = std::max(largest, std::abs(output.const_view()[coord_t{x, y}] - 0.75f));
				}
			}
			BOOST_TEST_CONTEXT(aName << ' ' << size[0] << 'x' << size[1]) {
				BOOST_TEST(largest < 1e-5f);
			}
		}
	});
}

// Interpolating kernels reproduce the input at equal extents.
inline void check_identity(iane::backend aBackend)
{
	iane::host_image<float, 2> pattern(11, 7);
	for (int y = 0; y < 7; ++y) {
		for (int x = 0; x < 11; ++x) {
			pattern.view()[coord_t{x, y}] = static_cast<float>((x * 7 + y * 3) % 5);
		}
	}
	const auto check = [&](const char* aName, auto aKernel) {
		const auto same = resized(aBackend, pattern, coord_t{11, 7}, aKernel);
		float largest = 0.0f;
		for (int y = 0; y < 7; ++y) {
			for (int x = 0; x < 11; ++x) {
				largest = std::max(largest,
					std::abs(same.const_view()[coord_t{x, y}] - pattern.const_view()[coord_t{x, y}]));
			}
		}
		BOOST_TEST_CONTEXT(aName) {
			BOOST_TEST(largest < 1e-5f);
		}
	};
	check("box", iane::box_kernel{});
	check("triangle", iane::triangle_kernel{});
	check("catmull_rom", iane::cubic_kernel::catmull_rom());
	check("lanczos3", iane::lanczos_kernel{3});
}

// Halving a linear ramp keeps it linear away from the clamped border, for vector pixels too.
inline void check_ramp(iane::backend aBackend)
{
	iane::host_image<rgb_t, 2> input(64, 48);
	const auto ramp = [](float aX, float aY) { return 0.25f + 0.01f * aX - 0.02f * aY; };
	for (int y = 0; y < 48; ++y) {
		for (int x = 0; x < 64; ++x) {
			const float value = ramp(static_cast<float>(x), static_cast<float>(y));
			input.view()[coord_t{x, y}] = rgb_t{value, 2 * value, -value};
		}
	}
	for_each_kernel([&](const char* aName, auto aKernel) {
		const auto output = resized(aBackend, input, coord_t{32, 24}, aKernel);
		float largest = 0.0f;
		for (int y = 5; y < 19; ++y) {
			for (int x = 5; x < 27; ++x) {
				// Destination center x maps to source position 2x + 0.5.
				const float expected = ramp(2 * x + 0.5f, 2 * y + 0.5f);
				const auto pixel = output.const_view()[coord_t{x, y}];
				largest = std::max({largest, std::abs(pixel[0] - expected), std::abs(pixel[1] - 2 * expected),
					std::abs(pixel[2] + expected)});
			}
		}
		BOOST_TEST_CONTEXT(aName) {
			BOOST_TEST(largest < 1e-4f);
		}
	});
}

// Shrinking a pixel-scale checkerboard must average it out rather than alias it.
inline void check_antialiasing(iane::backend aBackend)
{
	iane::host_image<float, 2> input(60, 60);
	for (int y = 0; y < 60; ++y) {
		for (int x = 0; x < 60; ++x) {
			input.view()[coord_t{x, y}] = static_cast<float>((x + y) % 2);
		}
	}
	for_each_kernel([&](const char* aName, auto aKernel) {
		const auto output = resized(aBackend, input, coord_t{13, 13}, aKernel);
		float largest = 0.0f;
		for (int y = 3; y < 10; ++y) {
			for (int x = 3; x < 10; ++x) {
				largest = std::max(largest, std::abs(output.const_view()[coord_t{x, y}] - 0.5f));
			}
		}
		// A box evaluated at tap centers covers a varying number of source pixels.
		BOOST_TEST_CONTEXT(aName) {
			BOOST_TEST(largest < (std::string(aName) == "box" ? 0.12f : 0.05f));
		}
	});
}

// Lanczos overshoots at a step edge; the optional clamp keeps the range.
inline void check_clamp(iane::backend aBackend)
{
	iane::host_image<float, 2> step(16, 4);
	for (int y = 0; y < 4; ++y) {
		for (int x = 0; x < 16; ++x) {
			step.view()[coord_t{x, y}] = x < 8 ? 0.0f : 1.0f;
		}
	}
	const auto range = [&](const iane::host_image<float, 2>& aImage) {
		float low = 1.0f, high = 0.0f;
		for (int x = 0; x < 37; ++x) {
			low = std::min(low, aImage.const_view()[coord_t{x, 1}]);
			high = std::max(high, aImage.const_view()[coord_t{x, 1}]);
		}
		return std::pair{low, high};
	};
	const auto free = range(resized(aBackend, step, coord_t{37, 4}, iane::lanczos_kernel{3}));
	BOOST_TEST((free.first < -0.01f && free.second > 1.01f));
	const auto clamped = range(resized(aBackend, step, coord_t{37, 4}, iane::lanczos_kernel{3},
		iane::resize_options{iane::value_range{0.0f, 1.0f}}));
	BOOST_TEST((clamped.first == 0.0f && clamped.second == 1.0f));
}

// Ranks other than two: a line and a volume, each shrinking and growing along different axes.
inline void check_other_ranks(iane::backend aBackend)
{
	using vec3i = iane::math::vec3i;
	const auto plane = [](float aX, float aY, float aZ) { return 0.5f + 0.01f * aX - 0.02f * aY + 0.015f * aZ; };
	iane::host_image<float, 1> line(40);
	for (int x = 0; x < 40; ++x) {
		line.view()[x] = plane(static_cast<float>(x), 0, 0);
	}
	iane::host_image<float, 3> volume(vec3i{24, 20, 16});
	for (int z = 0; z < 16; ++z) {
		for (int y = 0; y < 20; ++y) {
			for (int x = 0; x < 24; ++x) {
				volume.view()[vec3i{x, y, z}] = plane(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
			}
		}
	}
	for_each_kernel([&](const char* aName, auto aKernel) {
		BOOST_TEST_CONTEXT(aName) {
			// 40 -> 20 halves; destination center x maps to source 2x + 0.5.
			const auto shrunk = resized(aBackend, line, 20, aKernel);
			float lineError = 0.0f;
			for (int x = 4; x < 16; ++x) {
				lineError = std::max(lineError, std::abs(shrunk.const_view()[x] - plane(2 * x + 0.5f, 0, 0)));
			}
			BOOST_TEST(lineError < 1e-4f);
			// x halves, y keeps its extent, z doubles: source positions 2x + 0.5, y and (z - 0.5) / 2.
			const auto changed = resized(aBackend, volume, vec3i{12, 20, 32}, aKernel);
			float volumeError = 0.0f;
			for (int z = 8; z < 24; ++z) {
				for (int y = 4; y < 16; ++y) {
					for (int x = 3; x < 9; ++x) {
						const float expected = plane(2 * x + 0.5f, static_cast<float>(y), (z - 0.5f) / 2);
						volumeError = std::max(volumeError, std::abs(changed.const_view()[vec3i{x, y, z}] - expected));
					}
				}
			}
			// Enlarging z: box samples the nearest slice and Lanczos reproduces a ramp only approximately.
			const std::string name = aName;
			const float tolerance = name == "box" ? 5e-3f : (name.rfind("lanczos", 0) == 0 ? 1e-3f : 1e-4f);
			BOOST_TEST(volumeError < tolerance);
		}
	});
	// A volume keeps a constant; the identity holds for an interpolating kernel.
	const auto same = resized(aBackend, volume, vec3i{24, 20, 16}, iane::lanczos_kernel{3});
	float identity = 0.0f;
	for (int z = 0; z < 16; ++z) {
		for (int y = 0; y < 20; ++y) {
			for (int x = 0; x < 24; ++x) {
				identity = std::max(identity, std::abs(same.const_view()[vec3i{x, y, z}] -
					volume.const_view()[vec3i{x, y, z}]));
			}
		}
	}
	BOOST_TEST(identity < 1e-5f);
}

inline void check_invalid_arguments()
{
	iane::host_image<float, 2> input(4, 4), output(2, 2);
	const auto source = input.const_view();
	const auto destination = output.view();
	BOOST_CHECK_THROW((void)iane::resize(iane::gaussian_kernel{0.0f}).prepare(source, destination, iane::cpu_policy{}),
		std::invalid_argument);
	BOOST_CHECK_THROW((void)iane::resize(iane::lanczos_kernel{0}).prepare(source, destination, iane::cpu_policy{}),
		std::invalid_argument);
	BOOST_CHECK_THROW((void)iane::resize(iane::box_kernel{}, {iane::value_range{1.0f, 0.0f}})
		.prepare(source, destination, iane::cpu_policy{}), std::invalid_argument);
	auto state = iane::resize(iane::box_kernel{}).prepare(source, destination, iane::cpu_policy{});
	std::vector<std::byte> memory(state.scratch_bytes());
	iane::scratch_space<iane::cpu_policy> scratch(memory.data(), memory.size());
	iane::host_image<float, 2> other(3, 3);
	BOOST_CHECK_THROW(state.run(source, other.view(), scratch, iane::cpu_policy{}), std::invalid_argument);
	state.run(source, destination, scratch, iane::cpu_policy{});
}

} // namespace resize_tests
