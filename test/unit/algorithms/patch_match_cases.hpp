#pragma once

#include <iane/algorithms/copy.hpp>
#include <iane/algorithms/fill.hpp>
#include <iane/algorithms/patch_match.hpp>
#include <iane/execution/run_on.hpp>
#include <iane/image/image.hpp>
#include <iane/resource/host/resource_host.hpp>

#include <boost/test/unit_test.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace patch_tests {

using coord_t = iane::math::vec2i;
using match_t = iane::patch::source_match;
template<int tK>
using entry_t = iane::patch::nearest<match_t, tK>;
template<int tK>
using field_t = iane::host_image<entry_t<tK>, 2>;
using image_t = iane::host_image<float, 2>;

// Fill an image with unique-looking noise so every patch has a single exact match.
inline image_t noise_image(coord_t aExtent, std::uint32_t aSeed)
{
	image_t image(aExtent);
	for (int y = 0; y < aExtent[1]; ++y) {
		for (int x = 0; x < aExtent[0]; ++x) {
			iane::math::random_stream random(aSeed, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
			image.view()[coord_t{x, y}] = random.uniform();
		}
	}
	return image;
}

// Sample the source at a fixed offset, so the exact match of query q is q + offset.
inline image_t shifted(const image_t& aSource, coord_t aExtent, coord_t aOffset)
{
	image_t image(aExtent);
	const auto size = aSource.dimensions();
	for (int y = 0; y < aExtent[1]; ++y) {
		for (int x = 0; x < aExtent[0]; ++x) {
			const int sx = std::clamp(x + aOffset[0], 0, size[0] - 1);
			const int sy = std::clamp(y + aOffset[1], 0, size[1] - 1);
			image.view()[coord_t{x, y}] = aSource.const_view()[coord_t{sx, sy}];
		}
	}
	return image;
}

template<class TSource>
auto make_space(TSource aSource, int aRadius)
{
	const auto size = aSource.dimensions();
	return iane::patch::translation_space<>{coord_t{size[0], size[1]}, 1, aRadius};
}

template<class TTarget, class TSource>
auto make_cost(TTarget aTarget, TSource aSource, int aRadius)
{
	return iane::patch::make_ssd_cost(aTarget, iane::patch::view_set<TSource>(aSource), aRadius);
}

// Allocate working storage on the backend of a view under test.
template<class TValue, class TView>
auto backend_image(coord_t aExtent)
{
#if defined(__CUDACC__)
	if constexpr (iane::concepts::DeviceView<TView>) {
		return iane::device_image<TValue, 2>(aExtent);
	} else
#endif
	{
		return iane::host_image<TValue, 2>(aExtent);
	}
}

template<class TView>
auto policy_of(TView, auto aExecution)
{
	return static_cast<iane::view_policy<TView>>(aExecution);
}

// Run a translation search of the target against the source and return the field.
template<int tK = 1>
field_t<tK> search(iane::backend aBackend, const image_t& aTarget, const image_t& aSource,
	iane::patch::search_options aOptions, int aRuns, int aRadius = 2)
{
	field_t<tK> field(aTarget.dimensions());
	iane::run_on(iane::run_options{.backend = aBackend}, std::tuple{aTarget.const_view(), aSource.const_view()},
		field.view(), [&](auto aTargetView, auto aSourceView, auto aField, auto aExecution) {
			const auto policy = policy_of(aField, aExecution);
			const auto space = make_space(aSourceView, aRadius);
			const auto cost = make_cost(aTargetView, aSourceView, aRadius);
			const iane::patch::all_queries queries{aTargetView.dimensions()};
			iane::patch::initialize(space, cost, queries, aField, 7, policy);
			auto context = iane::make_execution_context(policy);
			auto operation = context.prepare(iane::patch::patch_match(space, cost, aOptions), queries, aField);
			auto result = context.run(operation, queries, aField);
			for (int i = 1; i < aRuns; ++i) {
				result = context.run(operation, queries, aField);
			}
			result.wait();
			return result;
		});
	return field;
}

// Count queries whose exact match is a valid candidate but was not found.
inline int missed_shift(const field_t<1>& aField, coord_t aOffset, coord_t aSourceExtent, int aRadius)
{
	const auto extent = aField.dimensions();
	int missed = 0;
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const coord_t expected{x + aOffset[0], y + aOffset[1]};
			// Target patches at the border are clamped, so their exact match does not cost zero.
			if (x < aRadius || y < aRadius || x >= extent[0] - aRadius || y >= extent[1] - aRadius) {
				continue;
			}
			if (expected[0] < aRadius || expected[1] < aRadius || expected[0] >= aSourceExtent[0] - aRadius ||
			    expected[1] >= aSourceExtent[1] - aRadius) {
				continue;
			}
			const auto& entry = aField.const_view()[coord_t{x, y}];
			missed += !(entry.candidate[0].position == expected) || entry.cost[0] != 0.0f;
		}
	}
	return missed;
}

inline void check_shift_recovery(iane::backend aBackend, iane::patch::schedule aSchedule)
{
	const coord_t source_extent{96, 80};
	const coord_t offset{9, -6};
	const auto source = noise_image(source_extent, 3);
	const auto target = shifted(source, coord_t{80, 72}, offset);
	const auto field = search(aBackend, target, source,
		iane::patch::search_options{.schedule = aSchedule, .iterations = 4, .seed = 11}, 2);
	BOOST_TEST(missed_shift(field, offset, source_extent, 2) == 0);
}

// Start from the known shift disturbed by up to two pixels and refine it with local propagation.
inline void check_refinement(iane::backend aBackend, iane::patch::schedule aSchedule)
{
	constexpr int radius = 2;
	const coord_t source_extent{96, 80};
	const coord_t target_extent{80, 72};
	const coord_t offset{9, -6};
	const auto source = noise_image(source_extent, 3);
	const auto target = shifted(source, target_extent, offset);
	field_t<1> initial(target_extent);
	for (int y = 0; y < target_extent[1]; ++y) {
		for (int x = 0; x < target_extent[0]; ++x) {
			iane::math::random_stream random(17, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
			auto& entry = initial.view()[coord_t{x, y}];
			const coord_t error{random.uniform_int(-2, 2), random.uniform_int(-2, 2)};
			entry.candidate[0] = match_t{coord_t{x + offset[0], y + offset[1]} + error, 0};
			entry.cost[0] = 0.0f;
		}
	}
	field_t<1> field(target_extent);
	iane::run_on(iane::run_options{.backend = aBackend},
		std::tuple{target.const_view(), source.const_view(), initial.const_view()}, field.view(),
		[&](auto aTargetView, auto aSourceView, auto aInitial, auto aField, auto aExecution) {
			const auto policy = policy_of(aField, aExecution);
			const auto space = make_space(aSourceView, radius);
			const auto cost = make_cost(aTargetView, aSourceView, radius);
			const iane::patch::all_queries queries{target_extent};
			iane::copy(aInitial, aField, aExecution);
			auto context = iane::make_execution_context(policy);
			auto operation = context.prepare(iane::patch::patch_match(space, cost,
				iane::patch::search_options{.schedule = aSchedule, .iterations = 6, .seed = 2}), queries, aField);
			return context.run(operation, queries, aField);
		});
	BOOST_TEST(missed_shift(field, offset, source_extent, radius) == 0);
}

// Record each query's best cost after every run so costs can be compared across runs.
inline void check_costs_never_increase(iane::backend aBackend, iane::patch::schedule aSchedule)
{
	const coord_t extent{64, 48};
	const auto source = noise_image(extent, 5);
	const auto target = noise_image(extent, 6);
	constexpr int runs = 4;
	std::vector<field_t<2>> snapshots;
	for (int i = 0; i < runs; ++i) {
		snapshots.emplace_back(extent);
	}
	field_t<2> field(extent);
	iane::run_on(iane::run_options{.backend = aBackend}, std::tuple{target.const_view(), source.const_view()},
		field.view(), [&](auto aTargetView, auto aSourceView, auto aField, auto aExecution) {
			const auto policy = policy_of(aField, aExecution);
			const auto space = make_space(aSourceView, 2);
			const auto cost = make_cost(aTargetView, aSourceView, 2);
			const iane::patch::all_queries queries{extent};
			iane::patch::initialize(space, cost, queries, aField, 3, policy);
			auto context = iane::make_execution_context(policy);
			auto operation = context.prepare(iane::patch::patch_match(space, cost,
				iane::patch::search_options{.schedule = aSchedule, .seed = 4}), queries, aField);
			for (int i = 0; i + 1 < runs; ++i) {
				context.run(operation, queries, aField);
				iane::copy(aField, snapshots[i].view(), aExecution).wait();
			}
			context.run(operation, queries, aField);
			return iane::copy(aField, snapshots[runs - 1].view(), aExecution);
		});
	int increased = 0;
	for (int i = 1; i < runs; ++i) {
		for (int y = 0; y < extent[1]; ++y) {
			for (int x = 0; x < extent[0]; ++x) {
				const coord_t query{x, y};
				for (int k = 0; k < 2; ++k) {
					increased += snapshots[i].const_view()[query].cost[k] > snapshots[i - 1].const_view()[query].cost[k];
				}
			}
		}
	}
	BOOST_TEST(increased == 0);
}

// Search the image against itself, excluding the identity, and verify the stored lists.
inline void check_nearest_neighbors(iane::backend aBackend)
{
	constexpr int k = 4;
	constexpr int radius = 1;
	const coord_t extent{40, 32};
	auto image = noise_image(extent, 9);
	field_t<k> field(extent);
	iane::run_on(iane::run_options{.backend = aBackend}, std::tuple{image.const_view()}, field.view(),
		[&](auto aImage, auto aField, auto aExecution) {
			const auto policy = policy_of(aField, aExecution);
			auto space = make_space(aImage, radius);
			space.exclude_radius = 0;
			const auto cost = make_cost(aImage, aImage, radius);
			const iane::patch::all_queries queries{extent};
			iane::patch::initialize(space, cost, queries, aField, 1, policy);
			auto context = iane::make_execution_context(policy);
			auto operation = context.prepare(iane::patch::patch_match(space, cost,
				iane::patch::search_options{.iterations = 3, .seed = 2}), queries, aField);
			return context.run(operation, queries, aField);
		});
	const auto space = make_space(image.const_view(), radius);
	const auto cost = make_cost(image.const_view(), image.const_view(), radius);
	int errors = 0;
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const coord_t query{x, y};
			const auto& entry = field.const_view()[query];
			for (int i = 0; i < k; ++i) {
				const auto& match = entry.candidate[i];
				errors += !(entry.cost[i] < iane::patch::empty_cost);
				errors += !space.contains(query, match) || match.position == query;
				errors += std::abs(cost(query, match, iane::patch::empty_cost) - entry.cost[i]) > 1e-5f;
				for (int j = 0; j < i; ++j) {
					errors += entry.cost[j] > entry.cost[i] || entry.candidate[j] == match;
				}
			}
		}
	}
	BOOST_TEST(errors == 0);
}

// Reject source centers in the left half of the image.
struct right_half {
	int first_column;

	IANE_DECL_HYBRID bool operator()(const match_t& aMatch) const { return aMatch.position[0] >= first_column; }
};

// Select queries on a diagonal pattern.
struct diagonal_queries {
	using value_type = bool;
	coord_t extent;

	coord_t dimensions() const { return extent; }
	IANE_DECL_HYBRID bool operator[](const coord_t& aQuery) const { return (aQuery[0] + aQuery[1]) % 3 == 0; }
};

// A selection view with the backend tag of the views under test.
template<class TView>
struct tagged_queries : diagonal_queries {};

template<class TView>
requires iane::concepts::HostView<TView>
struct tagged_queries<TView> : diagonal_queries {
	using is_host_view_tag = void;
	using coord_t = patch_tests::coord_t;
	using extents_t = patch_tests::coord_t;
	static constexpr int dimension = 2;
};

#if defined(__CUDACC__)
template<class TView>
requires iane::concepts::DeviceView<TView>
struct tagged_queries<TView> : diagonal_queries {
	using is_device_view_tag = void;
	using coord_t = patch_tests::coord_t;
	using extents_t = patch_tests::coord_t;
	static constexpr int dimension = 2;
};
#endif

inline void check_masks(iane::backend aBackend, iane::patch::schedule aSchedule)
{
	constexpr int radius = 2;
	const coord_t extent{48, 40};
	const auto source = noise_image(extent, 12);
	const auto target = noise_image(extent, 13);
	entry_t<1> sentinel;
	sentinel.candidate[0] = match_t{coord_t{-7, -7}, 0};
	sentinel.cost[0] = -1.0f;
	field_t<1> field(extent);
	iane::run_on(iane::run_options{.backend = aBackend}, std::tuple{target.const_view(), source.const_view()},
		field.view(), [&](auto aTargetView, auto aSourceView, auto aField, auto aExecution) {
			const auto policy = policy_of(aField, aExecution);
			const iane::patch::translation_space<right_half> space{extent, 1, radius, right_half{extent[0] / 2}};
			const auto cost = make_cost(aTargetView, aSourceView, radius);
			const tagged_queries<decltype(aField)> queries{{extent}};
			iane::fill(aField, sentinel, policy);
			iane::patch::initialize(space, cost, queries, aField, 5, policy);
			auto context = iane::make_execution_context(policy);
			auto operation = context.prepare(iane::patch::patch_match(space, cost,
				iane::patch::search_options{.schedule = aSchedule, .iterations = 3, .seed = 8}), queries, aField);
			return context.run(operation, queries, aField);
		});
	int errors = 0;
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const coord_t query{x, y};
			const auto& entry = field.const_view()[query];
			if ((x + y) % 3 != 0) {
				errors += entry.cost[0] != -1.0f || !(entry.candidate[0].position == coord_t{-7, -7});
			} else {
				errors += !(entry.cost[0] >= 0.0f && entry.cost[0] < iane::patch::empty_cost);
				errors += entry.candidate[0].position[0] < extent[0] / 2;
			}
		}
	}
	BOOST_TEST(errors == 0);
}

// Vote with a field holding a constant offset into the source.
template<class TPixel>
iane::host_image<TPixel, 2> vote_constant_offset(iane::backend aBackend, const iane::host_image<TPixel, 2>& aSource,
	coord_t aOffset, bool aScatter)
{
	const auto extent = aSource.dimensions();
	field_t<1> field(extent);
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			auto& entry = field.view()[coord_t{x, y}];
			entry.candidate[0] = match_t{coord_t{x + aOffset[0], y + aOffset[1]}, 0};
			entry.cost[0] = 0.0f;
		}
	}
	iane::host_image<TPixel, 2> output(extent);
	iane::run_on(iane::run_options{.backend = aBackend},
		std::tuple{aSource.const_view(), field.const_view()}, output.view(),
		[&](auto aSourceView, auto aFieldView, auto aOutput, auto aExecution) {
			const auto policy = policy_of(aOutput, aExecution);
			auto sums = backend_image<iane::patch::vote_sum<TPixel>, decltype(aOutput)>(extent);
			const auto accumulator = sums.view();
			iane::fill(aOutput, TPixel{}, policy);
			iane::patch::clear_votes(accumulator, policy);
			const iane::patch::vote_options options{.radius = 2};
			if (aScatter) {
				iane::patch::scatter_votes(aFieldView, aSourceView, accumulator, options, policy);
			} else {
				iane::patch::gather_votes(aFieldView, iane::patch::view_set<decltype(aSourceView)>(aSourceView),
					accumulator, options, policy);
			}
			const auto result = iane::patch::resolve_votes(accumulator, aOutput, policy);
			result.wait();
			return result;
		});
	return output;
}

inline void check_gather_votes(iane::backend aBackend)
{
	const coord_t extent{20, 16};
	const auto source = noise_image(extent, 21);
	const auto identity = vote_constant_offset(aBackend, source, coord_t{0, 0}, false);
	const auto moved = vote_constant_offset(aBackend, source, coord_t{3, -2}, false);
	int errors = 0;
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const coord_t pixel{x, y};
			errors += std::abs(identity.const_view()[pixel] - source.const_view()[pixel]) > 1e-6f;
			if (x + 3 < extent[0] && y - 2 >= 0) {
				errors += std::abs(moved.const_view()[pixel] - source.const_view()[coord_t{x + 3, y - 2}]) > 1e-6f;
			}
		}
	}
	BOOST_TEST(errors == 0);
}

inline void check_scatter_votes(iane::backend aBackend)
{
	using pixel_t = iane::math::vec3f;
	const coord_t extent{20, 16};
	iane::host_image<pixel_t, 2> source(extent);
	const auto noise = noise_image(extent, 22);
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const float value = noise.const_view()[coord_t{x, y}];
			source.view()[coord_t{x, y}] = pixel_t{value, 2.0f * value, -value};
		}
	}
	const auto result = vote_constant_offset(aBackend, source, coord_t{0, 0}, true);
	int errors = 0;
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const coord_t pixel{x, y};
			for (int c = 0; c < 3; ++c) {
				errors += std::abs(result.const_view()[pixel][c] - source.const_view()[pixel][c]) > 1e-5f;
			}
		}
	}
	BOOST_TEST(errors == 0);
}

inline void check_resample_field(iane::backend aBackend)
{
	constexpr int radius = 2;
	const coord_t coarse_extent{16, 12};
	const coord_t fine_extent{32, 24};
	const coord_t offset{2, 1};
	field_t<1> coarse(coarse_extent);
	for (int y = 0; y < coarse_extent[1]; ++y) {
		for (int x = 0; x < coarse_extent[0]; ++x) {
			auto& entry = coarse.view()[coord_t{x, y}];
			entry.candidate[0] = match_t{coord_t{x + offset[0], y + offset[1]}, 0};
			entry.cost[0] = 1.0f;
		}
	}
	field_t<1> fine(fine_extent);
	iane::run_on(iane::run_options{.backend = aBackend}, std::tuple{coarse.const_view()}, fine.view(),
		[&](auto aCoarse, auto aFine, auto aExecution) {
			const iane::patch::translation_space<> space{fine_extent, 1, radius};
			return iane::patch::resample_field(space, aCoarse, aFine, policy_of(aFine, aExecution));
		});
	int errors = 0;
	for (int y = 0; y < fine_extent[1]; ++y) {
		for (int x = 0; x < fine_extent[0]; ++x) {
			const coord_t expected{x + 2 * offset[0], y + 2 * offset[1]};
			const bool valid = expected[0] >= radius && expected[1] >= radius &&
				expected[0] < fine_extent[0] - radius && expected[1] < fine_extent[1] - radius;
			const auto& entry = fine.const_view()[coord_t{x, y}];
			if (valid) {
				errors += !(entry.candidate[0].position == expected) || entry.cost[0] != 1.0f;
			} else {
				errors += entry.cost[0] != iane::patch::empty_cost;
			}
		}
	}
	BOOST_TEST(errors == 0);
}

inline void check_invalid_options(iane::backend aBackend)
{
	const coord_t extent{8, 8};
	const auto image = noise_image(extent, 1);
	field_t<1> field(extent);
	iane::run_on(iane::run_options{.backend = aBackend}, std::tuple{image.const_view()}, field.view(),
		[&](auto aImage, auto aField, auto aExecution) {
			const auto policy = policy_of(aField, aExecution);
			const auto space = make_space(aImage, 1);
			const auto cost = make_cost(aImage, aImage, 1);
			auto context = iane::make_execution_context(policy);
			const iane::patch::all_queries queries{extent};
			const iane::patch::all_queries wrong{coord_t{8, 7}};
			BOOST_CHECK_THROW(context.prepare(iane::patch::patch_match(space, cost,
				iane::patch::search_options{.alpha = 1.0f}), queries, aField), std::invalid_argument);
			BOOST_CHECK_THROW(context.prepare(iane::patch::patch_match(space, cost,
				iane::patch::search_options{.iterations = -1}), queries, aField), std::invalid_argument);
			BOOST_CHECK_THROW(context.prepare(iane::patch::patch_match(space, cost), wrong, aField),
				std::invalid_argument);
			if (aBackend == iane::backend::cuda) {
				BOOST_CHECK_THROW(context.prepare(iane::patch::patch_match(space, cost,
					iane::patch::search_options{.schedule = iane::patch::schedule::scanline}), queries, aField),
					std::invalid_argument);
			}
			return iane::patch::initialize(space, cost, queries, aField, 1, policy);
		});
}

} // namespace patch_tests
