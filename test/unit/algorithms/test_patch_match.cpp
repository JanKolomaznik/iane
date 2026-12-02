#define BOOST_TEST_MODULE iane_patch_match_cpu
#include <boost/test/included/unit_test.hpp>

#include "patch_match_cases.hpp"

#include <iane/execution/cpu_executor.hpp>

using iane::patch::schedule;

BOOST_AUTO_TEST_CASE(random_stream_is_keyed_and_in_range)
{
	iane::math::random_stream first(1, 2, 3, 4);
	iane::math::random_stream same(1, 2, 3, 4);
	iane::math::random_stream other(1, 2, 3, 5);
	int equal_to_other = 0;
	for (int i = 0; i < 1000; ++i) {
		const auto value = first.next();
		BOOST_TEST(value == same.next());
		equal_to_other += value == other.next();
	}
	for (int i = 0; i < 1000; ++i) {
		const float uniform = first.uniform();
		BOOST_TEST((uniform >= 0.0f && uniform < 1.0f));
		const int integer = first.uniform_int(-3, 4);
		BOOST_TEST((integer >= -3 && integer <= 4));
	}
	BOOST_TEST(equal_to_other < 3);
}

// Checkerboard moves candidates one pixel per pass, so it needs a good initialization.
BOOST_AUTO_TEST_CASE(recovers_a_known_shift_from_random_initialization)
{
	for (const auto order : {schedule::scanline, schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_shift_recovery(iane::backend::cpu, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(refines_a_disturbed_shift_with_every_schedule)
{
	for (const auto order : {schedule::checkerboard, schedule::scanline, schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_refinement(iane::backend::cpu, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(stored_costs_never_increase)
{
	for (const auto order : {schedule::checkerboard, schedule::scanline, schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_costs_never_increase(iane::backend::cpu, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(nearest_neighbor_lists_are_sorted_distinct_and_valid)
{
	patch_tests::check_nearest_neighbors(iane::backend::cpu);
}

BOOST_AUTO_TEST_CASE(query_and_source_masks_are_respected)
{
	for (const auto order : {schedule::checkerboard, schedule::scanline, schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_masks(iane::backend::cpu, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(gather_votes_reproduce_matched_pixels) { patch_tests::check_gather_votes(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(scatter_votes_reproduce_matched_pixels) { patch_tests::check_scatter_votes(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(fields_move_to_a_finer_level) { patch_tests::check_resample_field(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(invalid_options_are_rejected) { patch_tests::check_invalid_options(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(results_do_not_depend_on_thread_count)
{
	using namespace patch_tests;
	const coord_t extent{64, 48};
	const auto source = noise_image(extent, 30);
	const auto target = noise_image(extent, 31);
	iane::cpu_executor executor(4);
	for (const auto order : {schedule::checkerboard, schedule::scanline, schedule::jump_flood}) {
		std::vector<field_t<2>> fields;
		for (const auto policy : {iane::cpu_policy{}, iane::cpu_policy{4, 64, &executor}}) {
			fields.emplace_back(extent);
			auto field = fields.back().view();
			const auto space = make_space(source.const_view(), 2);
			const auto cost = make_cost(target.const_view(), source.const_view(), 2);
			const iane::patch::all_queries queries{extent};
			iane::patch::initialize(space, cost, queries, field, 3, policy);
			auto context = iane::make_execution_context(policy);
			auto operation = context.prepare(iane::patch::patch_match(space, cost,
				iane::patch::search_options{.schedule = order, .iterations = 2, .seed = 5, .scanline_rows = 8}),
				queries, field);
			context.run(operation, queries, field);
		}
		int different = 0;
		for (int y = 0; y < extent[1]; ++y) {
			for (int x = 0; x < extent[0]; ++x) {
				const auto& first = fields[0].const_view()[coord_t{x, y}];
				const auto& second = fields[1].const_view()[coord_t{x, y}];
				for (int k = 0; k < 2; ++k) {
					different += !(first.candidate[k] == second.candidate[k]) || first.cost[k] != second.cost[k];
				}
			}
		}
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			BOOST_TEST(different == 0);
		}
	}
}

// Runs of newly prepared states continue one schedule when they pass the iterations already performed.
BOOST_AUTO_TEST_CASE(first_iteration_continues_a_schedule_across_prepared_states)
{
	using namespace patch_tests;
	const coord_t extent{48, 40};
	const auto source = noise_image(extent, 40);
	const auto target = noise_image(extent, 41);
	const auto space = make_space(source.const_view(), 2);
	const auto cost = make_cost(target.const_view(), source.const_view(), 2);
	const iane::patch::all_queries queries{extent};
	for (const auto order : {schedule::scanline, schedule::checkerboard, schedule::jump_flood}) {
		const iane::patch::search_options options{.schedule = order, .seed = 9, .rescore = false, .scanline_rows = 8};
		field_t<1> once(extent), split(extent);
		iane::patch::initialize(space, cost, queries, once.view(), 3, {});
		iane::patch::initialize(space, cost, queries, split.view(), 3, {});
		auto context = iane::make_execution_context();
		auto whole = options;
		whole.iterations = 3;
		auto operation = context.prepare(iane::patch::patch_match(space, cost, whole), queries, once.view());
		context.run(operation, queries, once.view());
		for (std::uint32_t iteration = 0; iteration < 3; ++iteration) {
			auto step = options;
			step.first_iteration = iteration;
			auto prepared = context.prepare(iane::patch::patch_match(space, cost, step), queries, split.view());
			context.run(prepared, queries, split.view());
		}
		int different = 0;
		for (int y = 0; y < extent[1]; ++y) {
			for (int x = 0; x < extent[0]; ++x) {
				const auto& first = once.const_view()[coord_t{x, y}];
				const auto& second = split.const_view()[coord_t{x, y}];
				different += !(first.candidate[0] == second.candidate[0]) || first.cost[0] != second.cost[0];
			}
		}
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			BOOST_TEST(different == 0);
		}
	}
}
