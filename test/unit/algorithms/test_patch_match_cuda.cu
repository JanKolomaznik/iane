#define BOOST_TEST_MODULE iane_patch_match_cuda
#include "cuda_test_main.hpp"
#include "patch_match_cases.hpp"

using iane::patch::schedule;

// Checkerboard moves candidates one pixel per pass, so it needs a good initialization.
BOOST_AUTO_TEST_CASE(recovers_a_known_shift_from_random_initialization)
{
	for (const auto order : {schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_shift_recovery(iane::backend::cuda, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(refines_a_disturbed_shift_with_every_schedule)
{
	for (const auto order : {schedule::checkerboard, schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_refinement(iane::backend::cuda, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(stored_costs_never_increase)
{
	for (const auto order : {schedule::checkerboard, schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_costs_never_increase(iane::backend::cuda, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(nearest_neighbor_lists_are_sorted_distinct_and_valid)
{
	patch_tests::check_nearest_neighbors(iane::backend::cuda);
}

BOOST_AUTO_TEST_CASE(query_and_source_masks_are_respected)
{
	for (const auto order : {schedule::checkerboard, schedule::jump_flood}) {
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			patch_tests::check_masks(iane::backend::cuda, order);
		}
	}
}

BOOST_AUTO_TEST_CASE(gather_votes_reproduce_matched_pixels) { patch_tests::check_gather_votes(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(scatter_votes_reproduce_matched_pixels) { patch_tests::check_scatter_votes(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(fields_move_to_a_finer_level) { patch_tests::check_resample_field(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(invalid_options_are_rejected) { patch_tests::check_invalid_options(iane::backend::cuda); }

// The same search must agree between backends up to floating-point evaluation of the cost.
BOOST_AUTO_TEST_CASE(searches_agree_with_cpu)
{
	using namespace patch_tests;
	const coord_t extent{80, 64};
	const auto source = noise_image(extent, 40);
	const auto target = noise_image(extent, 41);
	for (const auto order : {schedule::checkerboard, schedule::jump_flood}) {
		const iane::patch::search_options options{.schedule = order, .iterations = 3, .seed = 6};
		const auto cpu = search<2>(iane::backend::cpu, target, source, options, 1);
		const auto cuda = search<2>(iane::backend::cuda, target, source, options, 1);
		int different_matches = 0;
		float largest_cost_difference = 0.0f;
		for (int y = 0; y < extent[1]; ++y) {
			for (int x = 0; x < extent[0]; ++x) {
				const auto& first = cpu.const_view()[coord_t{x, y}];
				const auto& second = cuda.const_view()[coord_t{x, y}];
				for (int k = 0; k < 2; ++k) {
					different_matches += !(first.candidate[k] == second.candidate[k]);
					largest_cost_difference = std::max(largest_cost_difference,
						std::abs(first.cost[k] - second.cost[k]));
				}
			}
		}
		BOOST_TEST_CONTEXT("schedule " << static_cast<int>(order)) {
			BOOST_TEST_MESSAGE("different matches " << different_matches << ", cost difference "
				<< largest_cost_difference);
			BOOST_TEST(different_matches <= extent[0] * extent[1] * 2 / 100);
			BOOST_TEST(largest_cost_difference < 1e-4f);
		}
	}
}
