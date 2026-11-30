#define BOOST_TEST_MODULE iane_integral_image_cuda
#include "cuda_test_main.hpp"
#include "integral_image_cases.hpp"

BOOST_AUTO_TEST_CASE(tables_and_box_sums_in_one_to_three_dimensions)
{
	meta_tests::check_integral_images(iane::backend::cuda);
}

BOOST_AUTO_TEST_CASE(box_sum_in_a_transform) { meta_tests::check_box_filter(iane::backend::cuda); }
