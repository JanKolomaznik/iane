#define BOOST_TEST_MODULE iane_any_of_cuda
#include "cuda_test_main.hpp"
#include "any_of_cases.hpp"

BOOST_AUTO_TEST_CASE(expressions_and_subviews) { meta_tests::check_any_of(iane::backend::cuda); }
