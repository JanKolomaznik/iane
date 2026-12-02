#define BOOST_TEST_MODULE iane_resize_cuda
#include "cuda_test_main.hpp"

#include "resize_cases.hpp"

BOOST_AUTO_TEST_CASE(every_kernel_keeps_constants) { resize_tests::check_constants(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(interpolating_kernels_reproduce_equal_extents) { resize_tests::check_identity(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(downscaled_ramp_stays_linear) { resize_tests::check_ramp(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(shrinking_suppresses_aliasing) { resize_tests::check_antialiasing(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(optional_clamp_removes_overshoot) { resize_tests::check_clamp(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(lines_and_volumes_are_resized) { resize_tests::check_other_ranks(iane::backend::cuda); }
