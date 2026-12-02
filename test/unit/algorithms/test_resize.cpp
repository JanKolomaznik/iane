#define BOOST_TEST_MODULE iane_resize_cpu
#include <boost/test/included/unit_test.hpp>

#include "resize_cases.hpp"

BOOST_AUTO_TEST_CASE(every_kernel_keeps_constants) { resize_tests::check_constants(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(interpolating_kernels_reproduce_equal_extents) { resize_tests::check_identity(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(downscaled_ramp_stays_linear) { resize_tests::check_ramp(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(shrinking_suppresses_aliasing) { resize_tests::check_antialiasing(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(optional_clamp_removes_overshoot) { resize_tests::check_clamp(iane::backend::cpu); }

BOOST_AUTO_TEST_CASE(invalid_arguments_are_rejected) { resize_tests::check_invalid_arguments(); }

BOOST_AUTO_TEST_CASE(lines_and_volumes_are_resized) { resize_tests::check_other_ranks(iane::backend::cpu); }
