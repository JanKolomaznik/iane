#define BOOST_TEST_MODULE iane_scan_cuda
#include "cuda_test_main.hpp"
#include "scan_cases.hpp"

BOOST_AUTO_TEST_CASE(shapes_and_modes)
{
	using coord_t = iane::math::vec2i;
	meta_tests::check_scan_shapes(iane::backend::cuda);
	// Cover both sides of the switch between chunks and whole lines, and more than 4096 full chunks.
	meta_tests::check_scan_modes<0, 2>(iane::backend::cuda, coord_t{300, 2048});
	meta_tests::check_scan_modes<0, 2>(iane::backend::cuda, coord_t{300, 2049});
	meta_tests::check_scan_modes<1, 2>(iane::backend::cuda, coord_t{2049, 300});
	meta_tests::check_scan_modes<-1, 1>(iane::backend::cuda, 600011);
}

BOOST_AUTO_TEST_CASE(subview_expression) { meta_tests::check_scan_subview_expression(iane::backend::cuda); }
BOOST_AUTO_TEST_CASE(large_reductions) { meta_tests::check_large_reductions(iane::backend::cuda); }
