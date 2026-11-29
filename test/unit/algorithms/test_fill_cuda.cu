#define BOOST_TEST_MODULE iane_fill_cuda
#include "cuda_test_main.hpp"
#include "fill_cases.hpp"

BOOST_AUTO_TEST_CASE(images_2d) { meta_tests::check_fill<2>(iane::backend::cuda); }
BOOST_AUTO_TEST_CASE(images_3d) { meta_tests::check_fill<3>(iane::backend::cuda); }
BOOST_AUTO_TEST_CASE(images_4d) { meta_tests::check_fill<4>(iane::backend::cuda); }
BOOST_AUTO_TEST_CASE(subview) { meta_tests::check_fill_subview(iane::backend::cuda); }

BOOST_AUTO_TEST_CASE(caller_stream_and_empty_view)
{
	iane::host_image<int, 1> output(17);
	iane::run_on(iane::run_options{.backend = iane::backend::cuda}, output.view(),
		[](auto aDestination, auto aExecution) {
			const auto result = iane::fill(aDestination, 42, aExecution);
			if constexpr (iane::concepts::DeviceView<decltype(aDestination)>) {
				BOOST_CHECK(result.stream == aExecution.stream);
				iane::fill(aDestination.subview(0, 0), 7, aExecution);
			}
			return result;
		});
	for (int i = 0; i < 17; ++i) {
		BOOST_TEST(output.pointer()[i] == 42);
	}
}
