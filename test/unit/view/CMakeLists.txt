# ------------------------------------------------------------
# view module unit tests
# ------------------------------------------------------------

add_executable(test_index_view test_index_view.cpp)
target_link_libraries(test_index_view PRIVATE iane Boost::unit_test_framework)
add_test(NAME index_view_cpu COMMAND test_index_view)

if(IANE_ENABLE_CUDA)
	add_executable(test_index_view_cuda test_index_view_cuda.cu)
	target_link_libraries(test_index_view_cuda PRIVATE iane Boost::unit_test_framework)
	add_test(NAME index_view_cuda COMMAND test_index_view_cuda)
	set_tests_properties(index_view_cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()
