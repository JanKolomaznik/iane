# ------------------------------------------------------------
# Vulkan backend unit tests
# ------------------------------------------------------------

foreach(suite IN ITEMS image copy upload_batch)
	add_executable(test_vulkan_${suite} test_${suite}.cpp)
	target_link_libraries(test_vulkan_${suite} PRIVATE iane_vulkan Boost::unit_test_framework)
	add_test(NAME vulkan_${suite} COMMAND test_vulkan_${suite})
	set_tests_properties(vulkan_${suite} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
