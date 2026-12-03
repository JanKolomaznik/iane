# Add subdirectories for each module's tests
add_subdirectory(math)
add_subdirectory(image)
add_subdirectory(view)
if(IANE_ENABLE_VULKAN)
	add_subdirectory(vulkan)
endif()

add_subdirectory(algorithms)

add_subdirectory(prepared)
