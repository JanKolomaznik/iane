#pragma once

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API
#include <boost/test/included/unit_test.hpp>

#include <iane/algorithms/fill.hpp>
#include <iane/algorithms/for_each.hpp>
#include <iane/image/image.hpp>
#include <iane/math/linear_index.hpp>
#include <iane/resource/host/resource_host.hpp>
#include <iane/vulkan.hpp>
#include <iane/view/procedural.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>

// Shared Vulkan device, volume helpers and entry point for the Vulkan unit tests.
namespace {

using iane::math::size3_t;
using iane::math::vec3i;
using rgba = iane::math::vector<float, 4>;

// Own a Vulkan instance and a logical device with one transfer-capable queue for the tests.
class test_device {
public:
	static std::unique_ptr<test_device> create()
	{
		auto device = std::unique_ptr<test_device>(new test_device);
		return device->initialize() ? std::move(device) : nullptr;
	}

	~test_device()
	{
		if (mDevice) vkDestroyDevice(mDevice, nullptr);
		if (mInstance) vkDestroyInstance(mInstance, nullptr);
	}

	const iane::vulkan_context& context() const { return mContext; }
	const std::vector<uint32_t>& families() const { return mFamilies; }

	// Record commands into a fresh command buffer, submit them and wait.
	template<class TRecord>
	void run(TRecord aRecord) const
	{
		iane::detail::submit_vulkan(mContext, aRecord);
	}

private:
	test_device() = default;

	bool initialize()
	{
		VkApplicationInfo application{};
		application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
		application.apiVersion = VK_API_VERSION_1_1;
		VkInstanceCreateInfo instance{};
		instance.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
		instance.pApplicationInfo = &application;
		if (vkCreateInstance(&instance, nullptr, &mInstance) != VK_SUCCESS) return false;

		uint32_t count = 0;
		vkEnumeratePhysicalDevices(mInstance, &count, nullptr);
		std::vector<VkPhysicalDevice> devices(count);
		vkEnumeratePhysicalDevices(mInstance, &count, devices.data());
		for (const auto physical : devices) {
			if (open(physical)) return true;
		}
		return false;
	}

	bool open(VkPhysicalDevice aPhysical)
	{
		uint32_t count = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(aPhysical, &count, nullptr);
		std::vector<VkQueueFamilyProperties> properties(count);
		vkGetPhysicalDeviceQueueFamilyProperties(aPhysical, &count, properties.data());
		std::optional<uint32_t> family;
		for (uint32_t i = 0; i < count; ++i) {
			if (properties[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
				mFamilies.push_back(i);
				if (!family) family = i;
			}
		}
		if (!family) return false;

		const float priority = 1.0f;
		VkDeviceQueueCreateInfo queue{};
		queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
		queue.queueFamilyIndex = *family;
		queue.queueCount = 1;
		queue.pQueuePriorities = &priority;
		VkDeviceCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
		info.queueCreateInfoCount = 1;
		info.pQueueCreateInfos = &queue;
		if (vkCreateDevice(aPhysical, &info, nullptr, &mDevice) != VK_SUCCESS) return false;
		VkQueue handle;
		vkGetDeviceQueue(mDevice, *family, 0, &handle);
		mContext = {aPhysical, mDevice, handle, *family};
		return true;
	}

	VkInstance mInstance = VK_NULL_HANDLE;
	VkDevice mDevice = VK_NULL_HANDLE;
	iane::vulkan_context mContext{};
	std::vector<uint32_t> mFamilies;
};

inline std::unique_ptr<test_device> gDevice;

const iane::vulkan_context& context()
{
	return gDevice->context();
}

// Fill a volume with distinct values derived from the linear index.
iane::host_image<float, 3> numbered_volume(size3_t aSize, float aBase)
{
	iane::host_image<float, 3> volume(aSize);
	iane::for_each_position(volume.view(), [&](float& aValue, const vec3i& aPosition) {
		aValue = aBase + float(iane::math::linear_index(aPosition, aSize));
	}).wait();
	return volume;
}

template<class TImage>
iane::host_image<float, 3> download(const TImage& aImage)
{
	iane::host_image<float, 3> result(aImage.dimensions());
	iane::copy(aImage.const_view(), result.view()).wait();
	return result;
}

bool inside(const vec3i& aPosition, const vec3i& aCorner, const size3_t& aSize)
{
	for (int i = 0; i < 3; ++i) {
		if (aPosition[i] < aCorner[i] || aPosition[i] >= aCorner[i] + aSize[i]) return false;
	}
	return true;
}

} // namespace

// Let CTest skip the suite on hosts without a usable Vulkan device.
int main(int aArgc, char** aArgv)
{
	gDevice = test_device::create();
	if (!gDevice) {
		std::cout << "No usable Vulkan device\n";
		return 77;
	}
	const auto result = boost::unit_test::unit_test_main(&init_unit_test, aArgc, aArgv);
	gDevice.reset();
	return result;
}
