#pragma once
/**
 * @file backend.hpp
 * @brief Execution backends and the policy and completion types they use.
 *
 * Algorithms deduce the backend from the tags of their views and take the
 * policy and completion types from `backend_traits`. A new backend adds a tag,
 * a view concept and a `backend_traits` specialization in its own headers
 * instead of changing every algorithm.
 */

#include <iane/concepts/view.hpp>
#include <iane/execution/context.hpp>

#include <type_traits>

namespace iane {

/// Backend tag for synchronous host execution, selected by concepts::HostView.
struct cpu_backend {};

/// Backend tag for CUDA execution, selected by concepts::DeviceView.
struct cuda_backend {};

/// Backend tag for Vulkan views, selected by concepts::VulkanView.
struct vulkan_backend {};

/**
 * @brief Policy and completion types of an execution backend.
 * @tparam TBackend Backend tag.
 *
 * Each specialization provides `policy_type`, the options an algorithm accepts,
 * and `execution_type`, the handle it returns for waiting on completion.
 * `vulkan_backend` has no specialization until Vulkan algorithms exist.
 */
template<class TBackend>
struct backend_traits;

/// Host algorithms run synchronously on the calling thread and optional workers.
template<>
struct backend_traits<cpu_backend> {
	using policy_type = cpu_policy; ///< Thread count, grain size and executor.
	using execution_type = cpu_execution; ///< Already-completed result.
};

/// CUDA algorithms queue work on a stream.
template<>
struct backend_traits<cuda_backend> {
#if defined(__CUDACC__)
	using policy_type = cuda_policy; ///< Borrowed CUDA stream.
	using execution_type = cuda_execution; ///< Stream to wait on.
#else
	// Host compilers cannot run CUDA work. Device-tagged views keep the host
	// types so declarations stay valid outside CUDA translation units.
	using policy_type = cpu_policy; ///< Host stand-in outside CUDA compilation.
	using execution_type = cpu_execution; ///< Host stand-in outside CUDA compilation.
#endif
};

namespace detail {

// Select the backend tag from the view's execution tag.
template<class TView>
auto backend_of()
{
	if constexpr (concepts::VulkanView<TView>) {
		return vulkan_backend{};
	} else if constexpr (concepts::DeviceView<TView>) {
		return cuda_backend{};
	} else {
		return cpu_backend{};
	}
}

} // namespace detail

/**
 * @brief Backend tag of a view.
 * @tparam TView View type with a host, CUDA or Vulkan tag.
 */
template<class TView>
using view_backend = decltype(detail::backend_of<std::remove_cvref_t<TView>>());

/// Execution policy deduced from a view's backend tag.
template<concepts::AnyView TView>
using view_policy = typename backend_traits<view_backend<TView>>::policy_type;

/// Completion handle associated with a view's backend.
template<concepts::AnyView TView>
using view_execution = typename backend_traits<view_backend<TView>>::execution_type;

} // namespace iane
