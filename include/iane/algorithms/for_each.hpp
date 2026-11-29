#pragma once

#include <iane/concepts/view.hpp>
#include <iane/execution/context.hpp>
#include <iane/locator/image_locator.hpp>
#include <iane/math/index.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace iane {
namespace detail {

#if defined(__CUDACC__)
template<class TView, class TFunction>
IANE_CUDA_GLOBAL void visit_positions(TFunction aFunction, std::size_t aCount,
	typename TView::extents_t aSize)
{
	const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (index < aCount) {
		aFunction(math::detail::coordinate_at<TView::dimension, typename TView::coord_t>(index, aSize));
	}
}
#endif

// Adapt coordinate traversal to callbacks that take a pixel and its position.
template<class TView, class TFunction>
struct pixel_visitor {
	TView view;
	TFunction function;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(const typename TView::coord_t& aPosition)
	{
		function(view[aPosition], aPosition);
	}
};

// Adapt a pixel-and-position callback to an operation that only needs the pixel.
template<class TFunction>
struct value_visitor {
	TFunction function;

	IANE_CUDA_HD_WARNING_DISABLE
	template<class TValue, class TPosition>
	IANE_DECL_HYBRID void operator()(TValue&& aValue, const TPosition&)
	{
		function(static_cast<TValue&&>(aValue));
	}
};

// Build a neighborhood locator at each coordinate for the callback.
template<class TView, class TFunction, class TBorder>
struct locator_visitor {
	TView source;
	TFunction function;
	[[no_unique_address]] TBorder border;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(const typename TView::coord_t& aPosition)
	{
		function(image_locator<TView, TBorder>{source, aPosition, border});
	}
};

inline std::size_t cpu_worker_count(std::size_t aCount, cpu_policy aPolicy)
{
	if (aPolicy.threads == 0 || aPolicy.grain_size == 0) {
		throw std::invalid_argument("CPU policy requires positive threads and grain size");
	}
	if (aCount == 0) {
		return 0;
	}
	const auto tasks = 1 + (aCount - 1) / aPolicy.grain_size;
	if (!aPolicy.executor) {
		return std::min(tasks, aPolicy.threads);
	}
	if (cpu_executor_scope::active(aPolicy.executor)) {
		return 1;
	}
	return std::min({tasks, aPolicy.threads, aPolicy.executor->capacity()});
}

template<class TFunction>
void run_cpu_workers(std::size_t aWorkers, cpu_policy aPolicy, TFunction aFunction)
{
	std::vector<std::exception_ptr> errors(aWorkers);
	auto run_worker = [&](std::size_t aWorker) noexcept {
		try {
			aFunction(aWorker);
		} catch (...) {
			errors[aWorker] = std::current_exception();
		}
	};
	if (aPolicy.executor) {
		cpu_executor_access::run(*aPolicy.executor, aWorkers, run_worker);
	} else {
		std::vector<std::jthread> threads;
		threads.reserve(aWorkers - 1);
		for (std::size_t worker = 1; worker < aWorkers; ++worker) {
			threads.emplace_back(run_worker, worker);
		}
		run_worker(0);
	}
	for (const auto& error : errors) {
		if (error) {
			std::rethrow_exception(error);
		}
	}
}

template<class TView, bool tIndexed = false, class TFunction>
void visit_cpu_coordinates(const typename TView::extents_t& aSize, std::size_t aCount,
	std::size_t aWorkers, cpu_policy aPolicy, TFunction& aFunction)
{
	if (aWorkers == 0) {
		return;
	}
	const auto invoke = [](TFunction& aCallback, typename TView::coord_t& aPosition, std::size_t aWorker) {
		if constexpr (tIndexed) {
			aCallback(aPosition, aWorker);
		} else {
			aCallback(aPosition);
		}
	};
	if (aWorkers == 1) {
		cpu_executor_scope scope(aPolicy.executor);
		typename TView::coord_t position{};
		do {
			invoke(aFunction, position, 0);
		} while (math::detail::advance<TView::dimension>(position, aSize));
		return;
	}

	// Copy callbacks before starting work so a failed copy cannot leave a batch in flight.
	std::vector<TFunction> callbacks(aWorkers - 1, aFunction);
	const auto tasks = 1 + (aCount - 1) / aPolicy.grain_size;
	run_cpu_workers(aWorkers, aPolicy, [&](std::size_t aWorker) {
		auto& callback = aWorker == 0 ? aFunction : callbacks[aWorker - 1];
		const auto base = tasks / aWorkers;
		const auto extra = tasks % aWorkers;
		const auto first = aWorker * base + std::min(aWorker, extra);
		const auto last = first + base + (aWorker < extra);
		for (auto task = first; task < last; ++task) {
			const auto begin = task * aPolicy.grain_size;
			const auto length = std::min(aPolicy.grain_size, aCount - begin);
			auto position = math::detail::coordinate_at<TView::dimension,
				typename TView::coord_t>(begin, aSize);
			for (std::size_t i = 0; i < length; ++i) {
				invoke(callback, position, aWorker);
				math::detail::advance<TView::dimension>(position, aSize);
			}
		}
	});
}

/// Visit each host coordinate and return an already-completed handle.
template<concepts::HostView TView, class TFunction>
requires concepts::ViewDomain<TView>
cpu_execution visit_coordinates(TView aView, TFunction aFunction, cpu_policy aPolicy = {})
{
	const auto size = aView.dimensions();
	const auto count = math::detail::element_count<TView::dimension>(size);
	const auto workers = cpu_worker_count(count, aPolicy);
	visit_cpu_coordinates<TView>(size, count, workers, aPolicy, aFunction);
	return {};
}

#if defined(__CUDACC__)
/**
 * @brief Enqueue a visit to each CUDA coordinate.
 * @return The execution handle for waiting on the submitted work.
 * @pre The callable must support device execution and storage must outlive
 * the operation. Invocations may run concurrently in any order.
 */
template<concepts::DeviceView TView, class TFunction>
requires concepts::ViewDomain<TView>
cuda_execution visit_coordinates(TView aView, TFunction aFunction, cuda_policy aPolicy = {})
{
	const auto size = aView.dimensions();
	const auto count = math::detail::element_count<TView::dimension>(size);
	if (count != 0) {
		constexpr unsigned int threads = 256;
		const auto blocks = 1 + (count - 1) / threads;
		if (blocks > 2147483647u) {
			throw std::invalid_argument("CUDA traversal exceeds grid size limit");
		}
		visit_positions<TView><<<static_cast<unsigned int>(blocks), threads, 0, aPolicy.stream>>>(
			aFunction, count, size);
		detail::check_cuda(cudaGetLastError(), "CUDA traversal launch");
	}
	return {aPolicy.stream};
}
#endif

} // namespace detail

/// Execution policy deduced from a view's backend tag.
template<concepts::AnyView TView>
using view_policy =
#if defined(__CUDACC__)
	std::conditional_t<concepts::DeviceView<TView>, cuda_policy, cpu_policy>;
#else
	cpu_policy;
#endif

/// Completion handle associated with a view's backend.
template<concepts::AnyView TView>
using view_execution =
#if defined(__CUDACC__)
	std::conditional_t<concepts::DeviceView<TView>, cuda_execution, cpu_execution>;
#else
	cpu_execution;
#endif

/**
 * @brief Visit each pixel with its value or reference and coordinate.
 * @param aPolicy Backend-specific scheduling options.
 * @return Execution handle for waiting on completion.
 * @throws std::invalid_argument If the CPU thread count or grain size is zero.
 * @pre For CUDA, the callable must support device execution and storage must
 * outlive the operation. Invocations may run concurrently in any order.
 *
 * CPU callback exceptions propagate after all workers finish. Output may be partial.
 */
template<concepts::ViewDomain TView, class TFunction>
auto for_each_position(TView aView, TFunction aFunction, view_policy<TView> aPolicy = {})
{
	return detail::visit_coordinates(aView, detail::pixel_visitor<TView, TFunction>{aView, aFunction}, aPolicy);
}

/// Visit each pixel with its value or reference.
template<concepts::ViewDomain TView, class TFunction>
auto for_each(TView aView, TFunction aFunction, view_policy<TView> aPolicy = {})
{
	return for_each_position(aView, detail::value_visitor<TFunction>{aFunction}, aPolicy);
}

/**
 * @brief Visit each position with a read-only neighborhood locator.
 * @pre With unchecked, every offset must address the readable region.
 */
template<concepts::ReadableView TView, class TFunction, detail::locator_border TBorder = border_mode>
auto for_each_locator(TView aView, TFunction aFunction, TBorder aBorder = border_mode::clamp,
	view_policy<TView> aPolicy = {})
{
	return detail::visit_coordinates(aView, detail::locator_visitor<TView, TFunction, TBorder>{aView, aFunction, aBorder}, aPolicy);
}

} // namespace iane
