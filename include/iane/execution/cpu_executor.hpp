#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace iane {

class cpu_executor;

namespace detail {

// Record executors on the current call stack, including calling-thread work.
class cpu_executor_scope {
public:
	explicit cpu_executor_scope(const cpu_executor* aExecutor, const cpu_executor_scope* aParent = mCurrent)
		: mExecutor(aExecutor), mParent(aParent), mPrevious(mCurrent)
	{
		mCurrent = this;
	}

	~cpu_executor_scope() { mCurrent = mPrevious; }

	static const cpu_executor_scope* current() noexcept { return mCurrent; }

	static bool active(const cpu_executor* aExecutor)
	{
		for (const auto* scope = mCurrent; scope; scope = scope->mParent) {
			if (scope->mExecutor == aExecutor) {
				return true;
			}
		}
		return false;
	}

private:
	inline static thread_local cpu_executor_scope* mCurrent = nullptr;
	const cpu_executor* mExecutor;
	const cpu_executor_scope* mParent;
	cpu_executor_scope* mPrevious;
};

struct cpu_executor_access;

} // namespace detail

/// Own persistent background threads for synchronous CPU traversals.
/// Borrow through cpu_policy. Destroy only after all calls using it complete.
class cpu_executor {
public:
	/**
	 * @param aThreads Capacity for one traversal, including its calling thread.
	 * @throws std::invalid_argument If capacity is zero.
	 */
	explicit cpu_executor(std::size_t aThreads) : mCapacity(aThreads)
	{
		if (aThreads == 0) {
			throw std::invalid_argument("CPU executor requires positive capacity");
		}
		mThreads.reserve(aThreads - 1);
		for (std::size_t i = 1; i < aThreads; ++i) {
			mThreads.emplace_back([this](std::stop_token aStop) { work(aStop); });
		}
	}

	cpu_executor(const cpu_executor&) = delete;
	cpu_executor& operator=(const cpu_executor&) = delete;

	/// Maximum workers available to a single traversal.
	std::size_t capacity() const noexcept { return mCapacity; }

private:
	friend struct detail::cpu_executor_access;

	void work(std::stop_token aStop)
	{
		for (;;) {
			std::function<void()> task;
			{
				std::unique_lock lock(mMutex);
				if (!mReady.wait(lock, aStop, [this] { return !mQueue.empty(); })) {
					return;
				}
				task = std::move(mQueue.front());
				mQueue.pop_front();
			}
			task();
		}
	}

	std::size_t mCapacity;
	std::mutex mMutex;
	std::condition_variable_any mReady;
	std::list<std::function<void()>> mQueue;
	// Joined before the queue and its synchronization state are destroyed.
	std::vector<std::jthread> mThreads;
};

namespace detail {

// Submit a complete batch and keep the caller's task state alive until it finishes.
struct cpu_executor_access {
	template<class TFunction>
	static void run(cpu_executor& aExecutor, std::size_t aWorkers, TFunction& aFunction)
	{
		// A nested batch inherits the ancestors of the submitting callback.
		const auto* parent = cpu_executor_scope::current();
		std::mutex completion_mutex;
		std::condition_variable completed;
		auto remaining = aWorkers - 1;
		std::list<std::function<void()>> tasks;
		for (std::size_t worker = 1; worker < aWorkers; ++worker) {
			tasks.emplace_back([&, worker, parent] {
				{
					cpu_executor_scope scope(&aExecutor, parent);
					aFunction(worker);
				}
				std::lock_guard lock(completion_mutex);
				if (--remaining == 0) {
					completed.notify_one();
				}
			});
		}
		{
			std::lock_guard lock(aExecutor.mMutex);
			aExecutor.mQueue.splice(aExecutor.mQueue.end(), tasks);
		}
		aExecutor.mReady.notify_all();
		cpu_executor_scope scope(&aExecutor);
		aFunction(0);
		std::unique_lock lock(completion_mutex);
		completed.wait(lock, [&] { return remaining == 0; });
	}
};

} // namespace detail
} // namespace iane
