#pragma once

#include <iane/config.hpp>

#include <atomic>

namespace iane::detail {

/// Store an integer that other traversal workers may store concurrently.
IANE_CUDA_HD_WARNING_DISABLE
IANE_DECL_HYBRID inline void atomic_store(int& aTarget, int aValue)
{
#if defined(__CUDA_ARCH__)
	atomicExch(&aTarget, aValue);
#else
	std::atomic_ref<int>(aTarget).store(aValue, std::memory_order_relaxed);
#endif
}

} // namespace iane::detail
