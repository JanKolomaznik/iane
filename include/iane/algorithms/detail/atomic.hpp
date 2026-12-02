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

/// Add to a float that other traversal workers may update concurrently. The order of additions is unspecified.
IANE_CUDA_HD_WARNING_DISABLE
IANE_DECL_HYBRID inline void atomic_add(float& aTarget, float aValue)
{
#if defined(__CUDA_ARCH__)
	atomicAdd(&aTarget, aValue);
#else
	std::atomic_ref<float>(aTarget).fetch_add(aValue, std::memory_order_relaxed);
#endif
}

} // namespace iane::detail
