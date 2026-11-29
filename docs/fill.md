# Filling a view

```cpp
#include <iane/algorithms/fill.hpp>

iane::fill(image.view(), 7).wait();
iane::fill(image.view().subview(iane::math::vec2i{1, 1}, iane::math::vec2i{3, 2}), 42).wait();
```

The first call assigns 7 to every pixel. The second assigns 42 only to the
selected rectangle; surrounding pixels and padding remain unchanged.
The destination view determines the backend and rank. The optional third
argument is a `cpu_policy` or `cuda_policy`, as with `for_each`.

The value is copied before traversal and assigned using normal C++ assignment
semantics, including conversions. Structured pixel values are supported.
Empty views perform no assignments. Strided views and subviews are supported;
distinct coordinates must refer to distinct writable elements.

CPU execution completes before return. CUDA execution requires compilation
with CUDA and device-compatible value copying and assignment; it enqueues work
on the selected stream. Keep destination storage alive until the returned
handle completes. The algorithm allocates no image storage and performs no
transfers or implicit CUDA synchronization. CPU parallel scheduling may
allocate worker bookkeeping.
