# Predicate checks

Include `<iane/algorithms/any_of.hpp>`.

```cpp
iane::any_of(samples, is_invalid, flag.view(), policy).wait();
```

`flag` is an integer view containing exactly one element on the source backend.
It receives 1 if the predicate is true for any element and 0 otherwise, including
for an empty source. For `[2, -1, 3]`, a predicate selecting negative values
writes 1. Use `iane::copy` to transfer a CUDA flag explicitly.

Use `map_view` or `zip_view` to check expressions without an intermediate image.
The predicate must be pure. It is evaluated for every element, in no specified
order. The source and flag must use disjoint storage.

CPU calls complete before returning. CUDA calls enqueue work on the selected
stream. Keep all referenced storage alive until the returned handle completes.
The operation allocates no image or scratch storage. Parallel CPU traversal may
allocate worker bookkeeping.
