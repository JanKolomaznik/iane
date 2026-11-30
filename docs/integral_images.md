# Integral images

Include `<iane/algorithms/integral_image.hpp>`. The same calls work on CPU and
CUDA and for any supported image rank.

```cpp
// samples: W x H readable view or expression
// table:   (W + 1) x (H + 1) readable and writable view
iane::integral_image(samples, table, add{}, 0u, policy).wait();

// Host or device code, for example inside a transform callback:
auto sum = iane::box_sum(table, coord_t{x0, y0}, coord_t{x1, y1}, subtract{});
```

For rows `[1, 2, 3]` and `[4, 5, 6]`, the table is:

```text
0  0  0  0
0  1  3  6
0  5 12 21
```

`box_sum` with corners `(1, 0)` and `(3, 2)` returns `2 + 3 + 5 + 6 = 16`.

## Layout and construction

Each table axis has one more element than the source. The first element along
each axis is zero. `table[p]` combines all source elements in the half-open box
from the origin to `p`. This border avoids special cases when a box touches
the image origin. An empty source produces a zero-filled table.

Construction scans the source once along axis 0, then scans the table in place
along the remaining axes. It needs no additional image or scratch storage.
Source and table storage must be disjoint.

The accumulator can be a structure, such as sums of values, squared values and
invalid samples. Use `map_view` or `zip_view` to create it on demand.

## Box sums

`box_sum` takes half-open box corners in source coordinates and reads
`2^N` table elements for rank N. Corners must satisfy
`0 <= begin <= end <= source extent` on every axis. Clip boxes before the call
when needed. It performs no bounds checks.

The addition must be associative and commutative, `zero` must be its identity,
and `subtract(add(a, b), b)` must recover `a`. Minimum and maximum have no such
inverse, so they cannot use an integral image.

## Numerical range

Floating-point box sums subtract accumulated values that can be much larger
than the result. Error can therefore grow with image size and content, even
for a small box. Do not expect an exact zero for a constant box inside a
textured image. Results can also depend on how additions are grouped.

Unsigned integers give exact results when every box sum fits in the accumulator
type, even if the complete table sum wraps. Wrapping is exact only if the
accumulator itself performs unsigned arithmetic without narrowing. Use an
unsigned type at least as wide as `unsigned int` to avoid integer promotion to
a signed type.
