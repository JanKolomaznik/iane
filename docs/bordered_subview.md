# Bordered subviews

Include `<iane/view/bordered_subview.hpp>` to borrow a rectangular processing
domain and keep the surrounding pixels of its source available to a discrete
locator.

```cpp
auto interior = iane::bordered_subview(source, iane::math::vec2i{2, 2},
	iane::math::vec2i{6, 4});
iane::transform_locator(interior, output, filter, iane::border_mode::clamp,
	policy).wait();
```

For a `10 × 8` source and a `6 × 4` output, the first callback sees position
`{0, 0}`. It can read offset `{-2, 0}` to get source pixel `{0, 2}`. Offset
`{-3, 0}` reaches beyond the readable region and uses the locator's border
mode. A filter with radius two sees real pixels at every output position.

Iteration and output coordinates are local to the crop. `dimensions()`
describes the crop, while `readable_origin()` and `readable_extent()` describe
the readable box in those same coordinates. Direct indexing returns a value
and requires a coordinate inside that box. A bordered subview of another
bordered subview inherits its readable box, translated into the new coordinates.
An ordinary subview bounds reads to its own extent.
`make_interpolated_view` applies its own padding rules at the logical crop
boundary for continuous sampling.

If every offset is valid, choose `iane::unchecked` explicitly:

```cpp
iane::transform_locator(interior, output, filter, iane::unchecked, policy).wait();
```

This also works with `for_each_locator` and as the third argument to
`compact_transform_locator`. Builds without `NDEBUG` assert that each sample
is within the readable box. With `NDEBUG`, the locator directly indexes the
source without reading its bounds. Out-of-box offsets violate the caller's
precondition. For the crop above, a filter with radius two meets it.

The adapter works with readable CPU and CUDA views using IANE's standard
signed coordinates, including strided views and readable expressions. It
borrows the source descriptor, allocates no
storage, and requires the backing storage to remain alive through completion.
The output of a neighborhood computation must be disjoint from the entire
readable source region. The factory rejects crops outside the logical source
domain. Empty crops inside that domain are valid and visit no positions.
