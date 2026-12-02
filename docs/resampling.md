# Resampling and sampled neighborhoods

```cpp
auto source = iane::make_interpolated_view(
    input.const_view(), iane::linear, iane::border_mode::clamp);
iane::resample(source, output.view(), output_to_input, policy).wait();
```

Include `<iane/algorithms/resample.hpp>` and
`<iane/view/interpolated_view.hpp>`. The map receives the center of each
destination pixel in continuous destination coordinates and returns a
continuous position in the source. Coordinates start at the outer corner of
each view. The center of index `i` is `i + 0.5` along each axis. An identity
map preserves pixel centers. For example, resizing a 1D source of width 4 to
width 2 with the map `p -> 2 * p` samples positions 1 and 3. For source values
`[10, 20, 30, 40]`, linear interpolation yields `[15, 35]`.

The views share a backend, and the source and destination may have different
ranks. For example, a map from a 2D point to a 3D point can extract a plane from
a volume. The map must be callable on the selected backend and return a
position compatible with the source's `sample_coord_t`. Destination
coordinates use the float coordinate type for its rank. Resampling visits the
destination once, uses no intermediate image and follows the source sampler's
interpolation and boundary rules. A CUDA texture view can be passed directly.
Keep borrowed storage alive through completion and use disjoint source and
destination storage with distinct output locations.

The software adapter borrows a readable view and preserves integer indexing.
It also works with strided views, crops and readable expressions. `nearest`
selects `floor(p)` on each axis and returns the source value type. At a shared
edge it selects the higher index. `linear` interpolates scalar values using
neighbors around `p - 0.5` on every axis. It promotes integral input to float
and preserves floating-point input types. Clamp extends the edge texel, while
zero padding supplies zero for each tap outside the view. For example, a
linear sample at the outer corner of a 2D view with zero padding returns one
quarter of the first texel. Empty views and nonfinite sample positions return
zero. The adapter requires nonnegative extents. The caller chooses an output
element type that can represent the result.

```cpp
iane::sampling_image_locator locator(source, center);
auto value = locator.sample(offset);
```

Include `<iane/locator/sampling_image_locator.hpp>`. The locator implements
`iane::concepts::SamplingLocator`. `position()` returns the continuous
center in source coordinates, and `sample(offset)` samples at
`position() + offset`. A zero offset samples the center. The locator borrows
the source and inherits its filtering and boundary rules. It can be used
inside CPU or CUDA callbacks for tasks such as extracting subpixel patches.

## Choosing between resample and resize

Both operations take the same filter kernels but answer different questions.

| | `resample(sampler, destination, map)` | `resize(kernel)` |
| --- | --- | --- |
| Purpose | Geometry: shifts, warps, deformation fields, crops, slices of volumes | Change the sample count of an image or volume: thumbnails, pyramid levels, enlarging |
| Mapping | Any pure map from destination centers to source positions; ranks may differ | Fixed: both images have one rank and span the same box |
| Filtering | The sampler's method: `nearest`, `linear` or a kernel at unit width | The kernel, widened by the shrink ratio on each shrinking axis |
| Shrinking | Aliases: only taps near each mapped point are read | Antialiased: each output pixel averages its footprint |
| Passes | One, no intermediate | One separable pass per axis; intermediates in scratch (prepared algorithm) |
| Borders | The sampler's border rule | Clamped |

When enlarging or keeping the extent, `resize(kernel)` and `resample` with
`make_interpolated_view(source, kernel)` and a scaling map give the same values
up to rounding and border handling.

Missing functionality:

- TODO: Antialiased `resample` for maps that shrink, through a sampler with a
  per-sample footprint, for example from the map's Jacobian. Its non-separable
  cost grows with the square of the shrink ratio.

## Filter kernels

Include `<iane/math/filter_kernel.hpp>`. A kernel satisfies
`iane::concepts::FilterKernel`: `support()` is its half width in pixels at unit
scale and `kernel(distance)` its unnormalized weight. Both are pure and callable
on host and device. Algorithms normalize the weights of every output sample.

| Kernel | Support | Interpolates | Notes |
| --- | --- | --- | --- |
| `box_kernel` | 0.5 | yes | Nearest at unit scale, averaging when shrinking; no overshoot |
| `triangle_kernel` | 1 | yes | Linear interpolation; tent averaging when shrinking |
| `cubic_kernel{b, c}` | 2 | if b = 0 | `catmull_rom()` (0, 0.5) is sharp; `mitchell()` (1/3, 1/3) rings less |
| `lanczos_kernel{lobes}` | lobes | yes | Sharpest; slight ringing near edges |
| `gaussian_kernel{sigma}` | 3 sigma | no | Smooth, no ringing |

Callers can define their own kernels with the same two members.

## Resizing

Include `<iane/algorithms/resize.hpp>`. `resize(kernel, options)` is a prepared
algorithm for `execution_context`, like the separable wavelets:

```cpp
auto context = iane::make_execution_context(policy);
auto operation = context.prepare(iane::resize(iane::lanczos_kernel{3}), input.const_view(), output.view());
context.run(operation, input.const_view(), output.view()).wait();
```

- Both images span the same rectangle. With the outer corner as zero, a
  destination center `d` reads around source position
  `(d + 0.5) * source_size / destination_size - 0.5` on each axis.
- Shrinking an axis widens the kernel by the shrink ratio, which suppresses
  aliasing. Enlarging keeps unit width and interpolates. Equal extents
  reproduce the input with interpolating kernels. Samples beyond the border are
  clamped.
- `resize_options::clamp` optionally limits every output component to a
  `value_range`, applied in the final pass. Use it to remove the overshoot of
  Lanczos and cubic kernels when the range matters.
- Any rank works: lines, images and volumes. Pixels are arithmetic or
  `math::vector` values; integral pixels are filtered in float. One pass filters
  each axis in order, starting with axis zero. Every pass but the last writes a
  scratch intermediate with the destination extent on the axes done so far and
  the source extent on the others; intermediates alternate between two scratch
  regions, so any rank needs at most two. A line needs no scratch. All passes run
  on the destination backend. Preparation validates the kernel, range and extents and
  allocates nothing; `scratch_bytes()` reports the intermediate. Applications
  that own their memory can run the state directly with an `iane::scratch_space`.
- An image pyramid is built by resizing each level from the previous one into
  the levels of an `image_pyramid` or a `pyramid_view` over caller storage.
- Tests check constants and a downscaled linear ramp for every kernel, a line
  and a volume that shrinks, keeps and grows different axes, equal extents for
  interpolating kernels, removal of a pixel-scale checkerboard, the
  clamp and invalid arguments, on CPU and CUDA.

## Kernel sampling

A kernel can also be passed as the method of `make_interpolated_view`:

```cpp
auto source = iane::make_interpolated_view(input.const_view(), iane::cubic_kernel::catmull_rom());
iane::resample(source, output.view(), output_to_input, policy).wait();
```

The sampler evaluates the kernel at unit scale around `p - 0.5` on every axis,
with weights normalized per axis, and follows the view's border rule for each
tap. It interpolates without antialiasing, so use `resize()` to shrink. It
accepts arithmetic and `math::vector` texels and promotes integral texels to
float. `triangle_kernel` gives the same values as `linear`. The `nearest` and
`linear` tags are unchanged.
