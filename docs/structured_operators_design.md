# Structured linear operators for blind deconvolution

Status: API proposal, not implemented and not part of the build.
All names below are proposed unless explicitly identified as existing.

## Scope and caller model

Represent structured matrices procedurally, preserving mathematical expressions
without materializing their entries. Separate operator descriptions, coefficient
bindings, prepared execution, and application-level optimization loops.

The first target is Sroubek and Milanfar, *Robust Multichannel Blind Deconvolution
via Fast Alternating Minimization*, IEEE TIP 21(4), 2012,
DOI 10.1109/TIP.2011.2175740, especially equations (17), (20)--(32) and section V-C.
The reference PDF is at `image_stacker/docs/sroubek-0376080.pdf` in this workspace.

The transcription below is grayscale, equal-noise, photometrically matched data.
RGB and spatially varying blur are extensions, not claims about the paper.

## Operator vocabulary

Use namespace `iane::linop`; retain IANE snake_case naming. Descriptors have
concrete template types, with no mandatory virtual base class.

| Expression | Contract |
| --- | --- |
| `image_space<float, 2>(extent)` | Scalar image domain with x-fastest logical coordinates. |
| `product_space(space, count)` | Runtime-sized ordered collection of identical spaces. |
| `coefficient(space)` | Typed coefficient slot; owns identity and shape metadata, not pixel storage. |
| `periodic_convolution(kernel_slot, image_space, origin)` | Square 2D BCCB operator; origin specifies the zero-displacement kernel element. |
| `finite_convolution(kernel_slot, input_space, output_box, origin)` | Zero-extended linear convolution restricted to an explicit output box. |
| `difference<axis>(space, boundary::periodic)` | Forward difference `x[p+e]-x[p]`. |
| `identity(space)` | Identity operator. |
| `diagonal(coefficient_slot)` | Pointwise multiplication in the spatial domain. |
| `zero(output_space, input_space)` | Rectangular zero operator. |
| `adjoint(A)` | Conjugate transpose under the declared discrete Euclidean inner products. |
| `normal(A)` | Exactly `adjoint(A) * A`; exposes a useful optimization pattern. |
| `A * B` | Composition: apply B first. Never elementwise multiplication. |
| `A + B`, `scalar * A` | Sum/scaling with compatible spaces. |
| `vstack({A, B})` | Shared domain, product codomain. |
| `hstack({A, B})` | Product domain, shared codomain; sums contributions. |
| `repeat_block_diagonal(A, count)` | Independent application of A to each input block. |

Runtime collections contain homogeneous concrete descriptor types. Static
heterogeneous blocks can use tuples. General heterogeneous runtime graphs are
outside the initial scope. Dynamic image counts must not become template counts.

For periodic convolution, define the exact convention
`(H x)[p] = sum_q h[q] x[(p - (q-origin)) mod extent]`.
Finite convolution uses the same displacement convention, zero outside its input
domain, and evaluates only coordinates in output_box. Valid convolution is a
choice of output_box for which all required input samples are available.
Adjoints include zero insertion for an output crop and accumulation back into
the input domain; reversing a kernel alone is not a sufficient contract.

Descriptions own child descriptors by value. Copies of a coefficient slot retain
the same immutable identity, so repeated occurrences share an update. No global
slot registry. Bindings borrow views only for the duration of refresh execution.
Initial implementation scope: real float 2D images with complex FFT internals;
the notation does not promise arbitrary rank or scalar precision support.

## Prepared execution and explicit updates

Existing `execution_context::prepare/run` accepts source/destination prototype
views and returns completion handles. The following workspace API is a proposed
extension/adaptor, not something already available in IANE. It can internally
prepare existing FFT operations, but must not reach into private context state.

```cpp
namespace op = iane::linop;
auto image = op::image_space<float, 2>(extent);
auto support = op::image_space<float, 2>(kernel_extent);
auto h = op::coefficient(support);
auto H = op::periodic_convolution(h, image, kernel_origin);
auto A = op::normal(H) + 0.01f * op::identity(image);

auto work = op::prepare_workspace(
    context,
    op::requests(
        op::apply_request(H, input.const_view(), output.view()),
        op::solve_request(A, rhs.const_view(), result.view(),
            op::spectral_spd_options{.relative_floor = 1e-7f})));

auto refreshed = work.refresh(op::bindings(op::bind(h, psf.const_view())));
auto done = work.solve(A, rhs.const_view(), result.view());
done.wait();
```

Here `context` is an existing backend-specific IANE execution context. Preparation
uses prototype layouts only, allocates persistent buffers, prepares FFT plans,
and reserves scratch. Product spaces use proposed `block_views(...)` adapters;
they need not be physically concatenated. The adapter must become an explicit
extension of the prepared-execution contracts, rather than assuming current
single-view concepts already accept products.

Workspace requirements:

- Context outlives workspace; CUDA stream outlives both. Workspace is movable,
  not copyable or concurrently reusable. Destruction waits for its pending work.
- Refresh snapshots supplied coefficients into owned prepared storage and updates
  all dependent caches. First refresh supplies every required slot; later refreshes
  may supply only changed slots. No automatic dirty detection of borrowed memory.
- CPU execution completes on return. CUDA methods enqueue on the context stream
  and return completion handles. Same-stream refresh followed by solve is ordered
  without a host wait; borrowed refresh inputs remain alive until refresh completes.
- Application input/output storage remains alive through completion. Cross-backend
  transfer is explicit with `iane::copy`, never hidden in apply or refresh.
- Shapes, backend, block count and prepared strides are fixed. Mismatch is an
  error, requiring preparation of a new workspace. Initial FFT lowering stages
  strided views into prepared packed buffers; it does not assume cuFFT supports
  every IANE view layout directly.
- Refresh, apply and solve do not allocate, replan, or grow storage. Only operations
  registered during preparation can be submitted. Known safe aliasing is declared
  per request; otherwise overlapping input/output is rejected.
- Scalars embedded in expressions are fixed at preparation. A changed penalty
  parameter initially requires new preparation; scalar parameter slots can be
  added later if continuation experiments require them.

`relative_floor` is an acceptance threshold relative to the largest eigenvalue,
not a clamping regularizer. A nonpositive or excessively small denominator fails
the solve. CUDA numerical failures are reported through completion; output is
invalid on failure. Additional damping must appear explicitly as `eta * I`.

Solver selection is explicit: `spectral_spd_options`, `dense_cholesky_options`
with a hard memory budget, or `pcg_options` with residual tolerance and iteration
limit. No silent switch from a direct solver to iteration. PCG additionally
reports final residual, convergence, iteration count and breakdown.

## Structure-aware lowering

Spectral execution recognizes normal/sum/composition expressions whose factors
share the same periodic grid and Fourier basis. It compiles `normal(H)` to
`abs2(h_hat)` and a compatible sum to one spectral sum, with one forward/inverse
FFT pair per application or solve. It must not execute every expression node as
a separate FFT pipeline. FFT normalization is internal: mathematical `F^-1`
includes the image-size division missing from the native inverse FFT.

The normal of a vertical stack is a sum of normals, even though the stack itself
is rectangular. A spatially varying diagonal, crop, or finite-support embedding
does not preserve BCCB structure. Unsupported spectral requests fail at preparation.
Packed real spectra are an internal storage optimization; the external adjoint is
defined in real spatial coordinates, avoiding incorrect unweighted packed-spectrum
inner products.

## Image step: equations (22)--(26)

Let H vertically stack the K image convolution operators, g stack observations,
and D vertically stack the two forward differences. With the paper's notation,

    A_u = H* H + (alpha/gamma) D* D
    rhs = H* g + (alpha/gamma) D* (v + a)
    A_u u_new = rhs
    v_new = shrink_l2(D u_new - a, 1/alpha)
    a_new = a - D u_new + v_new

The signs follow the paper's scaled dual convention, not the opposite convention
sometimes used in ADMM descriptions. Shrinkage acts on each two-component gradient:
`r * max(1 - tau/length(r), 0)`, returning exactly zero when length is zero.

```cpp
auto H = op::vstack(frame_convolutions); // K periodic H_i descriptors
auto D = op::vstack({
    op::difference<0>(image, op::boundary::periodic),
    op::difference<1>(image, op::boundary::periodic)});
auto A_u = op::normal(H) + (alpha / gamma) * op::normal(D);
```

With requests for `adjoint(H)`, `D`, `adjoint(D)` and the spectral solve prepared:

```cpp
work.apply(op::adjoint(H), observations, ht_g);
// Inner loop; assign/shrink_l2 denote separately prepared pointwise operations.
assign(gradient_rhs, v + a);
work.apply(op::adjoint(D), gradient_rhs, dt_rhs);
assign(rhs, ht_g + (alpha / gamma) * dt_rhs);
work.solve(A_u, rhs, u);
work.apply(D, u, du);
shrink_l2(du - a, 1.0f / alpha, v_next);
assign(a_next, a - du + v_next);
// Swap current/next views after submitting uses in stream order.
```

`assign` and `shrink_l2` above are pseudocode for IANE expression materialization
and a prepared proximal kernel, not additional operator algebra overloads.
All shown intermediate views have preallocated storage. Recompute `H* g` and the
denominator after PSFs change, not inside each inner iteration. For each frequency,

    denom = sum_i abs2(h_hat_i)
          + (alpha/gamma) (abs2(dx_hat) + abs2(dy_hat)).

Periodic boundaries reproduce the computational approximation described in V-C,
not the original valid-convolution model exactly. A consistent valid-convolution
variant uses finite H_i and their exact adjoints, and an explicitly chosen PCG
solver. It cannot reuse the spectral denominator as an exact inverse.

## Kernel step: equations (17), (28)--(32)

Let U_i map a compact kernel to the observed image using the fixed current image u.
For a periodic data model, construct it as

    U_i = C_u E,

where E zero-embeds the compact kernel at signed offsets `q-origin` on the periodic
grid, and C_u convolves with full-grid u with origin zero. This gives exactly the
same bilinear forward model as H_i u. E* gathers those same coefficients.
Proposed constructor: `kernel_embedding(support, image, kernel_origin)`.
A finite data model instead constructs U_i with finite convolution using u as
coefficients, the compact kernel as input, and matching output coordinates.
Never mix different image/kernel data models inadvertently.

U is block diagonal with K copies of U_i. For two images the paper defines

    B = [Delta G_2, -Delta G_1],     R_delta = B* B.

G_i is valid convolution with observed image g_i, acting on compact kernels;
Delta is a discrete Laplacian acting on its output. Output boxes for G_i and
Delta must be specified so all compared rows represent the same valid locations.
For K images stack one such block row for every i < j. Blocks in columns i and j
are Delta G_j and -Delta G_i, respectively; other blocks are zero. This is an
application-side assembly of generic block operators, not a blind-deconvolution
primitive that IANE needs to own.

```cpp
auto B = op::hstack({Delta * G2, -1.0f * (Delta * G1)}); // K = 2
auto R_delta = op::normal(B);
auto U = op::repeat_block_diagonal(U_one, frame_count);
auto kernels = op::product_space(support, frame_count);
auto A_h = op::normal(U)
    + (delta / gamma) * R_delta
    + (beta / gamma) * op::identity(kernels);
```

The inner updates are

    rhs = U* g + (beta/gamma) (w + b)
    A_h h_new = rhs
    w_new = max(h_new - b - 1/beta, 0)
    b_new = b - h_new + w_new.

Prepare `adjoint(U)` and the selected solver for A_h, then use the same
apply/pointwise/solve pattern as the image step. Refresh u and refactor A_h once
per outer image update; reuse that factorization within the kernel inner loop.
R_delta depends only on observations and is prepared once for a fixed dataset.
The explicit matrix has dimension K times the compact support pixel count.
Dense Cholesky is the paper's V-C strategy; PCG is an alternative design path.
Finite support and inter-frame blocks mean A_h is not generally a scalar BCCB
operator. A spectral-only solve request must reject it.

Preserve the distinction between h (unconstrained quadratic iterate) and w
(nonnegative proximal iterate); h need not be nonnegative before convergence.
The paper uses one-sided L1 shrinkage, not projection onto the probability simplex.
Adding exact per-kernel unit sums changes the proximal subproblem: on the simplex
L1 is constant, so it cannot be described as reproducing equations (21)/(32).
Initialization, scale handling, outer/inner stopping and final feasibility checks
belong to the application algorithm and must be specified before implementation.

## RGB and future operators

For independent per-color TV, reuse A_u for all colors with distinct RHS values.
Shared PSFs give a kernel normal contribution `sum_c normal(U_c)` and RHS
`sum_c adjoint(U_c) g_c`. Summing per-color MC penalties is a possible extension,
but its weights must be specified; it is not identical to the grayscale paper.

Spatial masks and local blur can reuse operator sums/compositions and exact
adjoints. Their solves use explicitly selected iterative methods; the same API
must not imply the same cost. Overlapping patch extraction/assembly, resampling
adjoints and preconditioners are later operators, not initial implementation scope.

## Acceptance criteria for a later implementation

1. Tiny explicit matrices agree with procedural apply, adjoint and normal.
2. Dot-product adjoint tests cover asymmetric kernels, noncentral origins, odd/even
   extents, cropping, embedding, differences and block assembly on CPU/CUDA.
3. Spectral solves agree with small dense reference solves; singular systems fail.
4. PSF updates change cached spectra and denominators, without planning/allocation.
5. Forward models agree when viewed as H(h)u or U(u)h, including boundaries.
6. Reference ALM updates check both dual signs and thresholds against the paper.
7. Benchmark setup, refresh and execution separately; count FFTs, allocations,
   transfers and peak memory before claiming any performance benefit.
