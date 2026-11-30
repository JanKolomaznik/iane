# Scan and reduce

Include `<iane/algorithms/scan.hpp>` and `<iane/algorithms/reduce.hpp>`.
Scans and reductions use the same API on CPU and CUDA.

## Direct inclusive scans

```cpp
iane::inclusive_scan_along<0>(pixels, sums, plus_u64, std::uint64_t{0}, policy);
iane::inclusive_scan_along<1>(sums, sums, plus_u64, std::uint64_t{0}, policy).wait();
```

A direct call needs no execution context, preparation or scratch. Use
`inclusive_scan` to scan the whole view. The destination must be readable
because it also stores intermediate values. Source and destination can refer
to exactly the same elements, as in the second call above.

For input rows `[1, 2, 3]` and `[4, 5, 6]`, the first call writes
`[1, 3, 6]` and `[4, 9, 15]`. The second call writes `[1, 3, 6]` and
`[5, 12, 21]`. Use [`integral_image`](integral_images.md) for a table with a
zero border and constant-time box sums.

## Prepared operations

Prepare an operation to use exclusive scans, reductions or a destination that
cannot be read. A prepared operation can be reused with views of the same shape.

```cpp
auto exec = iane::make_execution_context(policy);

auto offsets = exec.prepare(
    iane::exclusive_scan(plus_u64, std::uint64_t{0}), counts, positions);
auto total = exec.prepare(
    iane::reduce(plus_u64, std::uint64_t{0}), counts, scalar);

exec.run(offsets, counts, positions);
exec.run(total, counts, scalar).wait();
```

Here `plus_u64` is a host/device callable taking two unsigned 64-bit values.
For counts `[2, 3, 5]`, the scan writes `[0, 2, 5]` and the reduction
writes `10`.

## Operations

| Factory | Result |
| --- | --- |
| `inclusive_scan(op, init)`, `exclusive_scan(op, init)` | One prefix sequence over the whole view, with dimension 0 varying fastest. Output has the input shape. |
| `inclusive_scan_along<axis>(op, init)`, `exclusive_scan_along<axis>(op, init)` | One independent prefix sequence per line along the compile-time axis. Output has the input shape. |
| `reduce(op, init)` | One value in a writable 1D view of extent 1. |
| `reduce_along<axis>(op, init)` | One value per line, with the reduced axis removed. A 1D input uses the same extent-1 output as full reduction. |

Each sequence starts with `init`, applied once. Inclusive scan includes the
current element and exclusive scan stops before it. Empty scans produce no
writes. An empty reduction produces `init` for each existing output coordinate.
For example, reducing axis 0 of a `0 × 5` view produces five copies of
`init`. The type of `init` defines the accumulator type. Convert each input
element to that type before combining and use the same type for the output.

Require a pure associative operation for scan. Preserve operand order while
allowing regrouping. Also require commutativity for reduce, so the backend can
reorder operands. Floating-point results may differ across backends or worker
counts. Support readable expressions and strided inputs and outputs through
logical coordinates. Require distinct writable output locations. A scan can
write to exactly the same element that it reads at each coordinate. Other
overlap is unsupported. Reductions require disjoint input and output storage.
The accumulator must be trivially copyable with fundamental alignment.

## Execution and scratch

Reuse `execution_context`. Infer compatibility from the source and destination
view types, including nested expression operands, and check the policy against
that backend during preparation. Reduction writes into a view on that backend.
A CUDA scalar can feed subsequent CUDA work on the same stream or be transferred
explicitly when the host needs it.

Prepare using prototype views to validate shape and determine scratch size.
A prepared operation can reuse its reservation with new views of the same types,
extents and supported layouts. Keep the operation configuration in the prepared
state. Keep temporary storage in the context and suballocate it on each run.
Two sequential operations share a reservation sized to the larger requirement.
CUDA runs queue on the context stream, with the existing lifetime
and completion rules from [Prepared algorithms](prepared_algorithms.md).

The implementation chooses how to divide each operation from its shape and
backend. These choices can affect floating-point grouping.

- With enough independent lines, each line runs sequentially and different
  lines run in parallel. No scratch is needed. On CPU, inclusive scans along
  higher axes process adjacent lines together when the destination is readable.
- With fewer lines, long lines are divided into chunks. CPU work uses chunks no
  smaller than the policy's grain size and limits their number using the thread
  count. CUDA balances work inside chunks against combining their results.

Chunked inclusive scans with a readable destination first scan each chunk into
the destination. One task per line then combines the last elements of its
chunks. Finally, independent chunk tasks add the preceding result to their
other elements. The source is read once and no scratch is needed.

Other chunked operations first store one total per chunk in scratch. A second
pass combines totals, in order, for each line. Scans then read the source again
and write prefixes using these carries. Only the first carry starts with
`init`. Every source element is read before the corresponding destination is
written, so exact in-place operation is also safe.
