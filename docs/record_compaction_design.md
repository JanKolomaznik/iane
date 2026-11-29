# Stable record compaction — design proposal

Status: the record compaction API is implemented. The snippets use caller-supplied
views and callbacks. See the [record compaction CLI](../examples/record_compaction/README.md)
for a standalone example.

## Motivation and scope

Collecting records from an image is a selection and placement operation: each
logical input position contributes either zero or one record to a bounded 1D
output. A shared counter incremented inside `for_each_position` is safe only
under serial execution. Concurrent increments and capacity checks race, and
making the counter atomic alone does not preserve record order or which records
survive truncation. A host reference capture and an exception thrown inside the
callback also do not provide a CUDA implementation.

The algorithm owns output placement, counting, and scratch management.
Callers supply a pure selection predicate and a pure record projection. The
same API supports serial CPU, parallel CPU, and CUDA, without making CPU-only
use depend on CUDA headers or runtime libraries.

The first version handles zero or one record per position. Variable numbers of
records per position, unordered atomic append, and automatic output allocation
are outside its scope.

## Relationship to existing algorithms

[`compact`](../include/iane/algorithms/compact.hpp) already provides stable
coordinate selection, bounded writes, a full match count, and prepared workspace
reuse. Its predicate receives a pixel value and may run twice. See
[Histogram, compaction and pyramids](histogram_compaction_pyramids.md).

The new family retains those output semantics but supports arbitrary records,
position-aware callbacks, and neighborhood locators. It evaluates its predicate
once per logical input position on every successful run. Existing `compact`
remains source-compatible; sharing its internal machinery is an implementation
choice, not a prerequisite or a change to its documented evaluation guarantees.

## API

Include `<iane/algorithms/compact.hpp>`:

```cpp
template<class TRecords, class TCount>
struct collection_output {
	TRecords records;
	TCount count;
};

template<class TPredicate, class TProjection>
auto compact_transform(TPredicate aPredicate, TProjection aProjection);

template<class TPredicate, class TProjection>
auto compact_transform_position(TPredicate aPredicate, TProjection aProjection);

template<class TPredicate, class TProjection, class TBorder = border_mode>
auto compact_transform_locator(TPredicate aPredicate, TProjection aProjection,
	TBorder aBorder = border_mode::clamp);
```

These are factories consumed by `execution_context::prepare`, not immediate
execution functions. Dimensionality comes from the input view type.

| Factory | Predicate arguments | Projection arguments |
| --- | --- | --- |
| `compact_transform` | Read-only pixel value/reference | Read-only pixel value/reference |
| `compact_transform_position` | Read-only pixel value/reference, logical coordinate | Read-only pixel value/reference, logical coordinate |
| `compact_transform_locator` | Read-only `image_locator` | Read-only `image_locator` |

The predicate result must be convertible to `bool`. The projection result must
produce a value assignable to the record view's element. Both callbacks are stored by value
and must be const-invocable on the selected backend. CUDA callables require the
appropriate existing host/device annotations. The first version requires
trivially copyable record values with supported alignment on both backends.

### Position-based record collection

This call selects positive pixels and records their coordinates and
values. `aRecords` is a writable 1D view of `sample_record`; `aCount` is a
writable 1D view of `std::size_t` with extent one. All views use the same backend.

```cpp
struct sample_record {
	int x;
	int y;
	float value;
};

auto output = iane::collection_output{aRecords, aCount};
auto exec = iane::make_execution_context(aPolicy);
auto collect = exec.prepare(
	iane::compact_transform_position(
		[] IANE_DECL_HYBRID (float aValue, const iane::math::vec2i&) {
			return aValue > 0.0f;
		},
		[] IANE_DECL_HYBRID (float aValue, const iane::math::vec2i& aPosition) {
			return sample_record{aPosition[0], aPosition[1], aValue};
		}),
	aImage, output);

exec.run(collect, aImage, output).wait();
```

For a 3-by-2 image whose rows are `[-1, 2, 3]` and `[4, -5, 6]`, a capacity-two
output receives `{1, 0, 2}` and `{2, 0, 3}`. The count is four. With capacity
six, the first four entries contain all selected records and the last two
entries remain untouched.

### FAST candidate collection

`fast_candidate` below denotes an application-defined pure host/device functor.
It holds the image extent, excluded border, and threshold by value. It checks
the center against the excluded border before inspecting the neighborhood.
Its implementation is deliberately omitted from this API sketch.

```cpp
using locator_t = iane::image_locator<decltype(aImage)>;
auto output = iane::collection_output{aKeypoints, aCount};
auto collect = aExec.prepare(
	iane::compact_transform_locator(
		fast_candidate{aImage.dimensions(), aBorder, aParameters.threshold},
		[] IANE_DECL_HYBRID (const locator_t& aLocator) {
			const auto point = aLocator.position();
			return Keypoint{point[0], point[1], 0};
		}),
	aImage, output);

aExec.run(collect, aImage, output).wait();
```

The application validates the FAST border and parameters before submission.
For a detector that requires an in-bounds neighborhood, the excluded border
must cover that neighborhood's radius. Images with no eligible interior yield
zero candidates. Locator clamping does not replace the detector's explicit
border rejection. Locator coordinates are relative to the supplied view. For a
[bordered subview](bordered_subview.md), the border rule uses its readable box.
Pass `iane::unchecked` when every sample is inside that box. The callbacks
then receive `image_locator<TView, unchecked_t>` and reads assert bounds
only when assertions are enabled.

### Reading the count and handling capacity

The primitive does not throw for insufficient record capacity. On CPU, the
caller can read `aCount[0]` after a successful run. On CUDA, the count stays on
the device and can feed subsequent device work on the same stream.

A host-facing CUDA wrapper may explicitly download the count:

```cpp
// aTransferPolicy uses the same CUDA stream as aExec.
// aHostCount is an extent-one host view; aDeviceCount is a device view.
aExec.run(collect, aDeviceImage, deviceOutput);
iane::copy(aDeviceCount, aHostCount, aTransferPolicy).wait();
const auto required = aHostCount[0];
if (required > aCapacity) {
	throw std::length_error("Feature candidate capacity exhausted");
}
```

This wait makes the count available on the host; it does not transfer records.
Download the populated record prefix separately with `iane::copy` when needed.
A wrapper returning a host `std::size_t` necessarily introduces completion and
count-transfer costs on CUDA. The prepared primitive must not hide those costs.

## Contract

### Selection, ordering, and evaluation

Let `N` be the logical input size, `M` the number of selected positions, and `C`
the record capacity. Logical traversal order has axis zero varying fastest.

- Every successful run evaluates the predicate exactly once at each of the `N`
  positions, even when capacity is zero or has already been exhausted.
- Output entries `[0, min(M, C))` contain the first selected records in logical
  order. Entries after that prefix remain untouched.
- The projection is evaluated exactly once for each record actually written,
  and never for rejected positions or selected positions beyond capacity.
- The count is replaced with `M` on each successful run. It is not an append
  cursor and may exceed capacity. The number written is `min(M, C)`.
- Empty input writes a zero count and no records. Zero capacity remains a valid
  count-only invocation.

Invocation order is unspecified. Callbacks must not rely on shared mutation,
execution order, worker identity, or invocation of the other callback. Input
storage must remain unchanged throughout the operation. A lazy source may be
read again during projection: the once-only guarantee concerns predicate calls,
not source-expression evaluation or memory reads.

Stable order is guaranteed across worker counts and supported layouts for the
same selection results. Floating-point differences between CPU and CUDA can
still change predicate outcomes or projected values; bitwise equality across
backends is not promised.

### Views, backend, and lifetime

The source is a readable view or expression of positive rank. Records and count
are writable 1D views; count has element type `std::size_t` and extent one.
Supported strided layouts and subviews are addressed by logical coordinates,
not by assuming packed storage. Writable elements must refer to distinct memory.

All participating explicit views, including nested expression operands, must
have compatible backend types. Preparation rejects mixed CPU/CUDA computation
at compile time and checks policy compatibility. Transfers remain separate
`iane::copy` operations. Arbitrary views hidden in callback captures cannot be
introspected reliably; callers remain responsible for their backend, lifetime,
and read-only access. Prefer explicit source expressions over hidden inputs.

Source storage, records, count, and scratch must be mutually disjoint. The
algorithm owns no image or output storage. Borrowed storage and prepared state
must remain valid through completion. Follow the existing
[prepared algorithm lifetime rules](prepared_algorithms.md), including context
and stream ownership and separate contexts for overlapping work.

### Validation and failures

Preparation validates shapes, count extent, policy, and representability of
element counts and scratch sizes. Use checked arithmetic for products, byte
sizes, alignment padding, and scan reservations. A run validates replacement
views against the prepared requirements before submission. Output capacity may
change between runs without changing the input shape or view types.

Insufficient capacity is a normal result, reported by the full count. Invalid
runtime arguments throw `std::invalid_argument`; unrepresentable size
calculations throw `std::overflow_error`. Allocation and backend failures follow
the existing context and execution-handle behavior.

CPU callback exceptions propagate after workers finish; output and count may be
partial or stale, and no rollback is promised. CUDA callbacks must not throw.
Device execution errors are handled through the existing CUDA completion path,
not encoded as capacity overflow. Results are valid only after successful
completion.

## Implementation strategy

Keep orchestration separate from traversal, scratch layout, scan, and record
placement. Reuse existing coordinate mapping, CPU scheduling, locators, and
execution handles. Share the placement invariant across backends:

```text
output_index = selected_count_before_chunk + selected_count_before_position_in_chunk
```

Every selected position has a unique index. Only indices below capacity are
written, without atomically reserving global output slots.

### Prepared state and scratch

Prepared state stores shape, callback configuration, logical chunk partition,
and scratch requirements, without retaining prototype view storage. Scratch is
reserved through `execution_context` and reused across runs; the execution path
does not allocate a temporary image or resize the output.

The parallel baseline stores one selection byte per input position plus one
count/offset per chunk. CUDA additionally reserves hierarchical scan temporary
storage. This is `O(N + K)` storage for `K` chunks, without a full-size array of
projected records or per-pixel `std::size_t` offsets. Separate chunk counts and
offsets may be used where needed by the scan implementation.

### Serial CPU

Use a direct logical-order traversal with a local match count. Evaluate the
predicate once; for each match, project and write only if the current count is
below capacity, then increment the count regardless of capacity. Publish the
total after traversal. No selection scratch is needed on this path. This path
defines a simple reference implementation for parallel verification.

### Parallel CPU

1. Partition the logical input into contiguous chunks using CPU scheduling
   policy. For each chunk, evaluate and store selection bytes and its total.
   Complete this stage before reading its results.
2. Compute exclusive prefix sums of chunk totals and publish their sum as the
   full count. The CPU implementation scans the compact chunk table in one pass.
3. Process chunks independently. Walk cached flags in logical order, maintain
   a local selected rank, and project/write selected entries whose global index
   is below capacity. A chunk wholly beyond capacity can skip this stage.

Reuse the existing CPU executor when supplied. Workers own disjoint logical
flag regions and disjoint record intervals. Worker identity does not determine
record ordering. Completion barriers and exception propagation use the existing
CPU execution infrastructure. Serial and parallel paths have identical success
semantics, including predicate and projection invocation counts.

### CUDA

1. Enqueue selection over logical tiles. Threads evaluate predicates, store
   selection bytes, and reduce each tile's selected count. Partial tiles treat
   inactive lanes as unselected while preserving collective participation.
2. Enqueue an exclusive scan of tile counts. A hierarchical device scan handles large inputs, with intermediate levels
   allocated from context scratch.
   Publish the full sum to the count view. Do not download totals for scheduling.
3. Enqueue placement. Reload cached flags, compute an exclusive selected rank
   within each tile, add the scanned tile offset, and project/write entries
   below capacity. Define tile ranks by logical input order, not scheduling
   order. Every lane required by a block collective participates before any
   capacity-based early exit.

All stages run on the context stream and return a completion handle without a
host wait. Kernel boundaries supply stage ordering. Empty input still enqueues
the count reset; zero capacity can omit placement but cannot omit selection or
counting. Kernel launch limits and index arithmetic must support the validated
domain, using tiled/grid-stride scheduling where necessary.

Use `std::size_t` for global counts and offsets, including hierarchical sums.
Narrow local counters are permitted only when tile bounds prove they cannot
overflow. No global atomic append counter or device exception is required.
The CUDA implementation uses toolkit-provided CUB block scans for tile ranks
and for each level of the hierarchical scan.

The current coordinate compaction's single-task offset pass can guide an initial
prototype, but is not the intended scalable CUDA scan implementation.

## Validation and performance

The shared CPU and CUDA test cases check stable order, strided output writes,
untouched tails, zero capacity, an empty input, partial tiles, multiple scan
levels, and prepared reuse with different input regions and capacities. A
locator case checks reads beyond the crop and compaction using those values.
CPU tests count predicate and projection calls under serial and parallel
policies and check invalid count extents.

Benchmark sparse and dense selection, cheap and expensive predicates, and
varying capacities. Report preparation, computation through completion, and
transfers separately; exclude completed warm-up runs from samples. Compare the
cached-predicate strategy with the existing coordinate compaction where their
outputs are equivalent. Use measurements to tune chunk sizes and scan strategy,
without weakening ordering or evaluation guarantees.

## Possible later extensions

A fused selection-and-record callback could avoid recomputing expensive shared
features between predicate and projection, at the cost of caching candidate
records. It needs a separate storage and evaluation contract. Similarly,
multiple records per position require a count/scan/emit interface with explicit
per-position emission counts. Neither extension belongs in the first version.
