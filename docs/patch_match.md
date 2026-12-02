# PatchMatch correspondence search

Include `<iane/algorithms/patch_match.hpp>`. Everything is in namespace
`iane::patch` and runs on CPU and CUDA with the same code. The engine knows
nothing about a particular application. A **space** defines what a candidate
is, a **cost** scores it, and a caller-owned **field** keeps the k best
candidates of every query. Voting turns a field back into pixels.

```cpp
namespace pm = iane::patch;
const pm::translation_space<> space{source_extent, 1, radius};
const auto cost = pm::make_ssd_cost(target, pm::view_set<source_view_t>(source), radius);
const pm::all_queries queries{target_extent};

pm::initialize(space, cost, queries, field, seed, policy);
auto exec = iane::make_execution_context(policy);
auto search = exec.prepare(pm::patch_match(space, cost, pm::search_options{.iterations = 5}), queries, field);
exec.run(search, queries, field);

pm::clear_votes(votes, policy);
pm::gather_votes(field, cost.sources, votes, pm::vote_options{.radius = radius}, policy);
pm::resolve_votes(votes, output, policy).wait();
```

`field` is a writable 2D view of `pm::nearest<pm::source_match, k>` and
`votes` a writable 2D view of `pm::vote_sum<pixel>`, both with the target's
extent. Progress, cancellation and timing belong to the caller between runs.

| Use | Candidate | Cost | Pieces |
| --- | --- | --- | --- |
| Patch reconstruction, retargeting | source position | SSD | coherence `gather_votes`, completeness `scatter_votes` |
| Hole filling | source position | SSD, target weights | source validity mask, query mask, voting |
| HDR reconstruction [Sen 2012] | position and source index | SSD on exposure-mapped views | several sources, both votes, pyramid |
| Non-local denoising, grouping | source position | SSD | k > 1, `exclude_radius = 0` |
| Optical flow, dense correspondence | position | SSD or custom | `resample_field` between levels |

Similarity-transform and stereo-plane candidates fit the same concepts as new
spaces; they are not implemented yet.

TODO: Everything here is 2D. A rank-generic version would start with random
search and the jump-flood schedule, which extend to neighbors at ±step on every
axis; checkerboard and scanline would stay 2D-only.

## Spaces

`candidate_space` requires a `candidate_t` with `==`, and pure members
`contains(query, candidate)`, `propagate(candidate, neighbor, query)`,
`perturb(candidate, query, radius, random)`, `random(query, random)` and
`max_radius()`. The search skips candidates that `contains` rejects instead of
clamping them, so it never favors the border. `rescalable_space` adds
`rescale(candidate, coarse_query, fine_query, scale)` for `resample_field`.

`translation_space<TValidity>` uses `source_match{position, source}`:

- A candidate is valid when its whole square patch of `patch_radius` lies in
  the source, `source < source_count`, the validity predicate accepts it and
  the exclusion rule does not reject it. All sources share one extent, which
  must be larger than one patch.
- `mask_valid{masks}` accepts centers selected by a per-source mask table.
  Erode the mask first to require valid pixels under the whole patch.
- `exclude_radius >= 0` rejects candidates in `exclude_source` within that
  Chebyshev distance of the query, for self-similarity search.
- Propagation keeps the neighbor's offset. Random search keeps the offset
  scale and, with several sources, draws the source uniformly, which also
  tests the same position in other aligned sources.

## Costs

`patch_cost` is `cost(query, candidate, bound) -> float`. Lower is better. The
cost may stop once it reaches `bound` and return any value not below it.

`ssd_cost` sums squared channel differences over a square patch:

- The target and sources are readable views of `float`, an arithmetic type or
  a `math::vector`, including lazy IANE expressions, so exposure mapping can be
  applied while the cost is evaluated. Narrow pixel types such as 8-bit
  vectors reduce memory traffic, which dominates on CUDA.
- `view_set<TView, capacity>` is a fixed-capacity table passed by value to
  kernels, so it needs no device allocation.
- Target pixels outside the target are clamped. Interior queries take a path
  without clamping. Optional per-pixel target weights scale each difference.
- The bound is checked after every patch row.

## Fields

`nearest<TCandidate, k>` keeps up to k distinct candidates in ascending cost.
`empty_cost` (`FLT_MAX`) marks an empty slot. Callers own fields, so the same
field can be kept between runs and pyramid levels.

- `initialize(space, cost, queries, field, seed, policy)` fills selected
  entries with random valid candidates. A slot stays empty when eight draws
  per slot find no valid candidate.
- `rescore(space, cost, queries, field, seed, policy)` re-evaluates stored
  candidates, drops invalid and duplicate ones and refills empty slots. Use it
  after writing a field by hand or after `resample_field`.
- `resample_field(fine_space, coarse, fine, policy)` maps every fine query to
  its coarse parent and rescales the parent's candidates. Invalid candidates
  are dropped. The stored costs are still the coarse ones.

## Search

`patch_match(space, cost, options)` is prepared and run with
`(queries, field)`. Queries are `all_queries{extent}` or a readable 2D view
whose values convert to bool. Unselected entries are left unchanged.

Each run optionally re-scores the stored candidates (`rescore`, on by
default), then performs `iterations` iterations. An iteration propagates from
the neighbors the schedule allows and samples around a stored candidate at
radii `max_radius * alpha^i` down to one pixel. For a fixed cost, stored costs
never increase within a run.

| `schedule` | Backends | Behavior |
| --- | --- | --- |
| `automatic` | CPU, CUDA | `scanline` on CPU, `jump_flood` on CUDA. Default. |
| `jump_flood` | CPU, CUDA | Neighbors at power-of-two distances from `jump_start` down to one, reading the previous field. Random search in the last step. Needs a second field in the context scratch. |
| `checkerboard` | CPU, CUDA | Red then black queries, each reading its four direct neighbors in place. Candidates travel about one pixel per pass, so use it to refine a good initialization. |
| `scanline` | CPU | Alternating forward and reverse sweeps within stripes of `scanline_rows` rows. Stripes do not propagate across their borders within an iteration. |

Random numbers come from `math::random_stream`, keyed by the seed, query,
iteration and pass. Results do not depend on thread count, grain size or
launch shape. CPU and CUDA give the same candidates for the same schedule up
to floating-point evaluation of the cost; the tests observe identical matches
and cost differences below 1e-6. `scanline_rows` changes results.

Applications that own all memory can skip `execution_context`: call
`patch_match(...).prepare(queries, field, policy)`, which validates options and
allocates nothing, then `state.run(queries, field, scratch, policy)` with an
`iane::scratch_space<policy>` over at least `state.scratch_bytes()` bytes of their
own memory. Preparing is cheap, so a state can be prepared for each search. A state counts its
iterations, and the scanline sweep direction alternates with them, so set
`search_options::first_iteration` to the number of iterations already run when
each run uses a newly prepared state. Otherwise every run sweeps forward only and
candidates never propagate up or to the left.

The space, cost, queries and field must stay valid through completion. The
field must not alias storage read by the cost. Submit to a context from one
host thread at a time. CPU returns after completion; CUDA queues work on the
context stream. Invalid extents, options, CPU policies and `scanline` on CUDA
throw `std::invalid_argument`.

## Voting

- `clear_votes(votes, policy)` empties an accumulator.
- `gather_votes(field, sources, votes, options, policy, weights)` takes a
  field over the target grid. Every target pixel adds the source pixels that
  the best candidates of all queries whose patch covers it place there. Each
  cell is written once, so the result is deterministic. Source reads outside a
  source are clamped.
- `scatter_votes(field, source, votes, options, policy, weights)` takes a
  field over a source grid whose candidates point into the target, as used for
  completeness. Patches are added with atomic float additions, so the last bits
  depend on scheduling. Patch pixels outside the target are dropped.
- `resolve_votes(votes, output, policy)` writes `sum / weight`. Pixels without
  votes keep their previous output value, so callers can prefill a fallback.

Votes are uniform or weighted by `exp(-cost / sigma)`, multiplied by optional
per-query weights. Empty entries do not vote. Sums are kept between calls, so
coherence and completeness votes can be combined before resolving. The vote
radius may not exceed the search patch radius for exact source reads.

## Performance

`benchmarks/patch_match.cu` searches a 1024 x 768 smooth-noise image shifted
by (13, -7), five iterations from random initialization, Release build,
GTX 1080 Ti and a 12-thread CPU:

| Schedule | Radius | k | CPU 12 workers | CUDA | Exact matches |
| --- | --- | --- | --- | --- | --- |
| `scanline` | 2 | 1 | 85 ms | — | 100 % |
| `jump_flood` | 2 | 1 | 279 ms | 40 ms | 100 % |
| `checkerboard` | 2 | 1 | 164 ms | 36 ms | 1 % |
| `jump_flood` | 3 | 4 | 2269 ms | 582 ms | 100 % |

These are single measurements. Random source reads dominate CUDA time.
Compiling with `-Xptxas -dlcm=ca`, which caches global loads in L1 on Pascal,
made the example search about 25 % faster.

See [the patch_reconstruct example](../examples/patch_reconstruct/README.md).
