# Execution policy benchmark

The benchmark applies a 48-round integer mixing function to every pixel in a
4096 × 2048 image. It runs the same transform sequentially, with two CPU
threads, with four CPU threads, and on CUDA when a device is available.
It checks each result against the serial output.

```cpp
iane::transform(src, dst, mix).wait();
iane::transform(src, dst, mix, iane::cpu_policy{.threads = 4, .grain_size = 4096}).wait();
iane::transform(d_src, d_dst, mix, iane::cuda_policy{.stream = stream}).wait();
```

Each policy produces the same output. CPU execution completes before return.
CUDA queues work on the supplied stream, which must stay alive until work
completes. The CPU policy groups consecutive coordinates in batches of at most
`grain_size` pixels and uses at most `threads` workers, including the calling
thread. It assigns contiguous groups of batches to workers and creates
temporary C++20 threads per call with the policies above. A [reusable CPU
executor](../docs/cpu_executor.md) can also supply the background threads.
Parallel callbacks may run in any order
and must synchronize access to shared state. Each worker receives its own
callable copy.

Build and run the standalone executable in Release mode.

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DIANE_BUILD_BENCHMARKS=ON
cmake --build build-bench --target execution_policy_benchmark
./build-bench/benchmarks/execution_policy_benchmark
```

Add `-DIANE_ENABLE_CUDA=OFF` to build the same executable for CPU only.
Each configuration uses one warm-up and three measured runs. The
`compute_ms` statistics include CPU thread creation and joining or CUDA
launch and completion. CUDA setup and transfers are reported separately.
Input initialization and output comparison are outside the timings.

## Convolution benchmark

`convolution_benchmark` applies the same asymmetric 9 × 9 kernel to a
2560 × 1920 image. It runs serial CPU, CPU with four and eight workers,
CUDA with a linear input, and CUDA with a texture input. Each variant
checks every output pixel against the serial result. The CUDA variants use
the same kernel coefficients, border mode, output layout and launch code.
Texture allocation, texture upload and output download are outside the
compute timing. The benchmark reports them separately.

Build with `-DIANE_BUILD_BENCHMARKS=ON` and run
`./build-bench/benchmarks/convolution_benchmark`.

## Repeated voxel traversal benchmark

`voxel_traversal_benchmark` increments every voxel of a host block on each
`for_each` call. It measures 500 consecutive synchronous passes on a 32³
block and a 62³ block. Each size runs serially, with per-call threads, and
with a reusable executor. Both parallel modes use four workers including
the caller and all modes use a grain size of 1024. The same pool serves
both block sizes.

`compute_ms` reports minimum, median and maximum wall-clock time per batch
of 500 passes across five samples. A warm-up batch precedes the samples.
Timing includes traversal, scheduling, completion and thread creation for
the per-call mode. `pool_setup_ms` reports executor construction separately.
Block allocation, zeroing and the final per-voxel count check are outside
the timing.

This standalone CPU benchmark builds with or without CUDA enabled.

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DIANE_ENABLE_CUDA=OFF -DIANE_BUILD_BENCHMARKS=ON
cmake --build build-bench --target voxel_traversal_benchmark
./build-bench/benchmarks/voxel_traversal_benchmark
```

## PatchMatch benchmark

`patch_match_benchmark` searches a 1024 × 768 smooth-noise image against a
copy shifted by (13, −7). Every sample initializes the field randomly and runs
five iterations. It covers the `jump_flood`, `checkerboard` and `scanline`
schedules, patch radii 2 and 3, and k = 1 and 4. CPU runs use all hardware
threads through a reusable executor with one measured run. CUDA uses one
warm-up and three measured runs and skips `scanline`. Each configuration
prints `exact_fraction`, the share of interior queries whose best candidate is
the exact shift. Field download and the check are outside the timings.

Build with `-DIANE_BUILD_BENCHMARKS=ON` and run
`./build-bench/benchmarks/patch_match_benchmark`.
