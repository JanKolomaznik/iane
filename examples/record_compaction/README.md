# Record compaction

Build status: the `record_compaction` target is included when
`IANE_BUILD_EXAMPLES=ON`. It supports CPU builds and CUDA builds.

```sh
record_compaction --help
record_compaction --input image.png --output points.csv --threshold 180 --capacity 1000 --backend cpu
```

The input image is decoded as 8-bit grayscale. The program selects pixels at
or above the threshold and writes their integer coordinates to CSV in row
order, with x changing fastest. It prints the full `selected` count and the
number `written`. Capacity zero gives a count and a CSV header. An omitted
capacity allows one record per pixel. Options can also be provided in a JSON
file through `--config`. Explicit command-line options override JSON values.

`prepare_ms` includes scratch reservation and output initialization.
`compute_ms` reports min, median, and max through completion and excludes
warm-up runs. For CUDA, allocation and transfers are reported as `setup_ms`,
`upload_ms`, and `download_ms`. The shared runner downloads one buffer
containing the count and the reserved record slots. Image decoding and CSV
writing occur outside the timings.
