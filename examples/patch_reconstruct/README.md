# patch_reconstruct

Build status: the `patch_reconstruct` target is included when
`IANE_BUILD_EXAMPLES=ON`. It supports CPU builds and CUDA builds.

Rebuild a target image from square patches of a source image. The program
finds, for every target patch, the most similar source patch with PatchMatch
and averages the overlapping matched patches into the output. A good
reconstruction shows that suitable source patches were found. Differences
reveal content that the source does not contain.

```sh
patch_reconstruct --help
patch_reconstruct target.jpg reconstruction.png --source source.jpg \
  --patch-radius 3 --iterations 5 --schedule jump_flood --backend cuda
```

| Option | Meaning |
| --- | --- |
| `--source` | Image that provides the patches. It must be larger than one patch. |
| `--patch-radius` | Half size of the square patch, 3 gives 7 x 7 patches. |
| `--iterations` | PatchMatch iterations after random initialization. |
| `--schedule` | `automatic`, `jump_flood`, `checkerboard`, or `scanline` (CPU only). |
| `--seed` | Key of the random sequence. Equal seeds give equal results on one backend. |
| `--threads` | CPU workers, 0 for all hardware threads. CUDA ignores it. |

Options can also be read from a JSON file with `--config`. Explicit
command-line values override the file. Images are decoded to RGB with values
in [0, 1]. The search compares all three channels with a sum of squared
differences. The output is rounded to 8 bits and its extension selects PNG,
JPEG, BMP or TGA. The program prints `reconstruction_rmse`, the
root-mean-square difference between the reconstruction and the target over all
channels.

## IANE usage

`iane::run_prepared_on` stages both images on the selected backend. The
preparation allocates the field and the vote accumulator on that backend and
prepares the search in an execution context. Each measured invocation
initializes the field randomly, runs the search, gathers coherence votes and
resolves them into the output. See [PatchMatch](../../docs/patch_match.md).

## Timing

| Field | Measurement |
| --- | --- |
| `setup_ms`, `upload_ms` | CUDA stream and image allocation, and upload of both images. |
| `prepare_ms` | Field, accumulator and search preparation. |
| `compute_ms` | Initialization, search and voting through completion, without warm-up runs. |
| `download_ms` | Download of the reconstruction. |

Decoding, conversion to float, the RMSE and writing are outside the timings.
