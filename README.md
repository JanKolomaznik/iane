# ![IANE — Image Algebra for N-dimensional Evaluation](docs/iane-banner.svg)

## API documentation

Generate the HTML reference with Doxygen 1.15 or newer and Graphviz (`dot` on PATH).

```sh
(cd docs && doxygen Doxyfile)
```

Open `docs/documentation/html/index.html`. The **Topics** section includes the
IANE concepts and their requirements. The reference also includes SVG
graphs for classes, header dependencies and directories.

## Guides

- [Procedural views](docs/procedural_views.md)
- [Bordered subviews](docs/bordered_subview.md)
- [Stable record compaction](docs/record_compaction_design.md)
- [CUDA texture images](docs/cuda_texture_images.md)
- [Vulkan images and transfers](docs/vulkan_images.md)
- [Prepared algorithms and shared scratch](docs/prepared_algorithms.md)
- [Scan and reduce](docs/scan_reduce_design.md)
- [Integral images](docs/integral_images.md)
- [Predicate checks](docs/any_of.md)
- [PatchMatch correspondence search](docs/patch_match.md)

## Deconvolution examples

- [Wiener filtering](examples/wiener/README.md)
- [Richardson–Lucy deconvolution](examples/rl_deconvolution/README.md)
