# Vulkan images and transfers

Enable `IANE_ENABLE_VULKAN` and link `iane_vulkan`. Include
`<iane/vulkan.hpp>` for the whole backend, or the individual headers listed in
[Header layout](#header-layout). `<iane/resource/vulkan.hpp>` remains as a
compatibility header. Supply an existing physical device, logical device
and queue from the specified queue family. The queue must support transfer
commands.

```cpp
iane::vulkan_context context{physical_device, device, queue, queue_family};
iane::vulkan_buffer_image<float, 2> buffer(context, iane::math::size2_t{640, 480});
iane::vulkan_image<float, 2> texture(context, iane::math::size2_t{640, 480});
iane::copy(input.const_view(), buffer.view()).wait();
iane::copy(input.const_view(), texture.view()).wait();
iane::copy(texture.const_view(), output.view()).wait();
```

Copies require matching element types and extents. Host views can be strided.
Vulkan buffer views represent a packed region starting at a four-byte-aligned
offset. Borrowed images represent mip zero, array layer zero, and the color
aspect of a single-sample image. Supported texels are 8-, 16- and 32-bit
integers and 32-bit floats with one, two or four channels. Multichannel texels
use `iane::math::vector<T, 2>` or `iane::math::vector<T, 4>` and map to the
corresponding `R`, `RG` or `RGBA` format with `UINT`, `SINT` or `SFLOAT`
numeric type. Copies only depend on the texel size, so a borrowed image can
use another format with the same texel size, such as `R8G8B8A8_UNORM` for
`vector<std::uint8_t, 4>`. Images use `VK_IMAGE_LAYOUT_GENERAL` at the public
interface. Owned images start in that layout with undefined contents and
include sampled usage by default. Create a renderer-specific `VkImageView`
separately from the IANE transfer view.

Keep the context and its handles alive for all owners and views. Keep borrowed
resources alive throughout each copy and bind their memory before use. Borrowed
resources need the corresponding transfer usage flags and must be available to
the supplied queue family. For buffers, reserve four-byte-rounded storage for
each view, including its padding. Synchronize external access to the queue and
resources before calling IANE. Copies allocate temporary host-visible staging
storage and wait for completion before returning. For use on a different queue,
the renderer must arrange synchronization and any queue-family ownership
transfer. Owner destruction requires all external uses to have completed.

## Owner options

Owned images and buffers accept creation options. Usage flags are added to the
transfer usage IANE needs. Queue families let a renderer use the resource from
several queue families without ownership transfers.

```cpp
const std::array<std::uint32_t, 2> families{transfer_family, compute_family};
iane::vulkan_image<float, 3> atlas(context, iane::math::size3_t{512, 512, 256},
	iane::vulkan_image_options{.usage = VK_IMAGE_USAGE_SAMPLED_BIT, .queue_families = families});
iane::vulkan_image<iane::math::vector<float, 4>, 1> table(context, 256);
```

With two or more distinct families the resource uses
`VK_SHARING_MODE_CONCURRENT`. Duplicate entries are ignored, and a list that
names one family uses exclusive sharing. A nonempty list must include the
context's queue family, because IANE submits the initial layout transition and
copies there. The span is read only during construction.

Owners are movable but not copyable, so a renderer can keep them in
`std::optional` and replace them when a size changes. Moving keeps views of the
resource valid. Assigning a new owner releases the old resource, so the GPU must
have finished using it.

`iane::find_vulkan_memory_type` returns the first memory type allowed by a
`VkMemoryRequirements::memoryTypeBits` mask that has all requested property
flags. It throws `std::runtime_error` when none matches. Renderers can use it
for attachments and other resources IANE does not own.

## Host-visible buffers

Buffer images use device-local memory by default. Set
`vulkan_buffer_options::memory` to `vulkan_memory::host_visible` for small
buffers that the CPU writes every frame or reads back, such as uniform inputs,
page tables and render output. The buffer then lives in host-visible, coherent
memory that stays mapped for the owner's lifetime, and `host_view()` borrows it
as an ordinary packed host view.

```cpp
iane::vulkan_buffer_image<std::uint32_t, 1> pages(context, page_count, iane::vulkan_buffer_options{
	.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .memory = iane::vulkan_memory::host_visible});
iane::copy(page_table.const_view(), pages.host_view()).wait();
// Record and submit the dispatch that reads pages and writes output.
iane::copy(output.const_host_view(), pixels.view()).wait();
```

The host view needs no flush or unmap. Host writes made before a queue
submission are visible to its commands. The caller must not write a region
that pending commands still access. To read data written by the GPU, record a
barrier to `VK_PIPELINE_STAGE_HOST_BIT` and `VK_ACCESS_HOST_READ_BIT` after the
writes and wait for the submission's fence before reading the host view.
`host_view()` throws `std::logic_error` for a device-local buffer. GPU access
to host-visible memory can be slower than to device-local memory, so keep
large data such as volumes device-local and upload it with `copy` or
`vulkan_upload_batch`. The `view()` transfer view and `copy` work with both
memory kinds.

## Image regions

`vulkan_image_view::subview(corner, size)` selects a box of a Vulkan image.
Copies and batched uploads then write or read only that box. The corner is
relative to the view and the box must lie inside it. A borrowed image view can
also be created with an origin when the renderer already knows the region:

```cpp
auto slot = atlas.view().subview(iane::math::vec3i{64, 0, 32}, brick.dimensions());
iane::copy(brick.const_view(), slot).wait();
```

## Batched uploads

`iane::vulkan_upload_batch` keeps one persistent host-visible staging buffer and
records many uploads into a command buffer supplied by the renderer. Use it for
streaming, where allocating staging memory and waiting for each copy would
dominate the transfer time.

```cpp
iane::vulkan_upload_batch batch(context, 64 * 1024 * 1024);
std::vector<iane::host_image_view<float, 3>> staging;
for (const auto& request : requests) {
	staging.push_back(batch.add(atlas.view().subview(request.corner, request.size)));
}
iane::for_each_position(iane::index_view<1>(int(requests.size())), [&](int, int aItem) {
	fill_brick(requests[aItem], staging[aItem]);
}, policy).wait();
batch.record(command_buffer);
// Submit command_buffer, wait for its completion, then reuse the batch.
batch.clear();
```

`add` reserves a packed region of the staging buffer for one destination view
and returns a writable host view of that region. Fill it with `iane::copy` or
any other CPU code. The views of different entries are disjoint, so they can be
filled concurrently. `stage(source, destination)` adds an entry and copies a
matching strided host view into it. Each entry starts at a 16-byte-aligned
staging offset. Buffer entries include the padding to four bytes, which `add`
zeroes. `fits(destination)` tells whether another entry fits and `add` throws
`std::length_error` when it does not. Destinations must belong to the batch's
logical device. Empty destinations add no entry and return an empty view.

`record` emits one copy command for each run of consecutive entries with the
same destination and no barriers. The caller orders the copies with earlier and
later use of the destinations, for example with a barrier from transfer writes
to shader reads, and keeps the batch, its host views and the destinations alive
until the command buffer completes. Recording does not change the batch, so a
batch can be recorded again. `clear` forgets all entries and invalidates their
host views. Call it only after the GPU has finished reading the staging buffer.
`submit` is a convenience for code without its own command buffer. It records
the copies between full memory barriers on the context queue, waits for
completion and clears the batch.

Calls on one batch must not overlap, except for filling the host views returned
by `add`. Complete those writes before `record` or `submit`. The staging memory
is host-coherent, so no flush is needed.

## Header layout

Generic IANE headers never include Vulkan. The backend follows the directory
structure of the rest of the library:

| Header | Contents |
| --- | --- |
| `resource/vulkan/context.hpp` | `vulkan_context` |
| `resource/vulkan/format.hpp` | Formats of scalar and `math::vector` texels |
| `resource/vulkan/memory.hpp` | `find_vulkan_memory_type` and resource ownership |
| `resource/vulkan/buffer_image.hpp` | `vulkan_buffer_image`, `vulkan_buffer_options`, `vulkan_memory` |
| `resource/vulkan/image.hpp` | `vulkan_image`, `vulkan_image_options` |
| `view/vulkan_image_view.hpp` | `vulkan_buffer_view`, `vulkan_image_view` |
| `execution/vulkan/submission.hpp` | One-shot submissions and barriers |
| `execution/vulkan/transfer.hpp` | Staging helpers shared by copies and batches |
| `execution/vulkan/upload_batch.hpp` | `vulkan_upload_batch` |
| `algorithms/vulkan/copy.hpp` | `copy` between host and Vulkan views |

Vulkan views model `concepts::VulkanView`. They are not part of
`concepts::AnyView` yet, so generic algorithms such as `for_each` reject them at
overload resolution instead of failing inside the CPU implementation.
`<iane/execution/backend.hpp>` maps view tags to `cpu_backend`, `cuda_backend`
and `vulkan_backend`, and `backend_traits` gives each backend its policy and
completion types. Vulkan compute algorithms will add a `backend_traits`
specialization, `vulkan_policy` and `vulkan_execution` under
`execution/vulkan/`, and their overloads under `algorithms/vulkan/`.
