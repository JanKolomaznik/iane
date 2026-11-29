# Vulkan images and transfers

Enable `IANE_ENABLE_VULKAN` and link `iane_vulkan`. Include
`<iane/resource/vulkan.hpp>`. Supply an existing physical device, logical device
and graphics queue from the specified queue family.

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
aspect of a single-sample image. Supported texels are single-channel 8-, 16-,
and 32-bit integers and 32-bit floats. Images use `VK_IMAGE_LAYOUT_GENERAL`
at the public interface. Owned images start in that layout with undefined
contents and include sampled usage by default. Create a renderer-specific
`VkImageView` separately from the IANE transfer view.

Keep the context and its handles alive for all owners and views. Keep borrowed
resources alive throughout each copy and bind their memory before use. Borrowed
resources need the corresponding transfer usage flags and must be available to
the supplied queue family. For buffers, reserve four-byte-rounded storage for
each view, including its padding. Synchronize external access to the queue and
resources before calling IANE. Copies allocate temporary host-visible staging
storage and wait for completion before returning. For use on a different queue,
the renderer must arrange synchronization and any queue-family ownership
transfer. Owner destruction requires all external uses to have completed.
