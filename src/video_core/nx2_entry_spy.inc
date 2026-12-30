// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included by vulkan_wrapper.cpp, diagnosis form only: EntryCheck's own eyes. The device's function pointers are led through
// here, so no host image or buffer is made, and no command names one, without being seen, whoever does it.

namespace {
DeviceDispatch real; // the driver's
template <class T>
u64 Id(T handle) {
    return reinterpret_cast<u64>(handle);
}
using namespace VideoCommon;

VKAPI_ATTR VkResult VKAPI_CALL CreateImage(VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* host, VkImage* image) {
    const VkResult result = real.vkCreateImage(device, info, host, image);
    if (result == VK_SUCCESS) { // (texels: enough to tell a large one)
        EntryCheck::Made(Id(*image), true, u64{info->extent.width} * info->extent.height * info->extent.depth * info->arrayLayers);
    }
    return result;
}
VKAPI_ATTR void VKAPI_CALL DestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* host) {
    EntryCheck::Freed(Id(image)); // (first: the driver can give the handle out again at once)
    real.vkDestroyImage(device, image, host);
}
VKAPI_ATTR VkResult VKAPI_CALL CreateBuffer(VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* host, VkBuffer* buffer) {
    const VkResult result = real.vkCreateBuffer(device, info, host, buffer);
    if (result == VK_SUCCESS) {
        EntryCheck::Made(Id(*buffer), false, info->size);
    }
    return result;
}
VKAPI_ATTR void VKAPI_CALL DestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* host) {
    EntryCheck::Freed(Id(buffer));
    real.vkDestroyBuffer(device, buffer, host);
}

VKAPI_ATTR void VKAPI_CALL CopyBuffer(VkCommandBuffer cmd, VkBuffer from, VkBuffer to, u32 count, const VkBufferCopy* parts) {
    EntryCheck::Touched(Id(from), "copy");
    EntryCheck::Touched(Id(to), "copy");
    for (u32 i = 0; i < count; ++i) {
        EntryCheck::CopiedOut(Id(from), Id(to), parts[i].srcOffset, parts[i].size);
    }
    real.vkCmdCopyBuffer(cmd, from, to, count, parts);
}
VKAPI_ATTR void VKAPI_CALL CopyImage(VkCommandBuffer cmd, VkImage from, VkImageLayout a, VkImage to, VkImageLayout b, u32 count, const VkImageCopy* parts) {
    EntryCheck::Touched(Id(from), "copy");
    EntryCheck::Touched(Id(to), "copy");
    real.vkCmdCopyImage(cmd, from, a, to, b, count, parts);
}
VKAPI_ATTR void VKAPI_CALL CopyBufferToImage(VkCommandBuffer cmd, VkBuffer from, VkImage to, VkImageLayout layout, u32 count, const VkBufferImageCopy* parts) {
    EntryCheck::Touched(Id(from), "copy");
    EntryCheck::Touched(Id(to), "copy");
    real.vkCmdCopyBufferToImage(cmd, from, to, layout, count, parts);
}
VKAPI_ATTR void VKAPI_CALL CopyImageToBuffer(VkCommandBuffer cmd, VkImage from, VkImageLayout layout, VkBuffer to, u32 count, const VkBufferImageCopy* parts) {
    EntryCheck::Touched(Id(from), "copy");
    EntryCheck::Touched(Id(to), "copy");
    EntryCheck::CopiedOut(Id(from), Id(to), 0, 0);
    real.vkCmdCopyImageToBuffer(cmd, from, layout, to, count, parts);
}
VKAPI_ATTR void VKAPI_CALL BlitImage(VkCommandBuffer cmd, VkImage from, VkImageLayout a, VkImage to, VkImageLayout b, u32 count, const VkImageBlit* parts, VkFilter filter) {
    EntryCheck::Touched(Id(from), "blit");
    EntryCheck::Touched(Id(to), "blit");
    real.vkCmdBlitImage(cmd, from, a, to, b, count, parts, filter);
}
VKAPI_ATTR void VKAPI_CALL ResolveImage(VkCommandBuffer cmd, VkImage from, VkImageLayout a, VkImage to, VkImageLayout b, u32 count, const VkImageResolve* parts) {
    EntryCheck::Touched(Id(from), "resolve");
    EntryCheck::Touched(Id(to), "resolve");
    real.vkCmdResolveImage(cmd, from, a, to, b, count, parts);
}
VKAPI_ATTR void VKAPI_CALL FillBuffer(VkCommandBuffer cmd, VkBuffer to, VkDeviceSize offset, VkDeviceSize size, u32 data) {
    EntryCheck::Touched(Id(to), "fill");
    real.vkCmdFillBuffer(cmd, to, offset, size, data);
}
VKAPI_ATTR void VKAPI_CALL ClearColorImage(VkCommandBuffer cmd, VkImage image, VkImageLayout layout, const VkClearColorValue* value, u32 count, const VkImageSubresourceRange* parts) {
    EntryCheck::Touched(Id(image), "clear");
    real.vkCmdClearColorImage(cmd, image, layout, value, count, parts);
}
VKAPI_ATTR void VKAPI_CALL ClearDepthStencilImage(VkCommandBuffer cmd, VkImage image, VkImageLayout layout, const VkClearDepthStencilValue* value, u32 count, const VkImageSubresourceRange* parts) {
    EntryCheck::Touched(Id(image), "clear");
    real.vkCmdClearDepthStencilImage(cmd, image, layout, value, count, parts);
}
VKAPI_ATTR void VKAPI_CALL BindVertexBuffers(VkCommandBuffer cmd, u32 first, u32 count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    std::for_each_n(buffers, count, [](VkBuffer buffer) { EntryCheck::Touched(Id(buffer), "vertices"); });
    real.vkCmdBindVertexBuffers(cmd, first, count, buffers, offsets);
}
VKAPI_ATTR void VKAPI_CALL BindVertexBuffers2(VkCommandBuffer cmd, u32 first, u32 count, const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* sizes, const VkDeviceSize* strides) {
    std::for_each_n(buffers, count, [](VkBuffer buffer) { EntryCheck::Touched(Id(buffer), "vertices"); });
    real.vkCmdBindVertexBuffers2EXT(cmd, first, count, buffers, offsets, sizes, strides);
}
VKAPI_ATTR void VKAPI_CALL BindIndexBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    EntryCheck::Touched(Id(buffer), "indices");
    real.vkCmdBindIndexBuffer(cmd, buffer, offset, type);
}
// An image that compute passes fill, or a render pass, is named by no command of its own, but by its barriers.
VKAPI_ATTR void VKAPI_CALL PipelineBarrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkPipelineStageFlags to, VkDependencyFlags flags, u32 memories, const VkMemoryBarrier* memory,
                                           u32 buffers, const VkBufferMemoryBarrier* buffer, u32 images, const VkImageMemoryBarrier* image) {
    std::for_each_n(buffer, buffers, [](const auto& one) { EntryCheck::Touched(Id(one.buffer), "barrier"); });
    std::for_each_n(image, images, [](const auto& one) { EntryCheck::Touched(Id(one.image), "barrier"); });
    real.vkCmdPipelineBarrier(cmd, from, to, flags, memories, memory, buffers, buffer, images, image);
}
VKAPI_ATTR void VKAPI_CALL PipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo* info) {
    std::for_each_n(info->pBufferMemoryBarriers, info->bufferMemoryBarrierCount, [](const auto& one) { EntryCheck::Touched(Id(one.buffer), "barrier"); });
    std::for_each_n(info->pImageMemoryBarriers, info->imageMemoryBarrierCount, [](const auto& one) { EntryCheck::Touched(Id(one.image), "barrier"); });
    real.vkCmdPipelineBarrier2(cmd, info);
}

// What the chip reads of a draw itself: its parameters, their number, whether it draws at all, what transform feedback wrote.
VKAPI_ATTR void VKAPI_CALL DrawIndirect(VkCommandBuffer cmd, VkBuffer from, VkDeviceSize offset, u32 count, u32 stride) {
    EntryCheck::Touched(Id(from), "indirect");
    real.vkCmdDrawIndirect(cmd, from, offset, count, stride);
}
VKAPI_ATTR void VKAPI_CALL DrawIndexedIndirect(VkCommandBuffer cmd, VkBuffer from, VkDeviceSize offset, u32 count, u32 stride) {
    EntryCheck::Touched(Id(from), "indirect");
    real.vkCmdDrawIndexedIndirect(cmd, from, offset, count, stride);
}
VKAPI_ATTR void VKAPI_CALL DrawMeshTasksIndirect(VkCommandBuffer cmd, VkBuffer from, VkDeviceSize offset, u32 count, u32 stride) {
    EntryCheck::Touched(Id(from), "indirect");
    real.vkCmdDrawMeshTasksIndirectEXT(cmd, from, offset, count, stride);
}
VKAPI_ATTR void VKAPI_CALL DrawIndirectCount(VkCommandBuffer cmd, VkBuffer from, VkDeviceSize offset, VkBuffer number, VkDeviceSize at, u32 most, u32 stride) {
    EntryCheck::Touched(Id(from), "indirect");
    EntryCheck::Touched(Id(number), "indirect");
    real.vkCmdDrawIndirectCount(cmd, from, offset, number, at, most, stride);
}
VKAPI_ATTR void VKAPI_CALL DrawIndexedIndirectCount(VkCommandBuffer cmd, VkBuffer from, VkDeviceSize offset, VkBuffer number, VkDeviceSize at, u32 most, u32 stride) {
    EntryCheck::Touched(Id(from), "indirect");
    EntryCheck::Touched(Id(number), "indirect");
    real.vkCmdDrawIndexedIndirectCount(cmd, from, offset, number, at, most, stride);
}
VKAPI_ATTR void VKAPI_CALL DrawIndirectByteCount(VkCommandBuffer cmd, u32 instances, u32 first, VkBuffer number, VkDeviceSize at, u32 offset, u32 stride) {
    EntryCheck::Touched(Id(number), "indirect");
    real.vkCmdDrawIndirectByteCountEXT(cmd, instances, first, number, at, offset, stride);
}
VKAPI_ATTR void VKAPI_CALL DispatchIndirect(VkCommandBuffer cmd, VkBuffer from, VkDeviceSize offset) {
    EntryCheck::Touched(Id(from), "indirect");
    real.vkCmdDispatchIndirect(cmd, from, offset);
}
VKAPI_ATTR void VKAPI_CALL BeginConditionalRendering(VkCommandBuffer cmd, const VkConditionalRenderingBeginInfoEXT* info) {
    EntryCheck::Touched(Id(info->buffer), "condition");
    real.vkCmdBeginConditionalRenderingEXT(cmd, info);
}
VKAPI_ATTR void VKAPI_CALL BindTransformFeedbackBuffers(VkCommandBuffer cmd, u32 first, u32 count, const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* sizes) {
    std::for_each_n(buffers, count, [](VkBuffer buffer) { EntryCheck::Touched(Id(buffer), "feedback"); });
    real.vkCmdBindTransformFeedbackBuffersEXT(cmd, first, count, buffers, offsets, sizes);
}
VKAPI_ATTR void VKAPI_CALL BeginTransformFeedback(VkCommandBuffer cmd, u32 first, u32 count, const VkBuffer* counters, const VkDeviceSize* offsets) {
    if (counters) std::for_each_n(counters, count, [](VkBuffer buffer) { EntryCheck::Touched(Id(buffer), "feedback"); });
    real.vkCmdBeginTransformFeedbackEXT(cmd, first, count, counters, offsets);
}
VKAPI_ATTR void VKAPI_CALL EndTransformFeedback(VkCommandBuffer cmd, u32 first, u32 count, const VkBuffer* counters, const VkDeviceSize* offsets) {
    if (counters) std::for_each_n(counters, count, [](VkBuffer buffer) { EntryCheck::Touched(Id(buffer), "feedback"); });
    real.vkCmdEndTransformFeedbackEXT(cmd, first, count, counters, offsets);
}
VKAPI_ATTR void VKAPI_CALL CopyQueryPoolResults(VkCommandBuffer cmd, VkQueryPool pool, u32 first, u32 count, VkBuffer to, VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags) {
    EntryCheck::Touched(Id(to), "query");
    real.vkCmdCopyQueryPoolResults(cmd, pool, first, count, to, offset, stride, flags);
}

void Spy(DeviceDispatch& dld) {
    // The test clears its synthetic handles and counts. Run once before the first real one.
    [[maybe_unused]] static const bool checked = (EntryCheck::SelfTest(), true);
    real = dld;
    const auto lead = [](auto& function, auto through) {
        if (function) function = through;
    };
    lead(dld.vkCreateImage, CreateImage);
    lead(dld.vkDestroyImage, DestroyImage);
    lead(dld.vkCreateBuffer, CreateBuffer);
    lead(dld.vkDestroyBuffer, DestroyBuffer);
    lead(dld.vkCmdCopyBuffer, CopyBuffer);
    lead(dld.vkCmdCopyImage, CopyImage);
    lead(dld.vkCmdCopyBufferToImage, CopyBufferToImage);
    lead(dld.vkCmdCopyImageToBuffer, CopyImageToBuffer);
    lead(dld.vkCmdBlitImage, BlitImage);
    lead(dld.vkCmdResolveImage, ResolveImage);
    lead(dld.vkCmdFillBuffer, FillBuffer);
    lead(dld.vkCmdClearColorImage, ClearColorImage);
    lead(dld.vkCmdClearDepthStencilImage, ClearDepthStencilImage);
    lead(dld.vkCmdBindVertexBuffers, BindVertexBuffers);
    lead(dld.vkCmdBindVertexBuffers2EXT, BindVertexBuffers2);
    lead(dld.vkCmdBindIndexBuffer, BindIndexBuffer);
    lead(dld.vkCmdPipelineBarrier, PipelineBarrier);
    lead(dld.vkCmdPipelineBarrier2, PipelineBarrier2);
    lead(dld.vkCmdDrawIndirect, DrawIndirect);
    lead(dld.vkCmdDrawIndexedIndirect, DrawIndexedIndirect);
    lead(dld.vkCmdDrawMeshTasksIndirectEXT, DrawMeshTasksIndirect);
    lead(dld.vkCmdDrawIndirectCount, DrawIndirectCount);
    lead(dld.vkCmdDrawIndexedIndirectCount, DrawIndexedIndirectCount);
    lead(dld.vkCmdDrawIndirectByteCountEXT, DrawIndirectByteCount);
    lead(dld.vkCmdDispatchIndirect, DispatchIndirect);
    lead(dld.vkCmdBeginConditionalRenderingEXT, BeginConditionalRendering);
    lead(dld.vkCmdBindTransformFeedbackBuffersEXT, BindTransformFeedbackBuffers);
    lead(dld.vkCmdBeginTransformFeedbackEXT, BeginTransformFeedback);
    lead(dld.vkCmdEndTransformFeedbackEXT, EndTransformFeedback);
    lead(dld.vkCmdCopyQueryPoolResults, CopyQueryPoolResults);
}
} // Anonymous namespace
