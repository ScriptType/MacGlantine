// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstring>
#include <deque>
#include <optional>
#include <vector>

#include "common/logging.h"
#include "shader_recompiler/coh_witness.h"
#include "video_core/host_shaders/coh_witness_selftest_frag_spv.h"
#include "video_core/host_shaders/full_screen_triangle_vert_spv.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_dep_census.h"
#include "video_core/renderer_vulkan/nx2_coh_witness_gfx.h"
#include "video_core/renderer_vulkan/nx2_write_bound_check.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::WitnessGfx {
namespace {
namespace Witness = Shader::CohWitness;

constexpr u32 ROW_BYTES = Witness::GWORDS * sizeof(u32);
/// Rows in flight at most; a draw past that runs on the dummy row and is unobserved.
constexpr u32 MAX_ROWS = 1024;

struct Row {
    StagingBufferRef ref;
    VkDescriptorSet set;
    u64 tick;
    u32 id;
};

} // Anonymous namespace

struct State {
    const Device* device{};
    BufferCacheRuntime* runtime{};
    vk::DescriptorSetLayout layout;
    vk::DescriptorPool pool;
    vk::DescriptorSets sets; ///< [0]: the dummy row's, the others the rows'
    std::vector<VkDescriptorSet> free_sets;
    StagingBufferRef dummy{};
    std::optional<Row> taken; ///< by the capture of the draw being configured
    std::deque<Row> pending;
    u32 ids = 0;
};

namespace {
// Non-owning, published only after the boot test. The rasterizer owns all Vulkan objects.
State* active = nullptr;

void PointSet(const State& state, VkDescriptorSet set, const StagingBufferRef& ref) {
    const VkDescriptorBufferInfo buffer{
        .buffer = ref.buffer,
        .offset = ref.offset,
        .range = ROW_BYTES,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = set,
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pImageInfo = nullptr,
        .pBufferInfo = &buffer,
        .pTexelBufferView = nullptr,
    };
    state.device->GetLogical().UpdateDescriptorSets(write, {});
}

/// The completed rows, in order, to the census's worker; never waits.
void Poll(State& state, Scheduler& scheduler) {
    while (!state.pending.empty()) {
        Row& row = state.pending.front();
        if (!scheduler.IsFreeRecorded(row.tick)) {
            return;
        }
        std::vector<u32> words(Witness::GWORDS);
        std::memcpy(words.data(), row.ref.mapped_span.data(), ROW_BYTES);
        scheduler.RecordNoAccess([id = row.id, words = std::move(words)](vk::CommandBuffer) {
            VideoCommon::CohCensus::WorkerWitnessRow(id, words.data(), words.size());
        });
        state.runtime->FreeDeferredStagingBuffer(row.ref);
        state.free_sets.push_back(row.set);
        state.pending.pop_front();
    }
}

/// One small draw as a witness pipeline's: a pipeline layout of a pushed set 0 and an ordinary
/// set 1, the pipeline bound, constants pushed, set 0 pushed with a template, then set 1 bound.
/// Its fragment shader reads both buffers and marks the row with atomics; the row is read back.
bool SelfTest(State& state, Scheduler& scheduler, MemoryAllocator& allocator) {
    const Device& device = *state.device;
    const vk::Device& dev = device.GetLogical();
    constexpr u32 EXTENT = 4;
    constexpr VkFormat FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
    constexpr u32 HOST_WORD = 0x00c0ffeeU;
    constexpr u32 PUSHED_WORD = 0x5a000000U;

    const VkDescriptorSetLayoutBinding pushed_binding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .pImmutableSamplers = nullptr,
    };
    const vk::DescriptorSetLayout pushed_layout = dev.CreateDescriptorSetLayout({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        .bindingCount = 1,
        .pBindings = &pushed_binding,
    });
    const std::array<VkDescriptorSetLayout, 2> set_layouts{*pushed_layout, *state.layout};
    // (the vertex shader's two vec2 constants)
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset = 0,
        .size = 16,
    };
    const vk::PipelineLayout pipeline_layout = dev.CreatePipelineLayout({
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = static_cast<u32>(set_layouts.size()),
        .pSetLayouts = set_layouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
    const VkDescriptorUpdateTemplateEntry entry{
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .offset = 0,
        .stride = sizeof(VkDescriptorBufferInfo),
    };
    const vk::DescriptorUpdateTemplate pushed_template = dev.CreateDescriptorUpdateTemplate({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .descriptorUpdateEntryCount = 1,
        .pDescriptorUpdateEntries = &entry,
        .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR,
        .descriptorSetLayout = *pushed_layout,
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .pipelineLayout = *pipeline_layout,
        .set = 0,
    });

    const vk::Image image = allocator.CreateImage({
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = FORMAT,
        .extent = {EXTENT, EXTENT, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    const vk::ImageView view = dev.CreateImageView({
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = FORMAT,
        .components = {},
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    });
    const VkAttachmentDescription attachment{
        .flags = 0,
        .format = FORMAT,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    const VkAttachmentReference color_ref{
        .attachment = 0,
        .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    const VkSubpassDescription subpass{
        .flags = 0,
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .inputAttachmentCount = 0,
        .pInputAttachments = nullptr,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
        .pResolveAttachments = nullptr,
        .pDepthStencilAttachment = nullptr,
        .preserveAttachmentCount = 0,
        .pPreserveAttachments = nullptr,
    };
    const vk::RenderPass render_pass = dev.CreateRenderPass({
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .attachmentCount = 1,
        .pAttachments = &attachment,
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 0,
        .pDependencies = nullptr,
    });
    const VkImageView view_handle = *view;
    const vk::Framebuffer framebuffer = dev.CreateFramebuffer({
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = *render_pass,
        .attachmentCount = 1,
        .pAttachments = &view_handle,
        .width = EXTENT,
        .height = EXTENT,
        .layers = 1,
    });

    const vk::ShaderModule vertex = BuildShader(device, FULL_SCREEN_TRIANGLE_VERT_SPV);
    const vk::ShaderModule fragment = BuildShader(device, COH_WITNESS_SELFTEST_FRAG_SPV);
    const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = *vertex,
            .pName = "main",
            .pSpecializationInfo = nullptr,
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = *fragment,
            .pName = "main",
            .pSpecializationInfo = nullptr,
        },
    }};
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = 0,
        .pVertexBindingDescriptions = nullptr,
        .vertexAttributeDescriptionCount = 0,
        .pVertexAttributeDescriptions = nullptr,
    };
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE,
    };
    const VkViewport viewport{0.0f, 0.0f, static_cast<f32>(EXTENT), static_cast<f32>(EXTENT),
                              0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {EXTENT, EXTENT}};
    const VkPipelineViewportStateCreateInfo viewport_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = 1,
        .pViewports = &viewport,
        .scissorCount = 1,
        .pScissors = &scissor,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_CLOCKWISE,
        .depthBiasEnable = VK_FALSE,
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        .sampleShadingEnable = VK_FALSE,
        .minSampleShading = 0.0f,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable = VK_FALSE,
        .alphaToOneEnable = VK_FALSE,
    };
    const VkPipelineColorBlendAttachmentState blend_attachment{
        .blendEnable = VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = VK_FALSE,
        .logicOp = VK_LOGIC_OP_CLEAR,
        .attachmentCount = 1,
        .pAttachments = &blend_attachment,
        .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
    };
    const vk::Pipeline pipeline = dev.CreateGraphicsPipeline({
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = nullptr,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = nullptr,
        .pColorBlendState = &blend,
        .pDynamicState = nullptr,
        .layout = *pipeline_layout,
        .renderPass = *render_pass,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    });

    // The two buffers: the row (in a row's descriptor set), and the pushed set's
    StagingBufferRef row = state.runtime->DownloadStagingBuffer(ROW_BYTES, true);
    StagingBufferRef pushed = state.runtime->DownloadStagingBuffer(ROW_BYTES, true);
    std::memset(row.mapped_span.data(), 0, ROW_BYTES);
    std::memset(pushed.mapped_span.data(), 0, ROW_BYTES);
    std::memcpy(row.mapped_span.data(), &HOST_WORD, sizeof(u32));
    std::memcpy(pushed.mapped_span.data(), &PUSHED_WORD, sizeof(u32));
    const VkDescriptorSet row_set = state.free_sets.back();
    PointSet(state, row_set, row);

    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Clear);
    scheduler.Record([pipeline = *pipeline, layout = *pipeline_layout, render_pass = *render_pass,
                      framebuffer = *framebuffer, push_template = *pushed_template, row_set,
                      pushed_info = VkDescriptorBufferInfo{pushed.buffer, pushed.offset,
                                                           ROW_BYTES}](vk::CommandBuffer cmdbuf) {
        const VkClearValue clear{};
        const VkRenderPassBeginInfo begin{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = render_pass,
            .framebuffer = framebuffer,
            .renderArea = {{0, 0}, {EXTENT, EXTENT}},
            .clearValueCount = 1,
            .pClearValues = &clear,
        };
        const std::array<f32, 4> constants{1.0f, 1.0f, 0.0f, 0.0f};
        cmdbuf.BeginRenderPass(begin, VK_SUBPASS_CONTENTS_INLINE);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        cmdbuf.PushConstants(layout, VK_SHADER_STAGE_VERTEX_BIT, constants);
        cmdbuf.PushDescriptorSetWithTemplateKHR(push_template, layout, 0, &pushed_info);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, row_set, nullptr);
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();
        static constexpr VkMemoryBarrier HOST_READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                               HOST_READ_BARRIER);
    });
    scheduler.InvalidateState();
    if (!scheduler.Finish()) return false;

    std::array<u32, 4> words{};
    std::memcpy(words.data(), row.mapped_span.data(), sizeof(words));
    const bool passed = words[2] == (HOST_WORD ^ PUSHED_WORD) && words[3] == EXTENT;
    if (passed) {
        LOG_INFO(Render_Vulkan,
                 "EDEN_NX2_COH_WITNESS graphics self-test: passed (a pushed set 0 beside an "
                 "ordinary set 1: the fragment shader's marks reached the row)");
    } else {
        LOG_ERROR(Render_Vulkan,
                  "EDEN_NX2_COH_WITNESS graphics self-test: FAILED (row words {:#x} {:#x} {:#x} "
                  "{:#x}; expected word 2 = {:#x}, word 3 = {})",
                  words[0], words[1], words[2], words[3], HOST_WORD ^ PUSHED_WORD, EXTENT);
    }
    state.runtime->FreeDeferredStagingBuffer(row);
    state.runtime->FreeDeferredStagingBuffer(pushed);
    return passed;
}
} // Anonymous namespace

Owner Init(const Device& device, Scheduler& scheduler, MemoryAllocator& allocator,
           BufferCacheRuntime& runtime) {
    // (WriteBoundCheck::Variant: 2 with the witness switch honoured, before this ran)
    if (WriteBoundCheck::Variant() != 2) {
        return {};
    }
    if (!device.IsKhrPushDescriptorSupported() || device.IsExtDescriptorBufferSupported()) {
        LOG_WARNING(Render_Vulkan, "EDEN_NX2_COH_WITNESS: graphics stages are not witnessed on "
                                   "this device (it needs pushed descriptors and no descriptor "
                                   "buffers)");
        return {};
    }
    Owner owner{new State};
    State& state = *owner;
    bool passed = false;
    try {
        state.device = &device;
        state.runtime = &runtime;
        const VkDescriptorSetLayoutBinding binding{
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
            .pImmutableSamplers = nullptr,
        };
        state.layout = device.GetLogical().CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .bindingCount = 1,
            .pBindings = &binding,
        });
        const VkDescriptorPoolSize pool_size{
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = MAX_ROWS + 1,
        };
        state.pool = device.GetLogical().CreateDescriptorPool({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .maxSets = MAX_ROWS + 1,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_size,
        });
        const std::vector<VkDescriptorSetLayout> layouts(MAX_ROWS + 1, *state.layout);
        state.sets = state.pool.Allocate({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = nullptr,
            .descriptorPool = *state.pool,
            .descriptorSetCount = MAX_ROWS + 1,
            .pSetLayouts = layouts.data(),
        });
        if (state.sets.IsOutOfPoolMemory()) {
            LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_WITNESS: no descriptor sets for the rows");
            return owner;
        }
        for (u32 i = 1; i <= MAX_ROWS; ++i) {
            state.free_sets.push_back(state.sets[i]);
        }
        // The dummy row: kept for the run; what is marked in it is never read
        state.dummy = runtime.DownloadStagingBuffer(ROW_BYTES, true);
        std::memset(state.dummy.mapped_span.data(), 0, ROW_BYTES);
        PointSet(state, state.sets[0], state.dummy);
        passed = SelfTest(state, scheduler, allocator);
    } catch (const std::exception& exception) {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_WITNESS graphics self-test: FAILED ({})",
                  exception.what());
    }
    VideoCommon::Coh::SelftestFailed(passed ? 0 : 1);
    if (!passed) {
        return owner; // (graphics programs are built without the witness: their cells are unobserved)
    }
    active = &state;
    Shader::CohWitness::graphics.store(true, std::memory_order_relaxed);
    return owner;
}

void Shutdown::operator()(State* state) const noexcept {
    // The scheduler has drained and the pipeline workers are gone. The staging pool,
    // allocator and VkDevice are still alive, even on a failed witness self-test.
    if (active == state) {
        active = nullptr;
        Shader::CohWitness::graphics.store(false, std::memory_order_relaxed);
    }
    if (state->taken) {
        state->runtime->FreeDeferredStagingBuffer(state->taken->ref);
    }
    for (auto& row : state->pending) {
        state->runtime->FreeDeferredStagingBuffer(row.ref);
    }
    if (state->dummy.buffer) {
        state->runtime->FreeDeferredStagingBuffer(state->dummy);
    }
    delete state;
}

VkDescriptorSetLayout SetLayout() noexcept {
    return active ? *active->layout : VkDescriptorSetLayout{};
}

void TakeRow(VideoCommon::DepCensus::Capture& capture) noexcept {
    namespace Census = VideoCommon::CohCensus;
    if (!active) {
        return;
    }
    State& state = *active;
    try {
        if (state.taken) {
            // (its draw was not recorded)
            state.runtime->FreeDeferredStagingBuffer(state.taken->ref);
            state.free_sets.push_back(state.taken->set);
            state.taken.reset();
        }
        const Census::SiteTable* const sites = capture.sites;
        if (sites == nullptr || capture.witness.empty() || state.free_sets.empty()) {
            return; // (nothing to witness, or more rows in flight than are kept: the dummy row)
        }
        Row row{};
        row.ref = state.runtime->DownloadStagingBuffer(ROW_BYTES, true);
        std::memset(row.ref.mapped_span.data(), 0, ROW_BYTES);
        u8* const bytes = row.ref.mapped_span.data();
        const auto put = [bytes](u32 word, u64 value) {
            const u32 clamped = static_cast<u32>((std::min<u64>)(value, 0xffffffffULL));
            std::memcpy(bytes + size_t{word} * sizeof(u32), &clamped, sizeof(u32));
        };
        for (const VideoCommon::DepCensus::WitnessCandidates& candidates : capture.witness) {
            const u16 ordinal = candidates.access < capture.ordinals.size()
                                    ? capture.ordinals[candidates.access]
                                    : u16{0};
            if (ordinal == 0 || ordinal > sites->sites.size()) {
                continue;
            }
            const u16 code = sites->sites[ordinal - 1];
            const u32 stage = (code >> 8) & 7;
            const u32 binding = code & 0xff;
            if ((code >> 11) != Census::KindSsbo || stage >= Witness::GSTAGES ||
                binding >= Witness::BINDINGS) {
                continue;
            }
            const u32 base =
                Witness::RowBase(Witness::GBINDINGS, stage * Witness::BINDINGS + binding);
            const VideoCommon::DepCensus::WitnessSlots slots =
                VideoCommon::DepCensus::SlotsOf(candidates);
            for (u32 i = 0; i < Witness::K; ++i) {
                put(base + i, slots.at[i].first);
                put(base + Witness::SLOTS + i, slots.at[i].second);
            }
            put(base + Witness::K, candidates.control.first);
            put(base + Witness::SLOTS + Witness::K, candidates.control.second);
        }
        row.set = state.free_sets.back();
        state.free_sets.pop_back();
        PointSet(state, row.set, row.ref);
        // (ids of graphics rows have the top bit: the compute rows count from 1)
        row.id = 0x80000000U | ++state.ids;
        capture.witness_id = row.id;
        state.taken = row;
    } catch (...) {
    }
}

void BindRow(Scheduler& scheduler, VkPipelineLayout layout) noexcept {
    if (!active) {
        return;
    }
    State& state = *active;
    try {
        Poll(state, scheduler);
        VkDescriptorSet set = state.sets[0];
        if (state.taken) {
            Row row = *state.taken;
            state.taken.reset();
            set = row.set;
            // (the draw is recorded after this, into the current tick or, across a flush in
            // between, the next one)
            row.tick = scheduler.CurrentTick() + 1;
            state.pending.push_back(row);
        }
        scheduler.RecordNoAccess([layout, set](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, set, nullptr);
        });
    } catch (...) {
    }
}

} // namespace Vulkan::WitnessGfx
