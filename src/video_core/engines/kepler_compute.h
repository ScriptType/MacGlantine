// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>
#include "common/bit_field.h"
#include "common/common_funcs.h"
#include "common/common_types.h"
#include "video_core/draw_prep_touched.h"
#include "video_core/engines/engine_interface.h"
#include "video_core/engines/engine_upload.h"
#include "video_core/macro.h"
#include "video_core/native_qmd.h"
#include "video_core/native_indirect_dimensions.h"
#include "video_core/textures/texture.h"

namespace Core {
class System;
}

namespace Shader {
class Exception;
}

namespace Tegra {
class MemoryManager;
}

namespace VideoCore {
class RasterizerInterface;
struct NativeIndirectBuffer;
}

namespace Tegra::Engines {

/// Draws left to trace after an upscale fallback (debug aid).
extern std::atomic<u32> g_nx2_trace_draws_after_upscale;

/**
 * This Engine is known as GK104_Compute. Documentation can be found in:
 * https://github.com/envytools/envytools/blob/master/rnndb/graph/gk104_compute.xml
 * https://cgit.freedesktop.org/mesa/mesa/tree/src/gallium/drivers/nouveau/nvc0/nve4_compute.xml.h
 */

#define KEPLER_COMPUTE_REG_INDEX(field_name)                                                       \
    (offsetof(Tegra::Engines::KeplerCompute::Regs, field_name) / sizeof(u32))

#define LAUNCH_REG_INDEX(field_name)                                                               \
    (offsetof(Tegra::Engines::KeplerCompute::LaunchParams, field_name) / sizeof(u32))

class KeplerCompute final : public EngineInterface {
    friend class VideoCommon::PrepChannel;

public:
    explicit KeplerCompute(MemoryManager& memory_manager);
    ~KeplerCompute();

    /// Binds a rasterizer to this engine.
    void BindRasterizer(VideoCore::RasterizerInterface* rasterizer);
    u32 TraceNativeMacroReadback(u32 method);

    /// The channel's MME data RAM, shared with its 3D engine.
    void SetNativeDataRam(std::array<u32, 0xc00>* data_ram,
                         std::shared_ptr<VideoCore::NativeIndirectBuffer>* dimensions = nullptr) {
        native_data_ram = data_ram;
        native_indirect_dimensions = dimensions;
    }
    bool TryNativeGpuMacroParameters(u32 method, GPUVAddr source, u32 count);
    void SetNativeMacroMode(MacroEngine* shared_macro, std::span<u32> positions, NativeMacroContext* context = nullptr) {
        if (native_context != context) native_compute_uploaded = false;
        native_context = context;
        native_mode = shared_macro != nullptr;
        upload_state.SetNativePartialTransfers(native_mode);
        native_macro = shared_macro;
        native_macro_positions = positions;
        // Called once at channel init; nothing may stay pending across a mode change.
        native_inline_dimensions.reset();
        native_inline_dimension_mask = 0;
        native_upload_register_dimensions.reset();
        if (native_mode) execution_mask.set();
        else {
            execution_mask.reset();
            execution_mask[KEPLER_COMPUTE_REG_INDEX(exec_upload)] = true;
            execution_mask[KEPLER_COMPUTE_REG_INDEX(data_upload)] = true;
            execution_mask[KEPLER_COMPUTE_REG_INDEX(launch)] = true;
        }
    }

    static constexpr std::size_t NumConstBuffers = 8;

    struct Regs {
        static constexpr std::size_t NUM_REGS = 0xCF8;

        union {
            struct {
                INSERT_PADDING_WORDS_NOINIT(0x60);

                Upload::Registers upload;

                struct {
                    union {
                        BitField<0, 1, u32> linear;
                    };
                } exec_upload;

                u32 data_upload;

                INSERT_PADDING_WORDS_NOINIT(0x3F);

                struct {
                    u32 address;
                    GPUVAddr Address() const {
                        return GPUVAddr{address} << 8;
                    }
                } launch_desc_loc;

                INSERT_PADDING_WORDS_NOINIT(0x1);

                u32 launch;

                INSERT_PADDING_WORDS_NOINIT(0x4A7);

                struct {
                    u32 address_high;
                    u32 address_low;
                    u32 limit;
                    GPUVAddr Address() const {
                        return (GPUVAddr{address_high} << 32) | GPUVAddr{address_low};
                    }
                } tsc;

                INSERT_PADDING_WORDS_NOINIT(0x3);

                struct {
                    u32 address_high;
                    u32 address_low;
                    u32 limit;
                    GPUVAddr Address() const {
                        return (GPUVAddr{address_high} << 32) | GPUVAddr{address_low};
                    }
                } tic;

                INSERT_PADDING_WORDS_NOINIT(0x22);

                struct {
                    u32 address_high;
                    u32 address_low;
                    GPUVAddr Address() const {
                        return (GPUVAddr{address_high} << 32) | GPUVAddr{address_low};
                    }
                } code_loc;

                INSERT_PADDING_WORDS_NOINIT(0x3FE);

                u32 tex_cb_index;

                INSERT_PADDING_WORDS_NOINIT(0x374);
            };
            std::array<u32, NUM_REGS> reg_array;
        };
    } regs{};

    struct LaunchParams {
        static constexpr std::size_t NUM_LAUNCH_PARAMETERS = 0x40;

        INSERT_PADDING_WORDS(0x8);

        u32 program_start;

        INSERT_PADDING_WORDS(0x2);

        BitField<30, 1, u32> linked_tsc;

        BitField<0, 31, u32> grid_dim_x;
        union {
            BitField<0, 16, u32> grid_dim_y;
            BitField<16, 16, u32> grid_dim_z;
        };

        INSERT_PADDING_WORDS(0x3);

        BitField<0, 18, u32> shared_alloc;

        BitField<16, 16, u32> block_dim_x;
        union {
            BitField<0, 16, u32> block_dim_y;
            BitField<16, 16, u32> block_dim_z;
        };

        union {
            BitField<0, 8, u32> const_buffer_enable_mask;
            BitField<29, 2, u32> cache_layout;
        };

        INSERT_PADDING_WORDS(0x8);

        struct ConstBufferConfig {
            u32 address_low;
            union {
                BitField<0, 8, u32> address_high;
                BitField<15, 17, u32> size;
            };
            GPUVAddr Address() const {
                return (GPUVAddr{address_high.Value()} << 32) | GPUVAddr{address_low};
            }
        };
        std::array<ConstBufferConfig, NumConstBuffers> const_buffer_config;

        union {
            BitField<0, 20, u32> local_pos_alloc;
            BitField<27, 5, u32> barrier_alloc;
        };

        union {
            BitField<0, 20, u32> local_neg_alloc;
            BitField<24, 5, u32> gpr_alloc;
        };

        union {
            BitField<0, 20, u32> local_crs_alloc;
            BitField<24, 5, u32> sass_version;
        };

        INSERT_PADDING_WORDS(0x10);
    } launch_description{};

    struct {
        u32 write_offset = 0;
        u32 copy_size = 0;
        std::vector<u8> inner_buffer;
    } state{};

    static_assert(sizeof(Regs) == Regs::NUM_REGS * sizeof(u32),
                  "KeplerCompute Regs has wrong size");

    static_assert(sizeof(LaunchParams) == LaunchParams::NUM_LAUNCH_PARAMETERS * sizeof(u32),
                  "KeplerCompute LaunchParams has wrong size");

    /// Write the value to the register identified by method.
    void CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) override;

    /// Write multiple values to the register identified by method.
    void CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) override;

    std::optional<GPUVAddr> GetIndirectComputeAddress() const {
        return indirect_compute;
    }

    bool IsNativeMode() const { return native_mode; }

    /// Draw prep (draw_prep.h): set while this is the front engine of a channel whose
    /// rasterizer calls become packets, and the registers written since the last packet.
    VideoCommon::PrepChannel* prep{};
    VideoCommon::PrepTouched<0xCF8>* prep_regs{};
    void NotePrepReg(u32 method) {
        if (prep_regs != nullptr) [[unlikely]] {
            prep_regs->Note(method);
        }
    }

private:
public:
private:
    /// EDEN_NX2_COMPUTE_LOOKAHEAD (measurement, the thread that parses command lists): a QMD
    /// the native scheduler read: its guest address, when, and when the guest had submitted
    /// the command list taken last then.
    struct LookaheadQmdRead {
        GPUVAddr address{};
        u64 read_ns{};
        u64 submit_ns{};
    };
    std::vector<LookaheadQmdRead> lookahead_qmd_reads; ///< a ring, empty with the census off
    u32 lookahead_qmd_next{};
    std::unordered_set<GPUVAddr> lookahead_codes; ///< kernel code addresses dispatched so far
    void LookaheadNoteQmdRead(GPUVAddr address) noexcept;
    void LookaheadNoteDispatch(const NativeQmdScheduler::Descriptor& descriptor) noexcept;
    bool DispatchNativeCompute(const NativeQmdScheduler::Descriptor& descriptor,
                               std::optional<GPUVAddr> indirect_grid = std::nullopt);
    bool MaterializeNativeIndirectDimensions();
    /// EDEN_NX2_INDIRECT_DIMS_TRACE=1: logs once per macro start and program why captured
    /// indirect dimensions are materialized on the CPU there (no behaviour change).
    void TraceIndirectDimsMaterialize(const char* why, std::optional<u32> start);
    bool MaterializeNativeInlineDimensions();
    u32 ReadNativeRegister(u32 address);
    void FlushUploadWords();
    bool CopyNativeDimensions(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                              GPUVAddr destination);
    bool HasKnownNativeDimensionConsumers();
    /// Whether the compute macro at `start` only forwards the pending indirect dimensions
    /// unchanged, all three, to the inline dimension registers or into an upload it began
    /// (proven by a dry run with dimension taint, without side effects). Then it runs with the
    /// GPU snapshot standing in for them, as for the known program's consumers; otherwise the
    /// dimensions are read back first. `why` gets the refusal reason.
    bool ForwardsNativeDimensions(u32 start, std::string& why);
    void ProcessNativeReportSemaphore(u32 argument);
    void DescribeNativeResources(const NativeQmdScheduler::Descriptor& qmd);
    /// A dispatch whose shader was rejected: logged; a tensor-core pass gets its stand-in.
    /// False: dropped. `qmd`: the native dispatch's descriptor (null on the draw-prep back).
    bool RejectedDispatch(const Shader::Exception& error,
                          const NativeQmdScheduler::Descriptor* qmd);
    bool UpscaleInsteadOfNativeProgram();
    bool ProcessNativeMethod(Core::System& system, u32 method, u32 argument, bool is_last_call);
    NativeQmdScheduler native_qmd;
    std::array<u32, 0xc00>* native_data_ram{};
    std::shared_ptr<VideoCore::NativeIndirectBuffer>* native_indirect_dimensions{};
    std::shared_ptr<VideoCore::NativeIndirectBuffer> native_inline_dimensions;
    /// Which of registers 0xd4..0xd6 native_inline_dimensions still stands for (bit i: 0xd4 + i);
    /// a write of one by anything but the dimensions themselves takes it out.
    u32 native_inline_dimension_mask{};
    std::shared_ptr<VideoCore::NativeIndirectBuffer> native_upload_register_dimensions;
    u32 native_upload_register_dimension{};
    bool patching_native_dimensions{};
    MacroEngine* native_dimension_code_engine{};
    u64 native_dimension_code_generation{~u64{0}};
    bool native_dimension_code_known{};
    NativeDimensionsAccessCache native_dimensions_access;
    /// ForwardsNativeDimensions' interpreter (its own decode cache and data RAM copy).
    std::unique_ptr<TuringMacroInterpreter> native_dims_probe;
    bool native_mme_dumped{};
    bool native_readback_dumped{};
    std::optional<u32> native_executing_macro_logged;
    bool native_mode{};
    NativeMacroContext* native_context{};
    bool native_compute_uploaded{};
    MacroEngine* native_macro{};
    std::array<u32, 0x1000> native_registers{};
    /// Native methods that only store their value (no macro, QMD, upload, semaphore or code
    /// side effect): CallMethod writes those directly.
    std::bitset<0xe00> native_plain_methods;
    std::span<u32> native_macro_positions;
    std::vector<u32> native_parameters;
    std::vector<u32> native_memo_parameters; ///< The current call's parameters, for the memo
    std::optional<u32> native_executing_macro;
    u32 native_bind_pointer{};

    void ProcessLaunch();

    void ConsumeSinkImpl(Core::System& system) override;

    /// Retrieves information about a specific TIC entry from the TIC buffer.
    Texture::TICEntry GetTICEntry(u32 tic_index) const;

    /// Retrieves information about a specific TSC entry from the TSC buffer.
    Texture::TSCEntry GetTSCEntry(u32 tsc_index) const;

    MemoryManager& memory_manager;
    VideoCore::RasterizerInterface* rasterizer = nullptr;
    Upload::State upload_state;
    GPUVAddr upload_address;
    bool upload_dirty{};

    struct UploadInfo {
        GPUVAddr upload_address;
        GPUVAddr exec_address;
        u32 copy_size;
        bool was_dirty;
    };
    std::vector<UploadInfo> uploads;
    std::optional<GPUVAddr> indirect_compute{};
};

#define ASSERT_REG_POSITION(field_name, position)                                                  \
    static_assert(offsetof(KeplerCompute::Regs, field_name) == position * 4,                       \
                  "Field " #field_name " has invalid position")

#define ASSERT_LAUNCH_PARAM_POSITION(field_name, position)                                         \
    static_assert(offsetof(KeplerCompute::LaunchParams, field_name) == position * 4,               \
                  "Field " #field_name " has invalid position")

ASSERT_REG_POSITION(upload, 0x60);
ASSERT_REG_POSITION(exec_upload, 0x6C);
ASSERT_REG_POSITION(data_upload, 0x6D);
ASSERT_REG_POSITION(launch, 0xAF);
ASSERT_REG_POSITION(tsc, 0x557);
ASSERT_REG_POSITION(tic, 0x55D);
ASSERT_REG_POSITION(code_loc, 0x582);
ASSERT_REG_POSITION(tex_cb_index, 0x982);
ASSERT_LAUNCH_PARAM_POSITION(program_start, 0x8);
ASSERT_LAUNCH_PARAM_POSITION(grid_dim_x, 0xC);
ASSERT_LAUNCH_PARAM_POSITION(shared_alloc, 0x11);
ASSERT_LAUNCH_PARAM_POSITION(block_dim_x, 0x12);
ASSERT_LAUNCH_PARAM_POSITION(const_buffer_enable_mask, 0x14);
ASSERT_LAUNCH_PARAM_POSITION(const_buffer_config, 0x1D);

#undef ASSERT_REG_POSITION

} // namespace Tegra::Engines
