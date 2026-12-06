# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_executable(tests
    common/bit_field.cpp
    common/cityhash.cpp
    common/container_hash.cpp
    common/fibers.cpp
    common/flat_allocator.cpp
    common/host_memory.cpp
    common/host_memory_fallback.cpp
    common/paged_scalar.cpp
    common/param_package.cpp
    common/range_map.cpp
    common/ring_buffer.cpp
    common/scratch_buffer.cpp
    common/undefined_fix.cpp
    common/unique_function.cpp
    core/core_timing.cpp
    core/address_space.cpp
    core/page_heap.cpp
    core/read_traps.cpp
    core/nx2_readback_cache.cpp
    core/nx2_core_readback_capacity.cpp
    core/nx2_image_layout.cpp
    core/nx2_movie_clock.cpp
    core/nx2_video_input_queue.cpp
    core/nso.cpp
    core/nrr.cpp
    core/ncz_decompressor.cpp
    core/internal_network/network.cpp
    video_core/memory_tracker.cpp
    core/profile_manager_save.cpp
    core/filesystem_rename.cpp
    audio_core/batch_decoder.cpp
    audio_core/hardware_audio_codec.cpp
    audio_core/nx2_sysmix.cpp
    audio_core/sysmix_sink.cpp
    audio_core/sysmix_test_context.h
    common/fs_iterate.cpp
    common/thread_worker.cpp
    core/bsd_airplane_loopback_ipc.cpp
    core/builtin_font_glyphs.cpp
    core/font_merge.cpp
    core/cmif_out_buffer.cpp
    core/eticket_title_key.cpp
    core/general_channel.cpp
    core/guest_test_context.h
    core/loose_dump.cpp
    core/mii_build_random.cpp
    core/nup_container.cpp
    core/nup_test_builder.h
    core/switch2_detection.cpp
    core/system_archive_synthesis.cpp
    video_core/native_qmd.cpp
    video_core/native_hle_cbuf.cpp
    video_core/memory_budget.cpp
    video_core/astc_recompression_override.cpp
    video_core/nx2_video_configuration.cpp
    video_core/nx2_decoder_image.cpp
    video_core/nx2_present.cpp
    video_core/nx2_gpu_mappings.cpp
    video_core/nx2_sparse_mappings.cpp
    video_core/nx2_sparse_region.cpp
    video_core/nx2_command_sync.cpp
    video_core/nx2_command_ranges.cpp
    video_core/nx2_semaphore_regions.cpp
    video_core/nx2_root_tables.cpp
    video_core/scaled_image_fits.cpp
    video_core/write_back_space.cpp
    video_core/device_memory_recycle.cpp
    video_core/gpu_timestamp.cpp
    video_core/h264_packet.cpp
    video_core/physical_alias.cpp
    video_core/ampere_returns.cpp
    video_core/ampere_f2i.cpp
    video_core/compute_storage_buffers.cpp
    video_core/ampere_kirby.cpp
    video_core/ampere_geometry.cpp
    video_core/ampere_geometry_lowering.cpp
    video_core/ampere_geometry_exit.cpp
    video_core/ampere_uniform_lea.cpp
    video_core/ampere_lea_hi_carry.cpp
    video_core/ampere_bindless_tex.cpp
    video_core/ampere_sured.cpp
    video_core/ampere_release_guards.cpp
    video_core/ampere_release_f2i.cpp
    video_core/ampere_async_copy.cpp
    video_core/ampere_bindless_surfaces.cpp
    video_core/ampere_branch_modifiers.cpp
    video_core/ampere_capture_end.cpp
    video_core/ampere_compute_lowering.cpp
    video_core/ampere_fast_fusion_logged.cpp
    video_core/ampere_fast_fusion.cpp
    video_core/ampere_geometry_capture.cpp
    video_core/ampere_gradient.cpp
    video_core/ampere_guarded_ulea.cpp
    video_core/ampere_i2f.cpp
    video_core/ampere_ldc.cpp
    video_core/ampere_logged_numeric.cpp
    video_core/ampere_logged_textures.cpp
    video_core/ampere_lowering.cpp
    video_core/ampere_matrix.cpp
    video_core/ampere_ported_conversions.cpp
    video_core/ampere_ported_half_compare.cpp
    video_core/ampere_ported_textures.cpp
    video_core/ampere_ported_uniform_vote.cpp
    video_core/ampere_selevet_modes.cpp
    video_core/ampere_selevet_spills.cpp
    video_core/ampere_stage_buffer_output.cpp
    video_core/ampere_starfox_test10.cpp
    video_core/ampere_tennis_i2f.cpp
    video_core/ampere_tennis_tessellation.cpp
    video_core/ampere_trap_guards.cpp
    video_core/ampere_uniform_immediate_shift.cpp
    video_core/ampere_vote.cpp
    video_core/ampere_yoshi_compute.cpp
    video_core/ampere_yoshi_title.cpp
    video_core/fast_fusion_byte_store.cpp
    video_core/fast_fusion_surface_store.cpp
    video_core/global_address_tracking.cpp
    video_core/global_atomic_routing.cpp
    video_core/global_memory_coherence.cpp
    video_core/maxwell_numeric.cpp
    video_core/maxwell_permute_lod.cpp
    video_core/maxwell_r2p.cpp
    video_core/nvn_storage_descriptor.cpp
    video_core/phi_identity_operand.cpp
    video_core/shader_attributes.cpp
    video_core/spirv_builtin_capabilities.cpp
    video_core/spirv_emit_twice.cpp
    video_core/spirv_min_max_denorms.cpp
    video_core/spirv_frag_depth_d24.cpp
    video_core/spirv_scalar_constants.cpp
    video_core/spirv_software_matrix.cpp
    video_core/ssa_fixed_variables.cpp
    video_core/storage_buffer_control_flow.cpp
    video_core/storage_buffer_pointer_tracking.cpp
    video_core/storage_buffer_shared_tracking.cpp
    video_core/texture_handles.cpp
    video_core/texture_rect_descriptor.cpp
    video_core/warp_shared_order.cpp
    input_common/calibration_configuration_job.cpp
)

create_target_directory_groups(tests)

if (HAS_NCE OR (APPLE AND ARCHITECTURE_arm64))
    target_sources(tests PRIVATE core/arm_memory_interpreter.cpp)
    target_link_libraries(tests PRIVATE dynarmic::dynarmic)
endif()

if (WIN32)
    target_sources(tests PRIVATE common/host_memory_commit.cpp)
endif()

target_link_libraries(tests PRIVATE common core audio_core input_common video_core)
target_link_libraries(tests PRIVATE ${PLATFORM_LIBRARIES} Catch2::Catch2WithMain Threads::Threads)

add_test(NAME tests COMMAND tests)

# needed for vma
if (NOT MSVC)
    target_compile_options(tests PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-conversion>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-variable>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-missing-field-initializers>)
endif()
