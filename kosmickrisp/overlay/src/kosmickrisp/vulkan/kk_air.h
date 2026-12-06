/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

struct kk_physical_device;
struct msl_compile_data;
struct nir_shader;
struct nir_to_msl_options;

/* Direct AIR: in builds with the emitter, every shader (compute, vertex,
 * fragment, mesh, object) is emitted as AIR (nir_to_air) and loaded with
 * newLibraryWithData, without the MSL frontend. The MSL stays: any shader the
 * emitter declines, or Metal rejects, uses it. kk_air_init runs startup
 * self-tests (an AIR kernel against the MSL build of the same NIR on the
 * GPU, an AIR vertex + fragment pair rendered against its MSL build, an
 * object + mesh pair drawn both ways) and turns AIR off for the process (or
 * for the stages of the failed test and the later ones) when one fails.
 * build_sha: the instance's driver_build_sha (its first 8 bytes name the
 * self-test markers; the physical device has no instance yet). Sets
 * pdev->air_compute, pdev->air_graphics and pdev->air_mesh. */
void kk_air_init(struct kk_physical_device *pdev, const uint8_t *build_sha);

/* HMMA self-test (kk_hmma_probe.c), once per process before the cache keys:
 * sets pdev->hmma_hw and pdev->hmma_fwd from MESA_KK_DEBUG and the verdict
 * of running the hardware and forwarded HMMA forms against the software
 * reference on this GPU. build_sha as for kk_air_init. */
void kk_hmma_probe_init(struct kk_physical_device *pdev, const uint8_t *build_sha);

/* Emits data->air for nir (SSA, after msl_optimize_nir_ssa, info gathered)
 * when pdev->air_compute and it is a compute shader, pdev->air_graphics and
 * it is a vertex or fragment shader, or pdev->air_mesh and it is a task or
 * mesh shader, with the options nir_to_msl gets.
 * fast_math: the shader got the fast math flags and its MSL compiles
 * relaxed without preserveInvariance (nir_to_air_options::fast_math).
 * Fallbacks are counted (kkpipe air_fallbacks) and each reason logged once
 * ("kkair:" on stderr). */
void kk_air_emit(struct kk_physical_device *pdev, struct nir_shader *nir,
                 const struct nir_to_msl_options *mopts, bool fast_math,
                 struct msl_compile_data *data, uint64_t hash);

/* Metal rejected the AIR of a shader (library or pipeline state): logged
 * once per reason, counted in the pipeline log */
void kk_air_note_reject(const char *what, uint64_t hash);

/* Direct AIR: the pipeline of precompiled libkk kernel `index` from its
 * serialized SSA NIR (made with the same workarounds as its MSL), NULL when
 * the emitter declines it or Metal rejects it (the caller uses the MSL) */
struct kk_device;
void *kk_air_precompiled(struct kk_device *dev, const void *nir_data,
                         uint32_t nir_size, uint32_t threads, unsigned index);

/* MESA_KK_NONCE=<text> (cold-compile measurements): a 16-hex digest of it,
 * appended to every MSL ("// kknonce ...") and written into every AIR
 * module, so that neither the OS library cache nor the OS pipeline cache
 * can serve a compile; NULL when unset */
const char *kk_nonce(void);

/* MESA_KK_DUMP_NIR=<dir>: the corpus of the AIR differential harness. Call
 * kk_air_dump_begin with the SSA NIR nir_to_air gets (before it goes out of
 * SSA), then kk_air_dump_end with the MSL nir_to_msl made of it. */
void *kk_air_dump_begin(struct nir_shader *nir,
                        const struct nir_to_msl_options *mopts, bool fast_math);
void kk_air_dump_end(void *dump, const char *msl, uint64_t hash,
                     const char *stage);
