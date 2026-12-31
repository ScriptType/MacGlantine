/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;

/* Bumped whenever the AIR a given NIR turns into changes. Part of the AIR
 * library key, so libraries of an older emitter are never reused. */
#define NIR_TO_AIR_VERSION 6

struct nir_to_air_options {
   /* The workarounds nir_to_msl would apply, so that both paths compute the
    * same values (KK_WORKAROUND_2, 10, 14 change the emitted code) */
   uint64_t disabled_workarounds;
   /* macOS major version: picks the AIR / MSL version written (27: AIR 2.9,
    * MSL 4.1, else AIR 2.8, MSL 4.0) */
   unsigned os_major;
   /* Written into the module when set (MESA_KK_NONCE): new bitcode, so the
    * OS compiler cache cannot serve it (cold-compile measurements) */
   const char *nonce;
   /* Graphics stages, as nir_to_msl_options: the vertex flat user inputs
    * of a fragment shader read (enum msl_flat_vertex), and the component
    * count of each color output */
   unsigned flat_vertex;
   uint8_t rts_component_count[8];
   /* Fast math (fragment and compute shaders that got its flags, kk_shader.c):
    * the flags and attributes Apple's frontend gives MSL compiled with
    * MTLMathModeRelaxed and without preserveInvariance (every float op and
    * call outside a safe scope reassoc nsz arcp contract afn, never nnan or
    * ninf) instead of those of MTLMathModeFast with preserveInvariance */
   bool fast_math;
   /* MESA_KK_AIR_OUTLINE: a branch that occurs two or more times in
    * identical form (repeated inlined SPIR-V functions, e.g. a resolver of
    * global addresses at every access) becomes one internal noinline
    * function called at each copy (exact; nir_to_air.cpp "outlining") */
   bool outline;
   /* MESA_KK_PSO_HALVES: vertex and fragment shaders also get a stub (see
    * nir_to_air_result) */
   bool stub;
   /* Decline shaders with HMMA on simdgroup matrices (hmma_f16_kk FLAGS = 1
    * and its zz_hmma pieces): the HMMA self-test found this emitter's form
    * wrong while the MSL one is right (kk_hmma_probe.c) */
   bool no_hmma;
};

struct nir_to_air_result {
   /* A single-function metallib in a malloc'ed buffer (free() it) */
   void *metallib;
   size_t size;
   /* options->stub, vertex and fragment shaders: a second metallib (malloc'ed,
    * free() it; NULL when it could not be made) whose "main_entrypoint" has
    * the same signature and no code: it returns zeros, a fragment stub the
    * sum of the inputs the shader reads, so that it reads the same ones. A pipeline of one real
    * stage and the other stage's stub compiles the real stage exactly as
    * the real pipeline does, in parallel with the other half. */
   void *stub;
   size_t stub_size;
   /* Why there is none: the first unsupported construct, or a verifier or
    * writer failure. Static string, stable per construct (used as a log
    * dedup key). */
   const char *reason;
   /* Detail for the log (op or intrinsic name), may be empty */
   char detail[64];
};

/* An I/O slot as nir_to_msl declares it (struct io_slot_info) */
struct nir_to_air_io_slot {
   uint32_t type; /* nir_alu_type */
   uint32_t interpolation;
   uint32_t num_components;
   bool centroid, sample, uses_interpolant, per_primitive;
};

/* nir_to_msl's I/O gathering (msl_iomap.c), shared so both emitters declare
 * the same stage interface: in and out have NUM_TOTAL_VARYING_SLOTS
 * entries, zeroed by the caller */
void msl_gather_io_slots(struct nir_shader *nir, struct nir_to_air_io_slot *in,
                         struct nir_to_air_io_slot *out);

/* nir_to_msl's mesh output plan (msl_gather_mesh_groups): whether vertices
 * and primitives are streamed (fused) from one block each or staged in
 * threadgroup memory, and for every store_per_{vertex,primitive}_output its
 * group */
struct nir_to_air_mesh_store {
   const void *instr; /* nir_intrinsic_instr */
   unsigned group;
   bool per_primitive, has_indices, last;
};
struct nir_to_air_mesh_info {
   bool fuse_vertices, fuse_primitives, uses_task_payload;
   unsigned vertex_groups, primitive_groups;
   unsigned num_stores;
};
/* stores: up to max entries (num_stores tells how many there are) */
void msl_gather_mesh_plan(struct nir_shader *nir, struct nir_to_air_mesh_info *info,
                          struct nir_to_air_mesh_store *stores, unsigned max);

/* The stop mark of the pipelines this thread creates (kk_pipeline_stop_info):
 * once it is set, nir_to_air declines ("stopped") and the optimizer loops end
 * early. The caller throws the shader away then (kk_compile_shader), so that
 * no cache keeps a form it only has because of the stop. */
extern __thread const uint64_t *nir_stop_mark;

static inline bool
nir_stopped(void)
{
   return nir_stop_mark && __atomic_load_n(nir_stop_mark, __ATOMIC_RELAXED);
}

/* Whether this build carries the AIR emitter */
bool nir_to_air_available(void);

/* Emits the entrypoint of a compute shader as AIR (LLVM 15 bitcode with
 * typed pointers) in a metallib whose function is named "main_entrypoint",
 * the interface nir_to_msl gives the same shader (buffer(0) root table,
 * buffer(1) sampler table, system values as arguments).
 *
 * The shader must be in SSA form and be the shader nir_to_msl gets once it
 * is out of SSA (for game shaders: after msl_optimize_nir_ssa; libkk
 * kernels: kk_clc's variant before nir_convert_from_ssa), with its info
 * gathered. Only its block and def indices are renumbered. Returns false
 * with result->reason set when the shader uses something the emitter does
 * not cover; the caller then uses MSL. */
bool nir_to_air(struct nir_shader *nir, const struct nir_to_air_options *options,
                struct nir_to_air_result *result);

#ifdef __cplusplus
}
#endif
