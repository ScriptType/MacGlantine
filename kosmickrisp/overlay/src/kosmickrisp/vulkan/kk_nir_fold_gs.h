/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_NIR_FOLD_GS_H
#define KK_NIR_FOLD_GS_H 1

#include "nir.h"

/* What a folded draw reads, at the per-draw geometry_params address */
struct kk_fold_params {
   /* The draw's first index; never 0 when index_size is not */
   uint64_t index_buffer;
   /* Indices from there to the end of the binding, at least 1 */
   uint32_t index_count;
   /* Bytes per index, 0: not indexed */
   uint32_t index_size;
   /* vertexOffset, or firstVertex when not indexed */
   uint32_t base_vertex;
   uint32_t pad;
};

/* Why a geometry program, or a draw with one that could fold, keeps the
 * compute path */
enum kk_fold_why {
   KK_FOLD_OK = 0,
   KK_FOLD_OFF,      /* MESA_KK_GS_FOLD=0 */
   /* The program */
   KK_FOLD_STAGES,   /* tessellation, transform feedback, streams, multiview */
   KK_FOLD_SHAPE,    /* the number or order of its vertices is not fixed */
   KK_FOLD_INPUTS,   /* it picks inputs or outputs at run time */
   KK_FOLD_VSWRITE,  /* the vertex program writes memory */
   KK_FOLD_REPEAT,   /* running it once per output vertex could differ */
   KK_FOLD_COST,     /* too much repeated work */
   /* The draw */
   KK_FOLD_UNBUILT,  /* the folded pipeline is not there (kk_fold_note_cut) */
   KK_FOLD_INDIRECT,
   KK_FOLD_RESTART,
   KK_FOLD_TOPOLOGY, /* only lists fold */
   KK_FOLD_WHYS,
};

/* Instructions a primitive may cost: output indices * (input vertices *
 * vertex program + geometry program) */
#define KK_FOLD_MAX_COST 65536u
/* Output indices per input primitive */
#define KK_FOLD_MAX_INDICES 64u

struct kk_fold_info {
   uint8_t why; /* enum kk_fold_why; the rest only for KK_FOLD_OK */
   uint8_t prim; /* enum mesa_prim: points, lines or triangles */
   uint8_t vertices_in;
   /* Vertices to draw per input primitive, all invocations */
   uint16_t indices;
   uint32_t cost;
};

/* One hardware vertex shader that runs, for vertex v, the vertex program for
 * the input vertices of primitive v / indices and then the geometry program,
 * and returns its output vertex v % indices. NULL with the reason in info
 * when the programs do not allow it.
 *
 * Both have lowered IO and descriptors and are only read. The vertex program
 * fetches its own attributes and its instance_id is without the base. */
nir_shader *kk_nir_fold_gs(const nir_shader *vs, const nir_shader *gs,
                           struct kk_fold_info *info);

#endif
