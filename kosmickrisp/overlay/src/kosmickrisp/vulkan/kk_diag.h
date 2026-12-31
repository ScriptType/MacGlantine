/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 *
 * KK_DIAG (meson option kosmickrisp-diag, never in release builds):
 * attribution counters for render pass splits and AIR fallbacks, and the
 * M1-M4 flat-shading path forced on newer GPUs. Lines on stderr:
 *   kkdiag     every 600 presents: GS and flat-unroll draws, render encoders
 *              ended by a draw-unroll compute encoder per reason
 *   kkgsplace  every 600 presents: those GS splits per GS and render pass
 *              shape (area, colour attachments, depth/stencil)
 *   kkfold     every 600 presents: draws with a GS that ran in the vertex
 *              stage (MESA_KK_GS_FOLD) and the others by reason
 *   kkfoldgs   once per compiled GS pipeline with the switch on
 *   kkairdiag  every AIR decline or rejection (no first-per-reason filter)
 *   kkflat     every 600 presents: last-vertex draws with flat inputs by what
 *              their flat values depend on, and the flat check's counters
 *   kkhold     the start and the end of MESA_KK_DIAG_HOLD
 */

#ifndef KK_DIAG_H
#define KK_DIAG_H 1

#ifdef KK_DIAG

#include <stdbool.h>
#include <stdint.h>

struct kk_cmd_buffer;

/* MESA_KK_DIAG_FLAT_FIRST=1: kk_flat_last_vertex takes its below-Apple10
 * branch (MSL_FLAT_VERTEX_FIRST), as on M1-M4 */
bool kk_diag_flat_first(void);

/* MESA_KK_DIAG_FLAT_CHECK=1: fragment shaders compare the flat inputs of all
 * vertices in draws declared the same (kk_flat_same); a difference is counted
 * and painted magenta. Needs Apple10. The inputs are then per-vertex values,
 * the first vertex's where the shader had [[flat]].
 * MESA_KK_DIAG_FLAT_ALL=1: declares every draw the same (the check's negative
 * control; wrong pictures wanted). */
bool kk_diag_flat_check(void);
bool kk_diag_flat_all(void);

/* What the flat values of a last-vertex draw depend on */
enum kk_diag_flat_class {
   KK_DIAG_FLAT_SAME,    /* no vertex of an instance differs: no reorder */
   KK_DIAG_FLAT_STEP,    /* an attribute that steps per vertex */
   KK_DIAG_FLAT_VERTEX,  /* the vertex index itself */
   KK_DIAG_FLAT_UNKNOWN, /* not proven */
   KK_DIAG_FLAT_CLASSES,
};
/* indices: of a direct draw, else 0 */
void kk_diag_flat_draw(enum kk_diag_flat_class c, bool indexed, bool indirect,
                       bool strip, uint64_t indices);

/* Adds the check to a fragment shader's MSL, compiled with its flat inputs
 * read from the primitive's last vertex ("second" or "third"); first: it is
 * to read the first instead. root_offset: kk_root_descriptor_table
 * diag_flat_check. */
void kk_diag_flat_msl(char **code, const char *last, bool first,
                      unsigned root_offset);

/* Every draw (kkflat draws=, instances= of the direct ones): whether more
 * draws per present are more objects or the same ones less merged */
void kk_diag_draw_instances(uint64_t instances);

/* The GPU-visible counters: [0] nonzero once a check ran, [1] differences */
enum { KK_DIAG_FLAT_COUNTERS = 2 };
void kk_diag_flat_counters(uint32_t *counters);

/* A draw starts recording on this thread: its GS (cache-key hash, 0
 * without one); called before anything of the draw can end the render
 * encoder. kk_diag_draw_flat then says whether it unrolls for flat shading
 * (known only after the CPU rotation; splits before it count as other). */
void kk_diag_draw(uint64_t gs_hash);
void kk_diag_draw_flat(bool flat_unroll);

/* A draw with a GS: enum kk_fold_why */
struct kk_fold_info;
void kk_diag_fold_draw(unsigned why);
void kk_diag_fold_program(uint64_t gs_hash, const struct kk_fold_info *info);

/* MESA_KK_DIAG_FOLD_FLIP=N: geometry shaders fold for N presents, then take
 * the compute path for N, and so on, in one process; whether they fold now.
 * A kkfoldflip line at every change. */
bool kk_diag_fold_flip_on(void);

/* MESA_KK_DIAG_FOLD_NOW=1: a folded pipeline is built at the first draw that
 * wants it, which waits for it (KK_FOLD_MODE_NOW) */
bool kk_diag_fold_now(void);

/* The shader of the next AIR rejection on this thread (Metal refused its
 * library or pipeline state): its cache-key hash and stage + 1 as set before
 * compilation (msl_compile_data diag_*), and for a deserialized shader
 * (hash 0) a content hash of its AIR */
void kk_diag_reject_identity(const void *air, uint32_t air_size, uint64_t hash,
                             uint32_t stage_plus_one);

/* cs_get_compute(KK_ORIGIN_DRAW_UNROLL) ends the active render encoder,
 * attributed to the last draw recorded on this thread */
void kk_diag_unroll_split(const struct kk_cmd_buffer *cmd);

void kk_diag_air(const char *kind, const char *reason, const char *detail,
                 uint64_t hash);

void kk_diag_present(void);

/* MESA_KK_DIAG_HOLD=MS@PICTURE: once, from the first submit after that many
 * presents that commits work of its own, a chip that stands still for the
 * watchdog that reads the commit record. Up to 3500 ms the queue waits for an
 * event: commits are handed over and do not finish. Metal gives such a wait up
 * 4 s after the call, so above that (at most 16000 ms) the chip works on and
 * only the record is not told: finished commits from that submit on and
 * signals seen. Everybody else gets both as ever. From 11500 ms on the queue
 * also waits for an event, from its first submit after 8000 ms until 11500
 * ms: at the watchdog's 10 s real waits hang on the chip. */
struct kk_queue;
struct kk_record_row;
struct vk_queue_submit;
void kk_diag_hold(struct kk_queue *queue, const struct vk_queue_submit *submit);
/* kk_record_done and kk_record_seen: true when it is told later */
bool kk_diag_withhold_done(struct kk_record_row *row);
bool kk_diag_withhold_seen(uint16_t event, uint64_t value);

#endif /* KK_DIAG */

#endif /* KK_DIAG_H */
