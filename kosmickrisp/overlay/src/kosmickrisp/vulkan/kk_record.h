/*
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_RECORD_H
#define KK_RECORD_H 1

#include <stdbool.h>
#include <stdint.h>

#include "util/macros.h"
#include "util/u_atomic.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kk_diag.h"

/* The commit record: what was handed to Metal in about the last 10 s and what
 * of it finished, always on when MESA_KK_RECORD names a file (the application
 * sets it). For a chip that stands still: the oldest unfinished row is the
 * commit everything waits for. Plain memory, mapped from the file, so it
 * outlives the process; nothing here writes to the disk.
 *
 * The application's watchdog and tools/gpurecord.py read the same layout:
 * raise KK_RECORD_LAYOUT with any change and change them with it. All times
 * are kk_stats_host_ns() (stops while the Mac sleeps). */
#define KK_RECORD_LAYOUT 1u
#define KK_RECORD_ROWS   65536u
#define KK_RECORD_QUEUES 8u
#define KK_RECORD_EVENTS 512u
#define KK_RECORD_PIPES  4u
/* The rows start here in the file */
#define KK_RECORD_HEAD   16384u

enum kk_record_kind {
   /* A submit without a commit (so far): only waits and signals */
   KK_RECORD_KIND_EVENTS = 1,
   KK_RECORD_KIND_COMMIT,
   /* The same as EVENTS with sparse mapping updates */
   KK_RECORD_KIND_SPARSE,
};

/* Waits for and signals a drawable */
#define KK_RECORD_FLAG_DRAWABLE    BITFIELD_BIT(0)
/* The driver call of the submit failed */
#define KK_RECORD_FLAG_FAILED      BITFIELD_BIT(1)
/* Out of memory: nobody will say when it finished, it counts as done */
#define KK_RECORD_FLAG_NO_FEEDBACK BITFIELD_BIT(2)

struct kk_record_row {
   /* 1 + the row's position; 0 while it is being filled in, stored last */
   uint64_t seq;
   /* The submit entered the driver; the row's work was handed to Metal (0:
    * not yet); its feedback came (0: not yet, never set without a commit) */
   uint64_t begin_ns;
   uint64_t handed_ns;
   uint64_t done_ns;
   uint64_t gpu_start_ns;
   /* The first wait and signal of the submit (ids of kk_record_event_add, 0:
    * none or not tracked). Every row of a submit has its signal: Metal
    * signals once all earlier work is complete. */
   uint64_t wait_value;
   uint64_t signal_value;
   /* GPU address of the last indirect command */
   uint64_t indirect_addr;
   /* kk_gputime_shader_hash of the last pipelines, the newest last */
   uint64_t pipe[KK_RECORD_PIPES];
   /* Submit number on its queue, presents of the device so far */
   uint32_t submit;
   uint32_t picture;
   uint16_t wait_event;
   uint16_t signal_event;
   uint16_t renders;
   uint16_t computes;
   uint16_t draws;
   uint16_t dispatches;
   uint16_t indirects;
   uint8_t queue;
   uint8_t kind;
   uint8_t flags;
   /* enum mtl_command_queue_error */
   uint8_t error;
   uint8_t waits;
   uint8_t signals;
   uint32_t pad;
};
static_assert(sizeof(struct kk_record_row) == 128, "row size is layout");

/* entered is ahead of returned while a submit is inside the driver */
struct kk_record_queue {
   uint64_t entered;
   uint64_t returned;
   uint64_t enter_ns;
   uint64_t return_ns;
};

struct kk_record {
   char magic[8];
   uint32_t layout;
   uint32_t rows;
   uint32_t row_size;
   uint32_t head_size;
   uint32_t pid;
   uint32_t queues;
   uint32_t events;
   /* Set by the application's watchdog, once and for good: the chip stands
    * still. 0: it does not. */
   uint32_t closed;
   /* Both at the start: Unix time and kk_stats_host_ns() */
   uint64_t start_unix_ns;
   uint64_t start_ns;
   /* Rows taken; rows stepped over because their work was unfinished */
   uint64_t next;
   uint64_t stepped;
   /* The watchdog's last finding, for the reader: 0 none, 1 an unfinished
    * commit, 2 a submit that does not return, 3 a signal that does not come;
    * its queue (3: its timeline), row (3: 0) and time */
   uint32_t verdict;
   uint32_t verdict_place;
   uint64_t verdict_row;
   uint64_t verdict_ns;
   struct kk_record_queue queue[KK_RECORD_QUEUES];
   /* Per timeline: the highest value a returned submit is to signal, the
    * highest a host wait or query saw, and how often a wait for it ran out of
    * time (somebody is waiting for it) */
   uint64_t handed[KK_RECORD_EVENTS];
   uint64_t seen[KK_RECORD_EVENTS];
   uint32_t asked[KK_RECORD_EVENTS];
};
static_assert(sizeof(struct kk_record) <= KK_RECORD_HEAD, "head is a page");

/* What a command buffer notes while it is recorded, for its row */
struct kk_record_note {
   uint64_t indirect_addr;
   uint64_t pipe[KK_RECORD_PIPES];
   uint32_t pipes;
   uint16_t renders;
   uint16_t computes;
   uint16_t draws;
   uint16_t dispatches;
   uint16_t indirects;
};

/* A queue's place in the record; index is KK_RECORD_QUEUES without one */
struct kk_record_place {
   /* The row of the submit in the driver, until a commit takes it */
   struct kk_record_row *fresh;
   uint64_t fresh_seq;
   uint64_t begin_ns;
   uint64_t wait_value;
   uint64_t signal_value;
   uint32_t submit;
   uint16_t wait_event;
   uint16_t signal_event;
   uint8_t waits;
   uint8_t signals;
   uint8_t index;
};

/* NULL without MESA_KK_RECORD; mapped once, never unmapped */
extern struct kk_record *kk_record;

struct vk_queue_submit;

void kk_record_init(void);
/* The record and the descriptor of its file (-1: memory only) */
PUBLIC struct kk_record *kk_record_map(int *fd);

void kk_record_queue_add(struct kk_record_place *place);
uint16_t kk_record_event_add(void);

/* Around everything a submit does in the driver */
void kk_record_submit_begin(struct kk_record_place *place,
                            const struct vk_queue_submit *submit);
void kk_record_submit_end(struct kk_record_place *place, bool failed);
/* Around the commit of one command buffer: the row, NULL without one */
struct kk_record_row *kk_record_commit(struct kk_record_place *place,
                                       const struct kk_record_note *note,
                                       bool drawable, uint32_t picture);
void kk_record_handed(struct kk_record_row *row, bool feedback);
/* The commit's feedback, on Metal's thread */
void kk_record_done(struct kk_record_row *row,
                    const struct mtl_feedback_data *data);

static inline bool
kk_record_closed(void)
{
   return kk_record && unlikely(p_atomic_read(&kk_record->closed));
}

/* A host wait or query saw value on a timeline */
static inline void
kk_record_seen(uint16_t event, uint64_t value)
{
   if (!event)
      return;
#ifdef KK_DIAG
   if (kk_diag_withhold_seen(event, value))
      return;
#endif
   uint64_t *seen = &kk_record->seen[event];
   uint64_t old = p_atomic_read(seen);
   while (old < value) {
      const uint64_t now = p_atomic_cmpxchg(seen, old, value);
      if (now == old)
         break;
      old = now;
   }
}

static inline void
kk_record_asked(uint16_t event)
{
   if (event)
      p_atomic_inc(&kk_record->asked[event]);
}

static inline void
kk_record_note_pipe(struct kk_record_note *note, uint64_t hash)
{
   if (note->pipe[(note->pipes - 1u) % KK_RECORD_PIPES] != hash)
      note->pipe[note->pipes++ % KK_RECORD_PIPES] = hash;
}

static inline void
kk_record_note_indirect(struct kk_record_note *note, uint64_t addr)
{
   note->indirects++;
   note->indirect_addr = addr;
}

#endif
