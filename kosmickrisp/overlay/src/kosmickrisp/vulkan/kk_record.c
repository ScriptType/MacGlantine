/*
 * SPDX-License-Identifier: MIT
 */

#include "kk_record.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "util/os_misc.h"
#include "util/u_call_once.h"

#include "kk_stats.h"
#include "kk_sync.h"

#include "vk_queue.h"

#define KK_RECORD_SIZE                                                         \
   (KK_RECORD_HEAD + (size_t)KK_RECORD_ROWS * sizeof(struct kk_record_row))

struct kk_record *kk_record;
static int kk_record_fd = -1;

static struct kk_record_row *
kk_record_row(uint64_t position)
{
   struct kk_record_row *rows =
      (struct kk_record_row *)((char *)kk_record + KK_RECORD_HEAD);
   return &rows[position % KK_RECORD_ROWS];
}

/* The file, with the one of the session before kept as <path>.old, or -1 */
static int
kk_record_open(const char *path)
{
   char old[1024];
   if (snprintf(old, sizeof(old), "%s.old", path) < (int)sizeof(old))
      rename(path, old);

   int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
   if (fd < 0)
      return -1;
#ifdef __APPLE__
   /* The space now: a write into a mapped hole of a full disk is lost */
   fstore_t space = {
      .fst_flags = F_ALLOCATEALL,
      .fst_posmode = F_PEOFPOSMODE,
      .fst_length = KK_RECORD_SIZE,
   };
   if (fcntl(fd, F_PREALLOCATE, &space) != 0) {
      close(fd);
      return -1;
   }
#endif
   if (ftruncate(fd, KK_RECORD_SIZE) != 0) {
      close(fd);
      return -1;
   }
   return fd;
}

static void
kk_record_init_once(void)
{
   const char *path = os_get_option("MESA_KK_RECORD");
   if (!path || !path[0])
      return;

   int fd = kk_record_open(path);
   void *map = MAP_FAILED;
   if (fd >= 0)
      map = mmap(NULL, KK_RECORD_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                 0);
   if (map == MAP_FAILED) {
      /* The watchdog needs the memory, not the file */
      fprintf(stderr, "kkrecord: no file at %s (%s), kept in memory only\n",
              path, strerror(errno));
      if (fd >= 0)
         close(fd);
      fd = -1;
      map = mmap(NULL, KK_RECORD_SIZE, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANON, -1, 0);
      if (map == MAP_FAILED)
         return;
   }
   /* Every page now, not at a commit */
   memset(map, 0, KK_RECORD_SIZE);

   struct kk_record *record = map;
   struct timespec now;
   clock_gettime(CLOCK_REALTIME, &now);
   memcpy(record->magic, "KKRECORD", sizeof(record->magic));
   record->layout = KK_RECORD_LAYOUT;
   record->rows = KK_RECORD_ROWS;
   record->row_size = sizeof(struct kk_record_row);
   record->head_size = KK_RECORD_HEAD;
   record->pid = getpid();
   record->events = 1; /* id 0: not tracked */
   record->start_unix_ns =
      (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
   record->start_ns = kk_stats_host_ns();

   kk_record_fd = fd;
   kk_record = record;
}

void
kk_record_init(void)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   util_call_once(&once, kk_record_init_once);
}

PUBLIC struct kk_record *
kk_record_map(int *fd)
{
   *fd = kk_record_fd;
   return kk_record;
}

void
kk_record_queue_add(struct kk_record_place *place)
{
   place->index = KK_RECORD_QUEUES;
   if (!kk_record)
      return;
   uint32_t index = p_atomic_inc_return(&kk_record->queues) - 1u;
   if (index < KK_RECORD_QUEUES)
      place->index = index;
}

uint16_t
kk_record_event_add(void)
{
   if (!kk_record || p_atomic_read(&kk_record->events) >= KK_RECORD_EVENTS)
      return 0;
   uint32_t id = p_atomic_inc_return(&kk_record->events) - 1u;
   return id < KK_RECORD_EVENTS ? id : 0;
}

/* The next row, with seq 0; *seq is what makes it valid */
static struct kk_record_row *
kk_record_take(const struct kk_record_place *place, uint64_t *seq)
{
   for (uint32_t tries = 0; tries < KK_RECORD_ROWS; tries++) {
      *seq = p_atomic_inc_return(&kk_record->next);
      struct kk_record_row *row = kk_record_row(*seq - 1u);
      /* Unfinished work keeps its row. One without a commit is a whole ring
       * old here, with finished work of its queue after it. */
      if (p_atomic_read(&row->seq) && row->kind == KK_RECORD_KIND_COMMIT &&
          !p_atomic_read(&row->done_ns)) {
         p_atomic_inc(&kk_record->stepped);
         continue;
      }
      p_atomic_set(&row->seq, 0);
      memset(&row->begin_ns, 0,
             sizeof(*row) - offsetof(struct kk_record_row, begin_ns));
      row->begin_ns = place->begin_ns;
      row->wait_value = place->wait_value;
      row->signal_value = place->signal_value;
      row->submit = place->submit;
      row->wait_event = place->wait_event;
      row->signal_event = place->signal_event;
      row->queue = place->index;
      row->waits = place->waits;
      row->signals = place->signals;
      return row;
   }
   return NULL;
}

static uint16_t
kk_record_sync_event(const struct vk_sync *sync)
{
   return container_of(sync, struct kk_sync_timeline, base)->record_event;
}

void
kk_record_submit_begin(struct kk_record_place *place,
                       const struct vk_queue_submit *submit)
{
   place->fresh = NULL;
   if (place->index >= KK_RECORD_QUEUES)
      return;

   struct kk_record_queue *queue = &kk_record->queue[place->index];
   place->begin_ns = kk_stats_host_ns();
   place->submit++;
   place->waits = MIN2(submit->wait_count, UINT8_MAX);
   place->signals = MIN2(submit->signal_count, UINT8_MAX);
   place->wait_event = 0;
   place->signal_event = 0;
   if (submit->wait_count) {
      place->wait_event = kk_record_sync_event(submit->waits[0].sync);
      place->wait_value = submit->waits[0].wait_value;
   }
   if (submit->signal_count) {
      place->signal_event = kk_record_sync_event(submit->signals[0].sync);
      place->signal_value = submit->signals[0].signal_value;
   }

   struct kk_record_row *row = kk_record_take(place, &place->fresh_seq);
   if (row) {
      row->kind = submit->buffer_bind_count || submit->image_bind_count ||
                        submit->image_opaque_bind_count
                     ? KK_RECORD_KIND_SPARSE
                     : KK_RECORD_KIND_EVENTS;
      p_atomic_set(&row->seq, place->fresh_seq);
   }
   place->fresh = row;

   queue->enter_ns = place->begin_ns;
   p_atomic_set(&queue->entered, queue->entered + 1u);
}

void
kk_record_submit_end(struct kk_record_place *place, bool failed)
{
   if (place->index >= KK_RECORD_QUEUES)
      return;

   struct kk_record_queue *queue = &kk_record->queue[place->index];
   const uint64_t now = kk_stats_host_ns();
   struct kk_record_row *row = place->fresh;
   if (row) {
      if (failed)
         row->flags |= KK_RECORD_FLAG_FAILED;
      p_atomic_set(&row->handed_ns, now);
      place->fresh = NULL;
   }
   if (place->signal_event && !failed)
      p_atomic_set(&kk_record->handed[place->signal_event], place->signal_value);
   queue->return_ns = now;
   p_atomic_set(&queue->returned, queue->returned + 1u);
}

struct kk_record_row *
kk_record_commit(struct kk_record_place *place,
                 const struct kk_record_note *note, bool drawable,
                 uint32_t picture)
{
   if (place->index >= KK_RECORD_QUEUES)
      return NULL;

   uint64_t seq = place->fresh_seq;
   struct kk_record_row *row = place->fresh;
   place->fresh = NULL;
   if (!row) {
      row = kk_record_take(place, &seq);
      if (!row)
         return NULL;
   }

   row->indirect_addr = note->indirect_addr;
   for (uint32_t i = 0; i < KK_RECORD_PIPES; i++)
      row->pipe[i] = note->pipe[(note->pipes + i) % KK_RECORD_PIPES];
   row->picture = picture;
   row->renders = note->renders;
   row->computes = note->computes;
   row->draws = note->draws;
   row->dispatches = note->dispatches;
   row->indirects = note->indirects;
   if (drawable)
      row->flags |= KK_RECORD_FLAG_DRAWABLE;
   row->kind = KK_RECORD_KIND_COMMIT;
   p_atomic_set(&row->seq, seq);
   return row;
}

void
kk_record_handed(struct kk_record_row *row, bool feedback)
{
   if (!row)
      return;
   const uint64_t now = kk_stats_host_ns();
   if (!feedback) {
      row->flags |= KK_RECORD_FLAG_NO_FEEDBACK;
      p_atomic_set(&row->done_ns, now);
   }
   p_atomic_set(&row->handed_ns, now);
}

void
kk_record_done(struct kk_record_row *row, const struct mtl_feedback_data *data)
{
   if (!row)
      return;
   row->gpu_start_ns = (uint64_t)(data->gpu_start * 1e9);
   row->error = MIN2((unsigned)data->error, UINT8_MAX);
#ifdef KK_DIAG
   if (kk_diag_withhold_done(row))
      return;
#endif
   p_atomic_set(&row->done_ns, kk_stats_host_ns());
}
