/*
 * Copyright © 2022 Collabora, Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include <sys/stat.h>

#include "detect_os.h"
#if !DETECT_OS_WINDOWS
#include <fcntl.h>
#include <inttypes.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include "string.h"
#include "mesa_cache_db_multipart.h"
#include "u_debug.h"

bool
mesa_cache_db_multipart_open(struct mesa_cache_db_multipart *db,
                             const char *cache_path)
{
#if DETECT_OS_WINDOWS
   return false;
#else
   db->num_parts = debug_get_num_option("MESA_DISK_CACHE_DATABASE_NUM_PARTS", 50);
   db->cache_path = cache_path;
   db->parts = calloc(db->num_parts, sizeof(*db->parts));
   if (!db->parts)
      return false;

   simple_mtx_init(&db->lock, mtx_plain);

   /* Private mode for the lifetime of this database when no other process
    * (or other database of this one) uses the directory: they all take this
    * lock first, and keep the shared path when they do not get it. */
   db->lifetime_lock_fd = -1;
   db->private_mode = false;
   db->verify = debug_get_bool_option("MESA_DISK_CACHE_DATABASE_VERIFY", false);
   db->log = db->verify ||
             debug_get_bool_option("MESA_DISK_CACHE_DATABASE_LOG", false);
   char *lock_path = NULL;
   if (asprintf(&lock_path, "%s/mesa_cache_private.lock", cache_path) != -1) {
      int fd = open(lock_path, O_CREAT | O_CLOEXEC | O_RDWR, 0644);
      int ret = -1;
      if (fd >= 0) {
         do {
            ret = flock(fd, LOCK_EX | LOCK_NB);
         } while (ret < 0 && errno == EINTR);
      }
      if (ret == 0) {
         db->lifetime_lock_fd = fd;
         db->private_mode = true;
      } else if (fd >= 0) {
         close(fd);
      }
      free(lock_path);
   }
   if (db->log)
      fprintf(stderr, "mesa_cache_db: %s: %s\n", cache_path,
              db->private_mode ? "private" : "shared");

   return true;
#endif
}

static bool
mesa_cache_db_multipart_init_part_locked(struct mesa_cache_db_multipart *db,
                                         unsigned int part)
{
#if DETECT_OS_WINDOWS
   return false;
#else
   struct mesa_cache_db *db_part;
   bool db_opened = false;
   char *part_path = NULL;

   if (db->parts[part])
      return true;

   if (asprintf(&part_path, "%s/part%u", db->cache_path, part) == -1)
      return false;

   if (mkdir(part_path, 0755) == -1 && errno != EEXIST)
      goto free_path;

   db_part = calloc(1, sizeof(*db_part));
   if (!db_part)
      goto free_path;

   /* DB opening may fail only in a case of a severe problem,
    * like IO error.
    */
   db_opened = db->private_mode
                  ? mesa_cache_db_open_private(db_part, part_path, db->verify)
                  : mesa_cache_db_open(db_part, part_path);
   if (!db_opened) {
      free(db_part);
      goto free_path;
   }

   if (db->max_cache_size)
      mesa_cache_db_set_size_limit(db_part, db->max_cache_size / db->num_parts);

   /* remove old pre multi-part cache */
   mesa_db_wipe_path(db->cache_path);

   /* Readers take the fast path in mesa_cache_db_multipart_init_part */
   __atomic_store_n(&db->parts[part], db_part, __ATOMIC_RELEASE);

free_path:
   free(part_path);

   return db_opened;
#endif
}

static bool
mesa_cache_db_multipart_init_part(struct mesa_cache_db_multipart *db,
                                  unsigned int part)
{
   bool ret;

   if (__atomic_load_n(&db->parts[part], __ATOMIC_ACQUIRE))
      return true;

   simple_mtx_lock(&db->lock);
   ret = mesa_cache_db_multipart_init_part_locked(db, part);
   simple_mtx_unlock(&db->lock);

   return ret;
}

void
mesa_cache_db_multipart_close(struct mesa_cache_db_multipart *db)
{
   struct mesa_cache_db_stats total = {0};

   while (db->num_parts--) {
      struct mesa_cache_db *part = db->parts[db->num_parts];
      if (part) {
         total.hits += part->stats.hits;
         total.misses += part->stats.misses;
         total.fallbacks += part->stats.fallbacks;
         total.verified += part->stats.verified;
         total.verify_mismatches += part->stats.verify_mismatches;
         mesa_cache_db_close(part);
         free(part);
      }
   }

   if (db->log && db->private_mode)
      fprintf(stderr, "mesa_cache_db: %s: private part lookups: hits=%" PRIu64
              " misses=%" PRIu64 " fallbacks=%" PRIu64 " verified=%" PRIu64
              " verify_mismatches=%" PRIu64 "\n", db->cache_path, total.hits,
              total.misses, total.fallbacks, total.verified,
              total.verify_mismatches);

#if !DETECT_OS_WINDOWS
   /* After the parts: they persist their access times under it */
   if (db->lifetime_lock_fd >= 0)
      close(db->lifetime_lock_fd);
#endif

   free(db->parts);
   simple_mtx_destroy(&db->lock);
}

void
mesa_cache_db_multipart_set_size_limit(struct mesa_cache_db_multipart *db,
                                       uint64_t max_cache_size)
{
   for (unsigned int part = 0; part < db->num_parts; part++) {
      if (db->parts[part])
         mesa_cache_db_set_size_limit(db->parts[part],
                                      max_cache_size / db->num_parts);
   }

   db->max_cache_size = max_cache_size;
}

void *
mesa_cache_db_multipart_read_entry(struct mesa_cache_db_multipart *db,
                                   const uint8_t *cache_key_160bit,
                                   size_t *size)
{
   unsigned last_read_part = __atomic_load_n(&db->last_read_part,
                                             __ATOMIC_RELAXED);

   for (unsigned int i = 0; i < db->num_parts; i++) {
      unsigned int part = (last_read_part + i) % db->num_parts;

      if (!mesa_cache_db_multipart_init_part(db, part))
         break;

      void *cache_item = mesa_cache_db_read_entry(db->parts[part],
                                                  cache_key_160bit, size);
      if (cache_item) {
         /* Likely that the next entry lookup will hit the same DB part. */
         __atomic_store_n(&db->last_read_part, part, __ATOMIC_RELAXED);
         return cache_item;
      }
   }

   return NULL;
}

static unsigned
mesa_cache_db_multipart_select_victim_part(struct mesa_cache_db_multipart *db)
{
   double best_score = 0, score;
   unsigned victim = 0;

   for (unsigned int i = 0; i < db->num_parts; i++) {
      if (!mesa_cache_db_multipart_init_part(db, i))
         continue;

      score = mesa_cache_db_eviction_score(db->parts[i]);
      if (score > best_score) {
         best_score = score;
         victim = i;
      }
   }

   return victim;
}

bool
mesa_cache_db_multipart_entry_write(struct mesa_cache_db_multipart *db,
                                    const uint8_t *cache_key_160bit,
                                    const void *blob, size_t blob_size)
{
   unsigned last_written_part = __atomic_load_n(&db->last_written_part,
                                                __ATOMIC_RELAXED);
   int wpart = -1;

   for (unsigned int i = 0; i < db->num_parts; i++) {
      unsigned int part = (last_written_part + i) % db->num_parts;

      if (!mesa_cache_db_multipart_init_part(db, part))
         break;

      /* Note that each DB part has own locking. */
      if (mesa_cache_db_has_space(db->parts[part], blob_size)) {
         wpart = part;
         break;
      }
   }

   /* All DB parts are full. Writing to a full DB part will auto-trigger
    * eviction of LRU cache entries from the part. Select DB part that
    * contains majority of LRU cache entries.
    */
   if (wpart < 0)
      wpart = mesa_cache_db_multipart_select_victim_part(db);

   if (!mesa_cache_db_multipart_init_part(db, wpart))
      return false;

   __atomic_store_n(&db->last_written_part, wpart, __ATOMIC_RELAXED);

   return mesa_cache_db_entry_write(db->parts[wpart], cache_key_160bit,
                                    blob, blob_size);
}

bool
mesa_cache_db_multipart_has_entry(struct mesa_cache_db_multipart *db,
                                  const uint8_t *cache_key_160bit)
{
   unsigned last_read_part = __atomic_load_n(&db->last_read_part,
                                             __ATOMIC_RELAXED);

   for (unsigned int i = 0; i < db->num_parts; i++) {
      unsigned int part = (last_read_part + i) % db->num_parts;

      if (!mesa_cache_db_multipart_init_part(db, part))
         break;

      if (mesa_cache_db_has_entry(db->parts[part], cache_key_160bit))
         return true;
   }

   return false;
}

void
mesa_cache_db_multipart_entry_remove(struct mesa_cache_db_multipart *db,
                                     const uint8_t *cache_key_160bit)
{
   for (unsigned int i = 0; i < db->num_parts; i++) {
      if (!mesa_cache_db_multipart_init_part(db, i))
         continue;

      mesa_cache_db_entry_remove(db->parts[i], cache_key_160bit);
   }
}
