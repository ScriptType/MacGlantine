/*
 * Copyright © 2022 Collabora, Ltd.
 *
 * Based on Fossilize DB:
 * Copyright © 2020 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef MESA_CACHE_DB_H
#define MESA_CACHE_DB_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "detect_os.h"
#include "rwlock.h"
#include "simple_mtx.h"

#ifdef __cplusplus
extern "C" {
#endif

struct mesa_cache_db_file {
   FILE *file;
   char *path;
   off_t offset;
   uint64_t uuid;
};

struct mesa_cache_db_verify;

/* Lookup counters of a private database (mesa_cache_db_open_private) */
struct mesa_cache_db_stats {
   uint64_t hits;
   uint64_t misses;
   /* Reads the private path could not validate, answered by the shared one */
   uint64_t fallbacks;
   /* MESA_DISK_CACHE_DATABASE_VERIFY: lookups compared, mismatches */
   uint64_t verified;
   uint64_t verify_mismatches;
};

struct mesa_cache_db {
   struct hash_table_u64 *index_db;
   struct mesa_cache_db_file cache;
   struct mesa_cache_db_file index;
   uint64_t max_cache_size;
   simple_mtx_t flock_mtx;
   void *mem_ctx;
   uint64_t uuid;
   bool alive;

   /* Private mode: no other cooperating process uses the files (the owner
    * holds the directory's lifetime lock). The files stay open; reads look
    * the entry up in memory under a shared rwlock and pread it outside of
    * it; hits keep their access time in memory until close or a reload;
    * everything else takes the rwlock exclusively plus the file locks. */
   bool private_mode;
   bool atime_dirty;
   /* fileno of the files, read without the FILE lock fileno() takes */
   int cache_fd;
   int index_fd;
   struct u_rwlock rwlock;
   struct mesa_cache_db_verify *verify;
   struct mesa_cache_db_stats stats;
};

#if DETECT_OS_WINDOWS == 0
bool
mesa_cache_db_open(struct mesa_cache_db *db, const char *cache_path);

/* Like mesa_cache_db_open, for a caller that holds an exclusive lock which
 * every cooperating user of cache_path takes first. verify: also read every
 * lookup through separate file handles and a separate index and compare the
 * bytes (counted in db->stats, mismatches printed). */
bool
mesa_cache_db_open_private(struct mesa_cache_db *db, const char *cache_path,
                           bool verify);

/* Whether an entry with this key's hash is stored (no blob read) */
bool
mesa_cache_db_has_entry(struct mesa_cache_db *db,
                        const uint8_t *cache_key_160bit);

void
mesa_cache_db_close(struct mesa_cache_db *db);

void
mesa_cache_db_set_size_limit(struct mesa_cache_db *db,
                             uint64_t max_cache_size);

unsigned int
mesa_cache_db_file_entry_size(void);

void *
mesa_cache_db_read_entry(struct mesa_cache_db *db,
                         const uint8_t *cache_key_160bit,
                         size_t *size);

bool
mesa_cache_db_entry_write(struct mesa_cache_db *db,
                          const uint8_t *cache_key_160bit,
                          const void *blob, size_t blob_size);

bool
mesa_cache_db_entry_remove(struct mesa_cache_db *db,
                           const uint8_t *cache_key_160bit);

bool
mesa_db_wipe_path(const char *cache_path);

bool
mesa_cache_db_has_space(struct mesa_cache_db *db, size_t blob_size);

double
mesa_cache_db_eviction_score(struct mesa_cache_db *db);
#else
static inline bool
mesa_cache_db_open(struct mesa_cache_db *db, const char *cache_path)
{
   return false;
}

static inline bool
mesa_cache_db_open_private(struct mesa_cache_db *db, const char *cache_path,
                           bool verify)
{
   return false;
}

static inline bool
mesa_cache_db_has_entry(struct mesa_cache_db *db,
                        const uint8_t *cache_key_160bit)
{
   return false;
}

static inline void
mesa_cache_db_close(struct mesa_cache_db *db)
{
}

static inline void
mesa_cache_db_set_size_limit(struct mesa_cache_db *db,
                             uint64_t max_cache_size)
{
}

static inline unsigned int
mesa_cache_db_file_entry_size(void)
{
   return 0;
}

static inline void *
mesa_cache_db_read_entry(struct mesa_cache_db *db,
                         const uint8_t *cache_key_160bit,
                         size_t *size)
{
   return NULL;
}

static inline bool
mesa_cache_db_entry_write(struct mesa_cache_db *db,
                          const uint8_t *cache_key_160bit,
                          const void *blob, size_t blob_size)
{
   return false;
}

static inline bool
mesa_cache_db_entry_remove(struct mesa_cache_db *db,
                           const uint8_t *cache_key_160bit)
{
   return false;
}

static inline bool
mesa_db_wipe_path(const char *cache_path)
{
   return false;
}

static inline bool
mesa_cache_db_has_space(struct mesa_cache_db *db, size_t blob_size)
{
   return false;
}

static inline double
mesa_cache_db_eviction_score(struct mesa_cache_db *db)
{
   return 0;
}
#endif /* DETECT_OS_WINDOWS */

#ifdef __cplusplus
}
#endif

#endif /* MESA_CACHE_DB_H */
