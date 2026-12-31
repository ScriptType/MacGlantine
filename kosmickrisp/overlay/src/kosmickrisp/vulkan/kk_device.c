/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_device.h"

#include "kk_buffer.h"
#include "kk_buffer_view.h"
#include "kk_cmd_buffer.h"
#include "kk_diag.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_image_view.h"
#include "kk_instance.h"
#include "kk_physical_device.h"
#include "kk_shader.h"
#include "kk_stats.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_device.h"
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/compiler/nir_to_msl.h"
#include "kosmickrisp/compiler/nir_to_air.h"

#include "kk_dispatch_cmd.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"

#include "util/compress.h"
#include "util/disk_cache.h"
#include "util/disk_cache_os.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "vulkan/wsi/wsi_common.h"
#include "vk_pipeline_cache.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct kk_mtl_compiler {
   mtl_compiler *handle;
   uint32_t refcount;
   /* The archive cache it records into (a reference): kept until the
    * compiler's last user is gone, so its serializer always has a cache
    * that writes and gates it */
   mtl_pso_cache *pso_cache;
};

static struct hash_table compilers_ht;
static simple_mtx_t compilers_ht_lock;
static once_flag compilers_ht_once = ONCE_FLAG_INIT;

static void
kk_init_compiler_table()
{
   _mesa_pointer_hash_table_init(&compilers_ht, NULL);
   simple_mtx_init(&compilers_ht_lock, mtx_plain);
}

/* KK_WORKAROUND_11 (macOS 26): one MTL4Compiler per MTLDevice, shared by
 * all its devices, whose serializer records into the cache of the device
 * that created it. A device of another archive directory (namespace)
 * cannot have a compiler of its own, so it has no cache of its own either:
 * it writes no archives, recipes or compactions of its namespace, and its
 * pipeline states are looked up in and recorded into the shared
 * compiler's cache, so they end up in the other namespace's archives.
 * Pollution only: entries are found by their full descriptor, so they
 * cost that namespace space but never give a wrong hit. Strict isolation
 * would need a second compiler. On macOS 27 every device has compilers of
 * its own. */
static void
kk_warn_shared_namespace(void)
{
   static bool warned;
   if (!p_atomic_xchg(&warned, true))
      fprintf(stderr, "KK: the shared compiler (macOS 26) records into another pipeline archive namespace: "
                      "this device creates no archives of its own, its pipeline states go into that "
                      "namespace's archives\n");
}

static mtl_compiler *
kk_acquire_compiler(struct kk_device *dev)
{
   /* KK_WORKAROUND_11 */
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (pdev->settings.disabled_workarounds & BITFIELD64_BIT(11)) {
      return mtl_new_compiler(dev->mtl_handle, dev->pso_cache);
   }

   call_once(&compilers_ht_once, kk_init_compiler_table);
   simple_mtx_lock(&compilers_ht_lock);

   struct hash_entry *ent =
      _mesa_hash_table_search(&compilers_ht, dev->mtl_handle);

   struct kk_mtl_compiler *compiler;
   if (ent == NULL) {
      compiler = ralloc(NULL, struct kk_mtl_compiler);
      if (compiler == NULL) {
         simple_mtx_unlock(&compilers_ht_lock);
         return NULL;
      }

      compiler->handle = mtl_new_compiler(dev->mtl_handle, dev->pso_cache);
      if (compiler->handle == NULL) {
         ralloc_free(compiler);
         simple_mtx_unlock(&compilers_ht_lock);
         return NULL;
      }

      compiler->refcount = 1;
      compiler->pso_cache = dev->pso_cache ? mtl_pso_cache_ref(dev->pso_cache) : NULL;
      _mesa_hash_table_insert(&compilers_ht, dev->mtl_handle, compiler);
   } else {
      compiler = ent->data;
      compiler->refcount++;
      /* kk_warn_shared_namespace. kk_acquire_pso_cache loads no cache
       * then, unless the compiler was created after it looked. */
      if (dev->pso_cache && dev->pso_cache != compiler->pso_cache) {
         kk_warn_shared_namespace();
         mtl_pso_cache_release(dev->pso_cache);
         dev->pso_cache = NULL;
      }
   }

   simple_mtx_unlock(&compilers_ht_lock);
   return compiler->handle;
}

static void
kk_create_extra_compilers(struct kk_device *dev)
{
   dev->mtl_compilers[0] = dev->mtl_compiler_handle;
   dev->mtl_compiler_count = 1;

   /* KK_WORKAROUND_11: with the workaround active all devices share a single
    * compiler, so there is nothing to spread the work over. */
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(11)))
      return;

   /* MESA_KK_COMPILER_POOL=<n> caps the pool (1 = single shared compiler). */
   const unsigned max_compilers =
      CLAMP(debug_get_num_option("MESA_KK_COMPILER_POOL", KK_MAX_COMPILERS), 1,
            KK_MAX_COMPILERS);

   /* Failing to create extra compilers is not fatal, we just use fewer. */
   while (dev->mtl_compiler_count < max_compilers) {
      mtl_compiler *compiler = mtl_new_compiler(dev->mtl_handle, dev->pso_cache);
      if (compiler == NULL)
         break;
      dev->mtl_compilers[dev->mtl_compiler_count++] = compiler;
   }
}

mtl_compiler *
kk_device_get_compiler(struct kk_device *dev)
{
   if (dev->mtl_compiler_count <= 1)
      return dev->mtl_compiler_handle;

   uint32_t index = p_atomic_inc_return(&dev->mtl_compiler_next);
   return dev->mtl_compilers[index % dev->mtl_compiler_count];
}

static void
kk_release_compiler(struct kk_device *dev)
{
   /* Index 0 is mtl_compiler_handle, released below */
   for (uint32_t i = 1u; i < dev->mtl_compiler_count; ++i)
      mtl_release(dev->mtl_compilers[i]);
   dev->mtl_compiler_count = 0;

   /* KK_WORKAROUND_11 */
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (pdev->settings.disabled_workarounds & BITFIELD64_BIT(11)) {
      mtl_release(dev->mtl_compiler_handle);
      return;
   }

   simple_mtx_lock(&compilers_ht_lock);

   mtl_pso_cache *pso_cache = NULL;
   struct hash_entry *ent =
      _mesa_hash_table_search(&compilers_ht, dev->mtl_handle);
   if (ent != NULL) {
      struct kk_mtl_compiler *compiler = ent->data;
      --compiler->refcount;

      if (compiler->refcount == 0) {
         _mesa_hash_table_remove(&compilers_ht, ent);
         mtl_release(compiler->handle);
         pso_cache = compiler->pso_cache;
         ralloc_free(compiler);
      }
   }

   simple_mtx_unlock(&compilers_ht_lock);

   /* After the compiler: nothing records into it any more. Unlocked, the
    * flush may take seconds */
   if (pso_cache) {
      mtl_pso_cache_flush(pso_cache);
      mtl_pso_cache_release(pso_cache);
   }
}

DERIVE_HASH_TABLE(mtl_sampler_packed);

/* Null texture select: layout of dummy texture index i, see
 * kk_null_tex_index */
static struct kk_image_layout
kk_null_tex_layout(unsigned i)
{
   static const enum mtl_texture_type types[KK_NULL_TEX_KINDS] = {
      MTL_TEXTURE_TYPE_2D,   MTL_TEXTURE_TYPE_2D_ARRAY,  MTL_TEXTURE_TYPE_3D,
      MTL_TEXTURE_TYPE_CUBE, MTL_TEXTURE_TYPE_CUBE_ARRAY,
   };
   /* RGBA so that every component, alpha too, reads 0 as a null descriptor
    * must: a format without alpha would read alpha 1 */
   static const enum mtl_pixel_format formats[KK_NULL_TEX_TYPES] = {
      MTL_PIXEL_FORMAT_R8G8B8A8_UNORM,
      MTL_PIXEL_FORMAT_R8G8B8A8_SINT,
      MTL_PIXEL_FORMAT_R8G8B8A8_UINT,
   };
   enum mtl_texture_type type = types[i / KK_NULL_TEX_TYPES];
   return (struct kk_image_layout){
      .width_px = 2,
      .height_px = 2,
      .depth_px = type == MTL_TEXTURE_TYPE_3D ? 2 : 1,
      .layers = 1,
      .type = type,
      .sample_count_sa = 1,
      .levels = 1,
      .usage = MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_SHADER_WRITE,
      .format.mtl = formats[i % KK_NULL_TEX_TYPES],
   };
}

/* Null texture select: one zeroed BO with the resource IDs of the dummy
 * textures and the dummy sampler's index first, then the textures */
static VkResult
kk_init_null_textures(struct kk_device *dev)
{
   uint64_t size_B[KK_NULL_TEX_COUNT], offset_B[KK_NULL_TEX_COUNT];
   uint64_t total_B = (KK_NULL_TEX_SAMPLER + 1) * sizeof(uint64_t);
   uint64_t max_align_B = 8;
   for (unsigned i = 0; i < KK_NULL_TEX_COUNT; i++) {
      struct kk_image_layout layout = kk_null_tex_layout(i);
      uint64_t align_B;
      mtl_heap_texture_size_and_align_with_descriptor(dev->mtl_handle, &layout,
                                                      &size_B[i], &align_B);
      offset_B[i] = align64(total_B, align_B);
      total_B = offset_B[i] + size_B[i];
      max_align_B = MAX2(max_align_B, align_B);
   }
   /* Then the zero bytes null buffer descriptors point at (kk_buffer.h) */
   const uint64_t null_buffer_B = align64(total_B, 256);
   total_B = null_buffer_B + KK_NULL_BUFFER_SIZE;
#ifdef KK_DIAG
   const uint64_t diag_B = align64(total_B, 16);
   total_B = diag_B + KK_DIAG_FLAT_COUNTERS * sizeof(uint32_t);
#endif

   VkResult result = kk_alloc_bo(dev, &dev->vk.base, total_B, max_align_B,
                                 &dev->null_tex_bo);
   if (result != VK_SUCCESS)
      return result;
   kk_bo_set_label(dev->null_tex_bo, "kk null textures");
   memset(dev->null_tex_bo->cpu, 0, total_B);

   uint64_t *ids = dev->null_tex_bo->cpu;
   for (unsigned i = 0; i < KK_NULL_TEX_COUNT; i++) {
      struct kk_image_layout layout = kk_null_tex_layout(i);
      dev->null_tex[i] = mtl_new_texture_with_descriptor(
         dev->null_tex_bo->mtl_handle, &layout, offset_B[i]);
      if (!dev->null_tex[i])
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      kk_device_add_texture_to_residency_set(dev, dev->null_tex[i]);
      ids[i] = mtl_texture_get_gpu_resource_id(dev->null_tex[i]);
      if (!ids[i])
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   const struct mtl_sampler_packed nearest = {
      .mode_u = MTL_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .mode_v = MTL_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .mode_w = MTL_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .border_color = MTL_SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK,
      .min_filter = MTL_SAMPLER_MIN_MAG_FILTER_NEAREST,
      .mag_filter = MTL_SAMPLER_MIN_MAG_FILTER_NEAREST,
      .mip_filter = MTL_SAMPLER_MIP_FILTER_NEAREST,
      .reduction_mode = MTL_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
      .compare_func = MTL_COMPARE_FUNCTION_ALWAYS,
      .min_lod = 0.0f,
      .max_lod = 0.0f,
      .max_anisotropy = 1,
      .normalized_coordinates = true,
   };
   result = kk_sampler_heap_add(dev, nearest, &dev->null_sampler);
   if (result != VK_SUCCESS)
      return result;
   ids[KK_NULL_TEX_SAMPLER] = dev->null_sampler->index;
   dev->null_tex_ids = dev->null_tex_bo->gpu;
   dev->null_buffer_addr = dev->null_tex_bo->gpu + null_buffer_B;
#ifdef KK_DIAG
   dev->diag_flat_counters = dev->null_tex_bo->gpu + diag_B;
   kk_diag_flat_counters((uint32_t *)((char *)dev->null_tex_bo->cpu + diag_B));
#endif

   fprintf(stderr,
           "kk: null texture select: %u zero null textures and "
           "a nearest sampler (index %u, %" PRIu64 " B), null sampled/storage "
           "image reads select them instead of a branch\n",
           KK_NULL_TEX_COUNT, dev->null_sampler->index, total_B);
   return VK_SUCCESS;
}

static void
kk_destroy_null_textures(struct kk_device *dev)
{
   for (unsigned i = 0; i < KK_NULL_TEX_COUNT; i++) {
      if (dev->null_tex[i]) {
         kk_device_remove_texture_from_residency_set(dev, dev->null_tex[i]);
         mtl_release(dev->null_tex[i]);
         dev->null_tex[i] = NULL;
      }
   }
   if (dev->null_sampler)
      kk_sampler_heap_remove(dev, dev->null_sampler);
   dev->null_sampler = NULL;
#ifdef KK_DIAG
   kk_diag_flat_counters(NULL);
#endif
   if (dev->null_tex_bo)
      kk_destroy_bo(dev, dev->null_tex_bo);
   dev->null_tex_bo = NULL;
   dev->null_tex_ids = 0;
   dev->null_buffer_addr = 0;
}

static VkResult
kk_init_sampler_heap(struct kk_device *dev, struct kk_sampler_heap *h)
{
   h->ht = mtl_sampler_packed_table_create(NULL);
   if (!h->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   /* We optimistically size the table to fit the maximum number of samplers we
    * advertise. If this exceeds the hardware sampler limit, it is handled by
    * additional checks in `kk_sampler_heap_add_locked` */
   VkResult result = kk_query_table_init(dev, &h->table, MSL_MAX_SAMPLERS);

   if (result != VK_SUCCESS) {
      ralloc_free(h->ht);
      return result;
   }

   simple_mtx_init(&h->lock, mtx_plain);
   return VK_SUCCESS;
}

static void
kk_destroy_sampler_heap(struct kk_device *dev, struct kk_sampler_heap *h)
{
   struct hash_entry *entry = _mesa_hash_table_next_entry(h->ht, NULL);
   while (entry) {
      struct kk_rc_sampler *sampler = (struct kk_rc_sampler *)entry->data;
      mtl_release(sampler->handle);
      entry = _mesa_hash_table_next_entry(h->ht, entry);
   }
   kk_query_table_finish(dev, &h->table);
   ralloc_free(h->ht);
   simple_mtx_destroy(&h->lock);
}

static VkResult
kk_sampler_heap_add_locked(struct kk_device *dev, struct kk_sampler_heap *h,
                           struct mtl_sampler_packed desc,
                           struct kk_rc_sampler **out)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct hash_entry *ent = _mesa_hash_table_search(h->ht, &desc);
   if (ent != NULL) {
      *out = ent->data;

      assert((*out)->refcount != 0);
      (*out)->refcount++;

      return VK_SUCCESS;
   }

   /* Constrain to device max sampler count */
   if (h->ht->entries >= pdev->info.max_sampler_count)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   struct kk_rc_sampler *rc = ralloc(h->ht, struct kk_rc_sampler);
   if (!rc)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   mtl_sampler *handle = kk_sampler_create(dev, &desc);
   uint64_t gpu_id = handle ? mtl_sampler_get_gpu_resource_id(handle) : 0;
   /* Metal returns nil for a sampler it cannot create */
   if (!gpu_id) {
      if (handle)
         mtl_release(handle);
      ralloc_free(rc);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   uint32_t index;
   VkResult result = kk_query_table_add(dev, &h->table, gpu_id, &index);
   if (result != VK_SUCCESS) {
      mtl_release(handle);
      ralloc_free(rc);
      return result;
   }

   *rc = (struct kk_rc_sampler){
      .key = desc,
      .handle = handle,
      .refcount = 1,
      .index = index,
   };

   _mesa_hash_table_insert(h->ht, &rc->key, rc);
   *out = rc;

   return VK_SUCCESS;
}

VkResult
kk_sampler_heap_add(struct kk_device *dev, struct mtl_sampler_packed desc,
                    struct kk_rc_sampler **out)
{
   struct kk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   VkResult result = kk_sampler_heap_add_locked(dev, h, desc, out);
   simple_mtx_unlock(&h->lock);

   return result;
}

static void
kk_sampler_heap_remove_locked(struct kk_device *dev, struct kk_sampler_heap *h,
                              struct kk_rc_sampler *rc)
{
   assert(rc->refcount != 0);
   rc->refcount--;

   if (rc->refcount == 0) {
      mtl_release(rc->handle);
      kk_query_table_remove(dev, &h->table, rc->index);
      _mesa_hash_table_remove_key(h->ht, &rc->key);
      ralloc_free(rc);
   }
}

void
kk_sampler_heap_remove(struct kk_device *dev, struct kk_rc_sampler *rc)
{
   struct kk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   kk_sampler_heap_remove_locked(dev, h, rc);
   simple_mtx_unlock(&h->lock);
}

struct kk_library_key {
   unsigned char blake3[BLAKE3_KEY_LEN];
};

struct kk_cached_library {
   struct kk_library_key key;
   /* NULL while the thread that inserted the entry still compiles it */
   mtl_library *handle;
};

DERIVE_HASH_TABLE(kk_library_key);

/* mkdir -p */
static bool
kk_mkdir_p(char *path)
{
   for (char *p = path + 1;; p++) {
      if (*p != '/' && *p != '\0')
         continue;
      const char c = *p;
      *p = '\0';
      const bool ok = mkdir(path, 0755) == 0 || errno == EEXIST;
      *p = c;
      if (!ok)
         return false;
      if (c == '\0')
         return true;
   }
}

/* Newest mtime of dir and the files in it and in its subdirectories (the
 * per-game namespace dirs) */
static time_t
kk_dir_newest(const char *dir, int depth)
{
   struct stat st;
   time_t newest = stat(dir, &st) == 0 ? st.st_mtime : 0;
   DIR *d = opendir(dir);
   if (d == NULL)
      return newest;
   struct dirent *e;
   while ((e = readdir(d)) != NULL) {
      if (e->d_name[0] == '.')
         continue;
      char path[PATH_MAX];
      snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
      if (lstat(path, &st) != 0)
         continue;
      if (S_ISDIR(st.st_mode) && depth > 0)
         newest = MAX2(newest, kk_dir_newest(path, depth - 1));
      else
         newest = MAX2(newest, st.st_mtime);
   }
   closedir(d);
   return newest;
}

/* Removes the files in dir and in its subdirectories (one level: the
 * namespace dirs), then those and dir. use.lock goes last, just before
 * the rmdir: a process starting meanwhile waits on the one held by the
 * remover; one that comes later creates a new one, the rmdir fails and
 * the dir stays. */
static void
kk_remove_dir_tree(const char *dir, int depth)
{
   DIR *d = opendir(dir);
   if (d == NULL)
      return;
   struct dirent *e;
   while ((e = readdir(d)) != NULL) {
      if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") || !strcmp(e->d_name, "use.lock"))
         continue;
      char path[PATH_MAX];
      snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
      struct stat st;
      if (lstat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
         if (depth > 0)
            kk_remove_dir_tree(path, depth - 1);
      } else {
         unlink(path);
      }
   }
   closedir(d);
   char lock[PATH_MAX];
   snprintf(lock, sizeof(lock), "%s/use.lock", dir);
   unlink(lock);
   rmdir(dir);
}

/* For removing dir: its use.lock locked exclusively without waiting. The
 * fd, KK_USE_NONE when dir has none, -1 when a process uses dir or the
 * locked file is no longer the one at the path (a remover unlinked it) */
#define KK_USE_NONE (-2)
static int
kk_use_lock_exclusive(const char *dir)
{
   char lock[PATH_MAX];
   snprintf(lock, sizeof(lock), "%s/use.lock", dir);
   /* Not created here: that would make dir new */
   const int fd = open(lock, O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return errno == ENOENT ? KK_USE_NONE : -1;
   struct stat held, now;
   if (flock(fd, LOCK_EX | LOCK_NB) != 0 || fstat(fd, &held) != 0 || stat(lock, &now) != 0 ||
       held.st_dev != now.st_dev || held.st_ino != now.st_ino) {
      close(fd);
      return -1;
   }
   return fd;
}

/* Removes dir, the files in it and its namespace subdirectories when it
 * belongs to another OS build or was not written to for a week. Other
 * KK_PSO_ABI versions and the older per-driver-build directories, which
 * differ in the last part of the name, are often used side by side. Only
 * siblings of the current <binary id>_abi<N> dir come here, never the
 * namespace dirs inside it (kk_remove_unused_namespaces). */
static void
kk_remove_stale_dir(const char *dir, const char *name, const char *binary_id)
{
   const size_t os_len = strcspn(binary_id, "_");
   const bool same_os =
      strncmp(name, binary_id, os_len) == 0 && name[os_len] == '_';

   struct stat st;
   if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode))
      return;
   if (same_os && time(NULL) - kk_dir_newest(dir, 1) < 7 * 24 * 3600)
      return;

   /* Not while a process uses it or one of its namespaces: all their
    * use.locks held exclusively, then the age checked again */
   int fds[65];
   unsigned n = 0;
   bool busy = (fds[n++] = kk_use_lock_exclusive(dir)) == -1;
   DIR *d = busy ? NULL : opendir(dir);
   struct dirent *e;
   while (d && !busy && (e = readdir(d)) != NULL) {
      char path[PATH_MAX];
      snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
      if (e->d_name[0] == '.' || lstat(path, &st) != 0 || !S_ISDIR(st.st_mode))
         continue;
      /* More namespaces than that: kept */
      busy = n == ARRAY_SIZE(fds) || (fds[n++] = kk_use_lock_exclusive(path)) == -1;
   }
   if (d)
      closedir(d);
   if (!busy && (!same_os || time(NULL) - kk_dir_newest(dir, 1) >= 7 * 24 * 3600))
      kk_remove_dir_tree(dir, 1);
   for (unsigned i = 0; i < n; i++) {
      if (fds[i] >= 0)
         close(fds[i]);
   }
}

/* Removes the namespace dirs in the <binary id>_abi<N> dir, other than own
 * (NULL: the plain dir), not used for 60 days. A process using one holds
 * its use.lock shared (and touched it when it started); hits write
 * nothing, so the age alone does not tell. The age is checked again under
 * the exclusive lock: a process may have started meanwhile. */
static void
kk_remove_unused_namespaces(const char *dir, const char *own)
{
   DIR *d = opendir(dir);
   if (d == NULL)
      return;
   struct dirent *e;
   while ((e = readdir(d)) != NULL) {
      if (e->d_name[0] == '.' || (own && !strcmp(e->d_name, own)))
         continue;
      char path[PATH_MAX];
      snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
      struct stat st;
      if (lstat(path, &st) != 0 || !S_ISDIR(st.st_mode) ||
          time(NULL) - kk_dir_newest(path, 0) < 60 * 24 * 3600)
         continue;
      const int fd = kk_use_lock_exclusive(path);
      if (fd == -1)
         continue;
      if (time(NULL) - kk_dir_newest(path, 0) >= 60 * 24 * 3600)
         kk_remove_dir_tree(path, 0);
      if (fd >= 0)
         close(fd);
   }
   closedir(d);
}

/* "<OS build>_<Metal version>_<GPU architecture>", empty when unknown */
static void
kk_get_binary_id(struct kk_device *dev, char *id, size_t size)
{
   mtl_get_library_binary_id(dev->mtl_handle, id, size);
   /* It names a directory */
   for (char *p = id; *p; p++) {
      if (!isalnum((unsigned char)*p) && *p != '.' && *p != '-')
         *p = '_';
   }
}

/* Version of what a pipeline state archive entry means beyond the Metal
 * descriptor it is looked up with: the descriptor set, root table and MSL
 * interface conventions of the generated shaders. Bump it by hand when one
 * changes in a way a stale entry could still be found for; ordinary MSL
 * changes need no bump, they change the functions and so miss. */
#define KK_PSO_ABI 1

/* <shader cache dir>/kk_metal/<binary id>_abi<KK_PSO_ABI>/, created and
 * without stale temporary files. Driver rebuilds keep using it, only OS,
 * Metal, GPU or KK_PSO_ABI changes start a new one. Its siblings belong to
 * other OS, Metal, GPU or ABI versions (or, named <binary id>_<build sha>,
 * to older driver builds); those of other OS builds and unused ones are
 * removed. It holds the pipeline state archives and, without a disk cache,
 * the library binaries. */
static char *
kk_metal_cache_dir(const char *binary_id)
{
   const char *base = os_get_option("MESA_SHADER_CACHE_DIR");
   const char *suffix = "";
   if (base == NULL) {
      base = os_get_option("XDG_CACHE_HOME");
      suffix = "/mesa_shader_cache";
   }
   if (base == NULL) {
      base = os_get_option("HOME");
      suffix = "/.cache/mesa_shader_cache";
   }
   if (base == NULL)
      return NULL;

   char *root = ralloc_asprintf(NULL, "%s%s/kk_metal", base, suffix);
   char *dir = root ? ralloc_asprintf(root, "%s/%s_abi%u", root, binary_id,
                                      KK_PSO_ABI)
                    : NULL;
   if (dir == NULL || !kk_mkdir_p(dir)) {
      ralloc_free(root);
      return NULL;
   }

   /* The sweeps once per process and directory: the AIR self-test markers,
    * the device's binary directory and the rejected-library file all
    * resolve it at startup, and the temporary directory can be large */
   static simple_mtx_t swept_lock = SIMPLE_MTX_INITIALIZER;
   static char *swept;
   simple_mtx_lock(&swept_lock);
   const bool sweep = swept == NULL || strcmp(swept, dir) != 0;
   if (sweep) {
      free(swept);
      swept = strdup(dir);
   }
   simple_mtx_unlock(&swept_lock);
   if (!sweep) {
      ralloc_steal(NULL, dir);
      ralloc_free(root);
      return dir;
   }

   DIR *d = opendir(root);
   if (d) {
      const char *name = dir + strlen(root) + 1;
      struct dirent *e;
      while ((e = readdir(d)) != NULL) {
         if (e->d_name[0] != '.' && strcmp(e->d_name, name)) {
            char path[PATH_MAX];
            snprintf(path, sizeof(path), "%s/%s", root, e->d_name);
            kk_remove_stale_dir(path, e->d_name, binary_id);
         }
      }
      closedir(d);
   }

   mtl_remove_stale_cache_files(dir);

   ralloc_steal(NULL, dir);
   ralloc_free(root);
   return dir;
}

char *
kk_metal_cache_file(mtl_device *mtl, const char *name)
{
   char binary_id[192];
   mtl_get_library_binary_id(mtl, binary_id, sizeof(binary_id));
   for (char *p = binary_id; *p; p++) {
      if (!isalnum((unsigned char)*p) && *p != '.' && *p != '-')
         *p = '_';
   }
   if (!binary_id[0])
      return NULL;
   char *dir = kk_metal_cache_dir(binary_id);
   if (dir == NULL)
      return NULL;
   char *path = ralloc_asprintf(NULL, "%s/%s", dir, name);
   ralloc_free(dir);
   return path;
}

/* MESA_KK_PSO_ARCHIVE=0 or MESA_KK_BINCACHE=0 disables the pipeline state
 * archives, MESA_KK_PSO_ARCHIVE_INTERVAL sets how often (in seconds) newly
 * compiled pipeline states are written to a new archive. Before the device
 * creates its compilers, which record into the cache. */
static void
kk_acquire_pso_cache(struct kk_device *dev)
{
   if (!debug_get_bool_option("MESA_KK_BINCACHE", true) ||
       !debug_get_bool_option("MESA_KK_PSO_ARCHIVE", true))
      return;

   char binary_id[192];
   kk_get_binary_id(dev, binary_id, sizeof(binary_id));
   if (!binary_id[0])
      return;

   char *dir = kk_metal_cache_dir(binary_id);
   if (dir == NULL)
      return;

   /* Fast math (kk_shader.c): its pipeline states never share archives
    * with the exact ones of older builds: <namespace>.fm1 instead of the
    * namespace dir (_.fm1 in the plain dir without a namespace), a name the
    * namespace grammar cannot produce ('.'). Without that dir the run has
    * no archives. */
   static const char fm[] = ".fm1";

   /* MESA_KK_PSO_NAMESPACE=<name>: the archives (and everything that goes
    * with them) in a subdirectory of their own, one per game; read per
    * device, the application may change it between devices. The library
    * binary cache stays shared: it is keyed by the MSL. Lowercased, the
    * file system may not tell case apart; "index" is a file of the plain
    * dir. Otherwise invalid ones, and those that are not a directory once
    * created, use _.fm1 in the plain dir (no archives without it). Unused
    * namespace dirs are removed. */
   const char *ns = os_get_option("MESA_KK_PSO_NAMESPACE");
   bool namespaced = false;
   if (ns && *ns) {
      char name[65 + sizeof(fm)];
      size_t len = 0;
      bool valid = strlen(ns) < 65;
      for (const char *c = ns; valid && *c; c++) {
         valid = (*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'z') ||
                 (*c >= 'A' && *c <= 'Z') || *c == '_' || *c == '-';
         name[len++] = *c >= 'A' && *c <= 'Z' ? *c - 'A' + 'a' : *c;
      }
      name[len] = '\0';
      valid = valid && strcmp(name, "index") != 0;
      strcat(name, fm);

      char *sub = valid ? ralloc_asprintf(NULL, "%s/%s", dir, name) : NULL;
      struct stat st;
      if (sub && kk_mkdir_p(sub) && stat(sub, &st) == 0 && S_ISDIR(st.st_mode)) {
         kk_remove_unused_namespaces(dir, name);
         namespaced = true;
         ralloc_free(dir);
         dir = sub;
         mtl_remove_stale_cache_files(dir);
      } else {
         ralloc_free(sub);
         static bool warned;
         if (!p_atomic_xchg(&warned, true))
            fprintf(stderr, "KK: ignoring MESA_KK_PSO_NAMESPACE=%s: only [0-9A-Za-z_-], at most 64, not "
                            "\"index\", a directory\n", ns);
      }
   }
   if (!namespaced) {
      char own[1 + sizeof(fm)];
      snprintf(own, sizeof(own), "_%s", fm);
      char *sub = ralloc_asprintf(NULL, "%s/%s", dir, own);
      struct stat st;
      if (sub == NULL || !kk_mkdir_p(sub) || stat(sub, &st) != 0 || !S_ISDIR(st.st_mode)) {
         ralloc_free(sub);
         ralloc_free(dir);
         fprintf(stderr, "KK: no PSO archive dir of its own (fast math), archives off\n");
         return;
      }
      kk_remove_unused_namespaces(dir, own);
      ralloc_free(dir);
      dir = sub;
      mtl_remove_stale_cache_files(dir);
   }

   /* A shared compiler recording into another dir's cache (or none):
    * kk_acquire_compiler would drop this one, so it is not loaded */
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(11))) {
      call_once(&compilers_ht_once, kk_init_compiler_table);
      simple_mtx_lock(&compilers_ht_lock);
      struct hash_entry *ent = _mesa_hash_table_search(&compilers_ht, dev->mtl_handle);
      const struct kk_mtl_compiler *shared = ent ? ent->data : NULL;
      const bool other = shared && !mtl_pso_cache_in_dir(shared->pso_cache, dir);
      simple_mtx_unlock(&compilers_ht_lock);
      if (other) {
         kk_warn_shared_namespace();
         ralloc_free(dir);
         return;
      }
   }

   const unsigned interval =
      MAX2(debug_get_num_option("MESA_KK_PSO_ARCHIVE_INTERVAL", 30), 1);
   dev->pso_cache = mtl_pso_cache_acquire(dev->mtl_handle, dir, interval);
   ralloc_free(dir);
}

static void
kk_release_pso_cache(struct kk_device *dev)
{
   if (!dev->pso_cache)
      return;
   mtl_pso_cache_flush(dev->pso_cache);
   mtl_pso_cache_release(dev->pso_cache);
   dev->pso_cache = NULL;
}

static void kk_init_air_rejects(struct kk_device *dev);

static VkResult
kk_init_library_cache(struct kk_device *dev)
{
   struct kk_library_cache *cache = &dev->library_cache;

   cache->ht = kk_library_key_table_create(NULL);
   if (!cache->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (mtx_init(&cache->lock, mtx_plain) != thrd_success) {
      ralloc_free(cache->ht);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (cnd_init(&cache->compiled) != thrd_success) {
      mtx_destroy(&cache->lock);
      ralloc_free(cache->ht);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   cache->binary_id[0] = '\0';
   cache->disk_cache = NULL;
   cache->binary_dir = NULL;
   if (debug_get_bool_option("MESA_KK_BINCACHE", true)) {
      kk_get_binary_id(dev, cache->binary_id, sizeof(cache->binary_id));
      /* A binary only depends on the MSL, the compile options (both in the
       * library key) and the OS, Metal and GPU (binary_id), not on the
       * driver build: its own cache in <shader cache dir>/kosmickrisp_air
       * survives driver rebuilds and does not share the size limit with the
       * MSL. A disabled disk cache still exists, but stores nothing. */
      if (cache->binary_id[0] && disk_cache_enabled())
         cache->disk_cache =
            disk_cache_create_custom("kosmickrisp-air", cache->binary_id, 0,
                                     "kosmickrisp_air", UINT32_MAX);
      if (cache->binary_id[0] && cache->disk_cache == NULL) {
         cache->binary_dir = kk_metal_cache_dir(cache->binary_id);
         if (cache->binary_dir == NULL)
            cache->binary_id[0] = '\0';
      }
   }
   cache->air_rejected = NULL;
   cache->air_reject_path = NULL;
   if (kk_device_physical(dev)->air_compute)
      kk_init_air_rejects(dev);
   return VK_SUCCESS;
}

static void
kk_destroy_library_cache(struct kk_library_cache *cache)
{
   hash_table_foreach(cache->ht, entry) {
      struct kk_cached_library *lib = entry->data;
      if (lib->handle)
         mtl_release(lib->handle);
   }
   ralloc_free(cache->ht);
   /* Waits for pending stores */
   disk_cache_destroy(cache->disk_cache);
   ralloc_free(cache->binary_dir);
   ralloc_free(cache->air_rejected);
   ralloc_free(cache->air_reject_path);
   cnd_destroy(&cache->compiled);
   mtx_destroy(&cache->lock);
}

/* Where the binary of the library with this key is stored: a disk cache key
 * or, without a disk cache, a file name */
struct kk_library_binary_ref {
   cache_key key;
   char path[PATH_MAX];
};

static void
kk_library_binary_ref(struct kk_device *dev, const struct kk_library_key *key,
                      struct kk_library_binary_ref *ref)
{
   struct kk_library_cache *cache = &dev->library_cache;

   static const char version[] = "kk-air-v1";
   unsigned char hash[BLAKE3_KEY_LEN];
   blake3_hasher blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, version, sizeof(version));
   _mesa_blake3_update(&blake3_ctx, key->blake3, sizeof(key->blake3));
   _mesa_blake3_update(&blake3_ctx, cache->binary_id,
                       strlen(cache->binary_id));
   _mesa_blake3_final(&blake3_ctx, hash);

   if (cache->disk_cache) {
      disk_cache_compute_key(cache->disk_cache, hash, sizeof(hash),
                             ref->key);
   } else {
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_format(hex, hash);
      snprintf(ref->path, sizeof(ref->path), "%s/%s.metallib",
               cache->binary_dir, hex);
   }
}

static void *
kk_read_file(const char *path, size_t *size)
{
   int fd = open(path, O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return NULL;

   void *data = NULL;
   struct stat st;
   if (fstat(fd, &st) == 0 && st.st_size > 0) {
      data = malloc(st.st_size);
      if (data && read(fd, data, st.st_size) != st.st_size) {
         free(data);
         data = NULL;
      }
      *size = st.st_size;
   }
   close(fd);
   return data;
}

/* Library from a stored binary, NULL on a miss. A binary Metal rejects is
 * dropped. */
static mtl_library *
kk_load_library_binary(struct kk_device *dev,
                       const struct kk_library_binary_ref *ref)
{
   struct kk_library_cache *cache = &dev->library_cache;

   uint64_t t0 = kk_stat_time_begin();
#ifdef HAVE_COMPRESSION
   const uint64_t inflate0 =
      unlikely(kk_stats_enabled) ? util_compress_inflate_ns : 0;
#endif
   size_t size = 0;
   void *data = cache->disk_cache
                   ? disk_cache_get(cache->disk_cache, ref->key, &size)
                   : kk_read_file(ref->path, &size);
   const uint64_t t1 = kk_stat_time_begin();
   const bool has_data = data != NULL;
   mtl_library *library =
      has_data ? mtl_new_library_with_data(dev->mtl_handle, data, size) : NULL;
   if (unlikely(kk_stats_enabled)) {
      const uint64_t t2 = os_time_get_nano();
      kk_stat_add(KK_STAT_LIB_BINCACHE_GET_NS, t1 - t0);
      kk_stats_bincache_get_ns(t1 - t0);
#ifdef HAVE_COMPRESSION
      kk_stat_add(KK_STAT_LIB_BINCACHE_INFLATE_NS,
                  util_compress_inflate_ns - inflate0);
#endif
      if (has_data) {
         kk_stat_add(KK_STAT_LIB_BINCACHE_MTL_NS, t2 - t1);
         kk_stat_add(KK_STAT_LIB_BINCACHE_BYTES, size);
      }
   }

   if (library) {
      kk_stat_time_end(KK_STAT_LIB_BINCACHE_HITS, KK_STAT_LIB_BINCACHE_LOAD_US,
                       t0);
      return library;
   }

   kk_stat_inc(KK_STAT_LIB_BINCACHE_MISSES);
   /* The compiled library replaces it, but drop it in case that fails */
   if (data) {
      if (cache->disk_cache)
         disk_cache_remove(cache->disk_cache, ref->key);
      else
         unlink(ref->path);
   }
   return NULL;
}

enum kk_store {
   KK_STORE_FAILED,
   KK_STORE_DONE,
   /* Handed to the disk cache, which writes it later (or not) */
   KK_STORE_QUEUED,
};

/* Stores a metallib (takes data) */
static enum kk_store
kk_store_library_bytes(struct kk_device *dev,
                       const struct kk_library_binary_ref *ref, void *data,
                       size_t size, const void *tag)
{
   struct kk_library_cache *cache = &dev->library_cache;

   if (cache->disk_cache) {
      /* Takes ownership of data */
      disk_cache_put_nocopy(cache->disk_cache, ref->key, data, size, NULL);
      return KK_STORE_QUEUED;
   }

   /* Write a temporary file and rename it so that readers, including other
    * processes, never see a partial binary */
   char tmp[PATH_MAX];
   snprintf(tmp, sizeof(tmp), "%s/tmp-%d-%p", cache->binary_dir, getpid(),
            tag);
   bool ok = false;
   int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
   if (fd >= 0) {
      ok = write(fd, data, size) == (ssize_t)size;
      ok = close(fd) == 0 && ok;
      ok = ok && rename(tmp, ref->path) == 0;
      if (!ok)
         unlink(tmp);
   }
   free(data);
   if (!ok)
      kk_stat_inc(KK_STAT_LIB_BINCACHE_STORE_FAIL);
   return ok ? KK_STORE_DONE : KK_STORE_FAILED;
}

static enum kk_store
kk_store_library_binary(struct kk_device *dev,
                        const struct kk_library_binary_ref *ref,
                        mtl_library *library)
{
   size_t size = 0;
   void *data = mtl_library_serialize(library, &size);
   if (data == NULL) {
      kk_stat_inc(KK_STAT_LIB_BINCACHE_STORE_FAIL);
      return KK_STORE_FAILED;
   }
   return kk_store_library_bytes(dev, ref, data, size, library);
}

mtl_library *
kk_device_get_library(struct kk_device *dev, mtl_compiler *compiler,
                      const char *msl, enum mtl_math_mode math_mode,
                      enum mtl_math_floating_point_functions math_fp_fns)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   struct kk_library_cache *cache = &dev->library_cache;
   const enum mtl_language_version msl_version = pdev->info.msl_version;
   const size_t msl_size = strlen(msl);

   struct kk_library_key key;
   mtl_library_key(msl, msl_version, math_mode, math_fp_fns, key.blake3);

   const uint64_t pipe_t0 = kk_pipe_time_begin();

   /* Single flight: the first thread missing a key inserts an entry without
    * a handle and compiles; later threads with the same key wait for it
    * instead of compiling the same, possibly huge, source again. Different
    * keys compile concurrently since the lock is not held while compiling.
    * When the compile fails the entry is removed and a waiter retries. */
   struct kk_cached_library *owned = NULL;
   mtl_library *library = NULL;
   bool waited = false;

   mtx_lock(&cache->lock);
   for (;;) {
      struct hash_entry *ent = _mesa_hash_table_search(cache->ht, &key);
      if (ent == NULL) {
         owned = ralloc(cache->ht, struct kk_cached_library);
         if (owned) {
            owned->key = key;
            owned->handle = NULL;
            if (!_mesa_hash_table_insert(cache->ht, &owned->key, owned)) {
               ralloc_free(owned);
               owned = NULL;
            }
         }
         break;
      }

      struct kk_cached_library *lib = ent->data;
      if (lib->handle) {
         library = mtl_retain(lib->handle);
         break;
      }

      /* The entry may be gone when we wake up, so search again */
      waited = true;
      cnd_wait(&cache->compiled, &cache->lock);
   }
   mtx_unlock(&cache->lock);

   if (library) {
      kk_stat_inc(KK_STAT_LIB_HITS);
      if (waited)
         kk_stat_inc(KK_STAT_LIB_DEDUP_WAITS);
      /* Only the wait for another thread compiling it counts */
      kk_pipe_log_lib(KK_PIPE_LIB_HIT, waited ? pipe_t0 : 0);
      return library;
   }

   /* Without an entry (out of memory) compile uncached */
   const bool binaries = cache->binary_id[0] != '\0';
   struct kk_library_binary_ref binary;
   bool compiled = false;
   if (binaries) {
      kk_library_binary_ref(dev, &key, &binary);
      library = kk_load_library_binary(dev, &binary);
   }
   if (library == NULL) {
      uint64_t t0 = kk_stat_time_begin();
      library = mtl_new_library(compiler, msl, msl_version, math_mode,
                                math_fp_fns);
      kk_stat_time_end(KK_STAT_LIB_COMPILES, KK_STAT_LIB_COMPILE_US, t0);
      kk_stat_add(KK_STAT_LIB_SRC_BYTES, msl_size);
      compiled = library != NULL;
   }
   /* Before other threads get it: pipeline state recipes name it. A
    * compiled one keeps its MSL for them until its binary is stored; one
    * for the disk cache is queued for confirmation already, so recipes do
    * not store its MSL meanwhile. */
   if (library) {
      mtl_library_set_key(library, key.blake3, binaries && !compiled);
      if (binaries && compiled && cache->disk_cache && dev->pso_cache)
         mtl_library_binary_queued(library, dev->pso_cache);
   }

   if (owned) {
      mtx_lock(&cache->lock);
      if (library) {
         owned->handle = mtl_retain(library);
      } else {
         _mesa_hash_table_remove_key(cache->ht, &owned->key);
         ralloc_free(owned);
      }
      cnd_broadcast(&cache->compiled);
      mtx_unlock(&cache->lock);
   }

   /* After waking the waiters: they need the library, not its binary */
   if (binaries && compiled) {
      switch (kk_store_library_binary(dev, &binary, library)) {
      case KK_STORE_DONE:
         mtl_library_set_key(library, key.blake3, true);
         break;
      case KK_STORE_QUEUED:
         /* Queued for confirmation above; without archives no recipe needs
          * its MSL */
         if (!dev->pso_cache)
            mtl_library_set_key(library, key.blake3, true);
         break;
      case KK_STORE_FAILED:
         break;
      }
   }

   /* lib_us includes storing the binary: the create call waits for it */
   kk_pipe_log_lib(library && !compiled ? KK_PIPE_LIB_BINHIT : KK_PIPE_LIB_MISS,
                   pipe_t0);
   return library;
}

/* Library key of an AIR metallib: its own key space, never the key of an
 * MSL library */
static void
kk_air_library_key(const void *data, size_t size, struct kk_library_key *key)
{
   static const char version[] = "kk-direct-air";
   const uint32_t emitter = NIR_TO_AIR_VERSION;
   blake3_hasher ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, version, sizeof(version));
   _mesa_blake3_update(&ctx, &emitter, sizeof(emitter));
   _mesa_blake3_update(&ctx, data, size);
   _mesa_blake3_final(&ctx, key->blake3);
}

static uint32_t
kk_air_key_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h));
   return h;
}

static bool
kk_air_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, BLAKE3_KEY_LEN);
}

/* Loads the rejected-AIR list of this OS, Metal and GPU */
static void
kk_init_air_rejects(struct kk_device *dev)
{
   struct kk_library_cache *cache = &dev->library_cache;
   cache->air_rejected = _mesa_set_create(NULL, kk_air_key_hash, kk_air_key_equal);
   char binary_id[192];
   kk_get_binary_id(dev, binary_id, sizeof(binary_id));
   if (!binary_id[0] || !cache->air_rejected)
      return;
   char *dir = kk_metal_cache_dir(binary_id);
   if (dir == NULL)
      return;
   cache->air_reject_path =
      ralloc_asprintf(NULL, "%s/air-rejected-v%u", dir, NIR_TO_AIR_VERSION);
   ralloc_free(dir);
   size_t size = 0;
   uint8_t *data = cache->air_reject_path
                      ? kk_read_file(cache->air_reject_path, &size)
                      : NULL;
   for (size_t i = 0; data && i + BLAKE3_KEY_LEN <= size; i += BLAKE3_KEY_LEN) {
      uint8_t *key = ralloc_size(cache->air_rejected, BLAKE3_KEY_LEN);
      if (key) {
         memcpy(key, data + i, BLAKE3_KEY_LEN);
         _mesa_set_add(cache->air_rejected, key);
      }
   }
   free(data);
}

bool
kk_device_air_is_rejected(struct kk_device *dev, const void *data, size_t size)
{
   struct kk_library_cache *cache = &dev->library_cache;
   if (cache->air_rejected == NULL)
      return false;
   struct kk_library_key key;
   kk_air_library_key(data, size, &key);
   mtx_lock(&cache->lock);
   const bool rejected = _mesa_set_search(cache->air_rejected, key.blake3) != NULL;
   mtx_unlock(&cache->lock);
   return rejected;
}

void
kk_device_air_mark_rejected(struct kk_device *dev, const void *data, size_t size)
{
   struct kk_library_cache *cache = &dev->library_cache;
   if (cache->air_rejected == NULL)
      return;
   struct kk_library_key key;
   kk_air_library_key(data, size, &key);
   mtx_lock(&cache->lock);
   if (!_mesa_set_search(cache->air_rejected, key.blake3)) {
      uint8_t *k = ralloc_size(cache->air_rejected, BLAKE3_KEY_LEN);
      if (k) {
         memcpy(k, key.blake3, BLAKE3_KEY_LEN);
         _mesa_set_add(cache->air_rejected, k);
      }
      /* One append of a whole key: other processes see whole entries.
       * (Not the rejections of the MESA_KK_AIR_FORCE_REJECT test.) */
      if (cache->air_reject_path && !kk_device_physical(dev)->air_force_reject) {
         int fd = open(cache->air_reject_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
         if (fd >= 0) {
            if (write(fd, key.blake3, BLAKE3_KEY_LEN) != BLAKE3_KEY_LEN)
               mesa_logw("kk: could not record a rejected AIR library");
            close(fd);
         }
      }
   }
   mtx_unlock(&cache->lock);
}

mtl_library *
kk_device_get_air_library(struct kk_device *dev, const void *data, size_t size)
{
   struct kk_library_cache *cache = &dev->library_cache;

   struct kk_library_key key;
   kk_air_library_key(data, size, &key);

   const uint64_t pipe_t0 = kk_pipe_time_begin();
   mtl_library *library = NULL;
   mtx_lock(&cache->lock);
   struct hash_entry *ent = _mesa_hash_table_search(cache->ht, &key);
   if (ent && ((struct kk_cached_library *)ent->data)->handle)
      library = mtl_retain(((struct kk_cached_library *)ent->data)->handle);
   mtx_unlock(&cache->lock);
   if (library) {
      kk_stat_inc(KK_STAT_LIB_HITS);
      kk_pipe_log_lib(KK_PIPE_LIB_HIT, 0);
      return library;
   }

   void *copy = malloc(size);
   if (copy == NULL)
      return NULL;
   memcpy(copy, data, size);
   uint64_t t0 = kk_stat_time_begin();
   /* Takes copy */
   library = mtl_new_library_with_data(dev->mtl_handle, copy, size);
   kk_stat_time_end(KK_STAT_LIB_COMPILES, KK_STAT_LIB_COMPILE_US, t0);
   if (library == NULL)
      return NULL;

   const bool binaries = cache->binary_id[0] != '\0';
   mtl_library_set_key(library, key.blake3, false);
   if (binaries) {
      struct kk_library_binary_ref binary;
      kk_library_binary_ref(dev, &key, &binary);
      void *bytes = malloc(size);
      if (bytes) {
         memcpy(bytes, data, size);
         if (kk_store_library_bytes(dev, &binary, bytes, size, library) !=
             KK_STORE_FAILED)
            mtl_library_set_key(library, key.blake3, true);
      }
   }

   mtx_lock(&cache->lock);
   ent = _mesa_hash_table_search(cache->ht, &key);
   if (ent == NULL) {
      struct kk_cached_library *owned = ralloc(cache->ht, struct kk_cached_library);
      if (owned) {
         owned->key = key;
         owned->handle = mtl_retain(library);
         if (!_mesa_hash_table_insert(cache->ht, &owned->key, owned)) {
            mtl_release(owned->handle);
            ralloc_free(owned);
         }
      }
   }
   mtx_unlock(&cache->lock);

   struct kk_pipe_log *log = kk_pipe_log();
   if (log)
      log->air_libs++;
   kk_pipe_log_lib(KK_PIPE_LIB_MISS, pipe_t0);
   return library;
}

/* mtl_library_resolver: the library of a key from the library cache or its
 * binary */
static mtl_library *
kk_resolve_library(void *ctx, const uint8_t key[32])
{
   struct kk_device *dev = ctx;
   struct kk_library_cache *cache = &dev->library_cache;

   struct kk_library_key lib_key;
   memcpy(lib_key.blake3, key, sizeof(lib_key.blake3));

   mtl_library *library = NULL;
   mtx_lock(&cache->lock);
   struct hash_entry *ent = _mesa_hash_table_search(cache->ht, &lib_key);
   if (ent && ((struct kk_cached_library *)ent->data)->handle)
      library = mtl_retain(((struct kk_cached_library *)ent->data)->handle);
   mtx_unlock(&cache->lock);
   if (library || !cache->binary_id[0])
      return library;

   struct kk_library_binary_ref binary;
   kk_library_binary_ref(dev, &lib_key, &binary);
   library = kk_load_library_binary(dev, &binary);
   if (library)
      mtl_library_set_key(library, key, true);
   return library;
}

/* mtl_library_binary_check */
static bool
kk_library_binary_on_disk(void *ctx, const uint8_t *key)
{
   struct kk_device *dev = ctx;
   struct kk_library_cache *cache = &dev->library_cache;
   if (cache->disk_cache == NULL && cache->binary_dir == NULL)
      return false;

   struct kk_library_key lib_key;
   memcpy(lib_key.blake3, key, sizeof(lib_key.blake3));
   struct kk_library_binary_ref binary;
   kk_library_binary_ref(dev, &lib_key, &binary);
   /* Without a disk cache the binaries are files (kk_library_binary_ref) */
   if (cache->disk_cache == NULL) {
      struct stat st;
      return stat(binary.path, &st) == 0 && st.st_size > 0;
   }
   /* A multi-file cache: its file, without reading it. The AIR cache is a
    * database cache (disk_cache_create_custom): its index, without reading
    * the entry (disk_cache_has_key is only an in-memory hint the writes do
    * not set). Other kinds are read back. */
   if (cache->disk_cache->type == DISK_CACHE_MULTI_FILE) {
      char *filename = disk_cache_get_cache_filename(cache->disk_cache, binary.key);
      struct stat st;
      const bool ok = filename && stat(filename, &st) == 0 && st.st_size > 0;
      free(filename);
      return ok;
   }
   const uint64_t t0 = kk_stat_time_begin();
   bool found;
   if (cache->disk_cache->type == DISK_CACHE_DATABASE) {
      found = mesa_cache_db_multipart_has_entry(&cache->disk_cache->cache_db,
                                                binary.key);
   } else {
      size_t size = 0;
      void *data = disk_cache_get(cache->disk_cache, binary.key, &size);
      free(data);
      found = data != NULL;
   }
   if (unlikely(kk_stats_enabled)) {
      kk_stat_inc(KK_STAT_LIB_BINCHECK_READS);
      kk_stat_add(KK_STAT_LIB_BINCHECK_NS, os_time_get_nano() - t0);
   }
   return found;
}

/* Markers of kk_air_cache_quiesce, owned by the waiter and every pending
 * job: freed by the last of them, never while a job may still signal */
struct kk_air_markers {
   uint32_t refs;
   unsigned count;
   struct util_queue_fence fences[];
};

static void
kk_air_markers_unref(struct kk_air_markers *m)
{
   if (p_atomic_dec_zero(&m->refs)) {
      for (unsigned i = 0; i < m->count; i++)
         util_queue_fence_destroy(&m->fences[i]);
      free(m);
   }
}

static void
kk_air_marker_job(void *job, void *gdata, int thread_index)
{
}

/* After its fence was signalled */
static void
kk_air_marker_cleanup(void *job, void *gdata, int thread_index)
{
   kk_air_markers_unref(job);
}

/* Lets the AIR disk cache's queue take what is queued, for at most
 * timeout_ms. Not disk_cache_wait_for_idle: util_queue_finish could hang
 * for good on macOS (fixed in util/u_queue, see "util/queue: destroy the
 * finish barrier once"), and its wait is unbounded. One marker job per
 * thread instead: once each ran, everything queued before them was taken
 * by a worker (one may still be writing it). Binaries not on disk by the
 * last confirmation get their MSL stored. */
static void
kk_air_cache_quiesce(struct disk_cache *dc, unsigned timeout_ms)
{
   if (dc == NULL || !util_queue_is_initialized(&dc->cache_queue))
      return;
   struct util_queue *queue = &dc->cache_queue;

   mtx_lock(&queue->lock);
   const unsigned n = queue->num_threads;
   mtx_unlock(&queue->lock);
   /* No threads (after the atexit handler): nothing runs them */
   if (n == 0)
      return;
   struct kk_air_markers *m = calloc(1, sizeof(*m) + n * sizeof(m->fences[0]));
   if (m == NULL)
      return;
   m->count = n;
   /* The waiter's and one per job */
   m->refs = n + 1;
   for (unsigned i = 0; i < n; i++) {
      util_queue_fence_init(&m->fences[i]);
      util_queue_add_job(queue, m, &m->fences[i], kk_air_marker_job, kk_air_marker_cleanup, 0);
   }
   const int64_t deadline = os_time_get_nano() + (int64_t)timeout_ms * 1000000;
   bool done = true;
   for (unsigned i = 0; i < n && done; i++)
      done = util_queue_fence_wait_timeout(&m->fences[i], deadline);
   if (!done)
      fprintf(stderr, "KK: the shader binary cache did not take its queued writes within %u ms\n", timeout_ms);
   kk_air_markers_unref(m);
}

/* Starts (exiting: finishes) compacting the pipeline state archives */
static void
kk_compact_pso_cache(struct kk_device *dev, bool exiting)
{
   if (!dev->pso_cache)
      return;
   struct kk_physical_device *pdev = kk_device_physical(dev);
   const struct mtl_pso_compact_info info = {
      .cache = dev->pso_cache,
      .device = dev->mtl_handle,
      .compiler = dev->mtl_compiler_handle,
      /* KK_WORKAROUND_11 */
      .shared_compiler =
         !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(11)),
      .resolve = kk_resolve_library,
      .ctx = dev,
   };
   mtl_pso_cache_compact(&info, exiting);
}

static VkResult
kk_get_timestamp(struct vk_device *device, uint64_t *timestamp)
{
   struct kk_device *dev = container_of(device, struct kk_device, vk);

   uint64_t gpu_ns = mtl_device_get_gpu_timestamp(dev->mtl_handle);
   uint64_t frequency = mtl_device_timestamp_frequency(dev->mtl_handle);

   *timestamp =
      (uint64_t)(((unsigned __int128)gpu_ns * frequency) / 1000000000ull);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateDevice(VkPhysicalDevice physicalDevice,
                const VkDeviceCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   struct kk_device *dev;

   kk_stats_init();
   kk_record_init();

   dev = vk_zalloc2(&pdev->vk.instance->alloc, pAllocator, sizeof(*dev), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Fill the dispatch table we will expose to the users */
   dev->exposed_dispatch_table = kk_device_cmd_trampolines;
   vk_device_dispatch_table_from_entrypoints(&dev->exposed_dispatch_table,
                                             &kk_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dev->exposed_dispatch_table,
                                             &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &dev->exposed_dispatch_table, &vk_common_device_entrypoints, false);

   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &kk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &vk_common_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints, false);

   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table, pCreateInfo,
                           pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   dev->vk.shader_ops = &kk_device_shader_ops;
   dev->mtl_handle = pdev->mtl_dev_handle;
   dev->vk.command_buffer_ops = &kk_cmd_buffer_ops;
   dev->vk.command_dispatch_table = &dev->vk.dispatch_table;
   dev->vk.get_timestamp = kk_get_timestamp;

   kk_acquire_pso_cache(dev);

   /* Create a new Metal pipeline compiler for the device */
   dev->mtl_compiler_handle = kk_acquire_compiler(dev);
   if (dev->mtl_compiler_handle == NULL)
      goto fail_init;
   kk_create_extra_compilers(dev);

   kk_cmd_allocators_init(dev);

   /* We need to initialize the device residency set before any bo is created. */
   simple_mtx_init(&dev->residency_set.mutex, mtx_plain);
   dev->residency_set.handle = mtl_new_residency_set(dev->mtl_handle);
   if (dev->residency_set.handle == NULL)
      goto fail_compiler;
   dev->residency_set.host_imports = mtl_new_residency_set(dev->mtl_handle);
   if (dev->residency_set.host_imports == NULL)
      goto fail_host_imports;

   if (pCreateInfo->queueCreateInfoCount > 0) {
      result =
         kk_queue_init(dev, &dev->queue, &pCreateInfo->pQueueCreateInfos[0], 0);
      if (result != VK_SUCCESS)
         goto fail_vab_memory;
      dev->has_queue = true;
   }

   /* Default pipeline cache, so pipelines created without a VkPipelineCache
    * still go through the physical device's disk cache. */
   struct vk_pipeline_cache_create_info cache_info = {
      .weak_ref = true,
   };
   dev->vk.mem_cache = vk_pipeline_cache_create(&dev->vk, &cache_info, NULL);
   if (dev->vk.mem_cache == NULL) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_mem_cache;
   }

   result = kk_device_init_meta(dev);
   if (result != VK_SUCCESS)
      goto fail_pipeline_cache;

   result = kk_query_table_init(dev, &dev->occlusion_queries,
                                KK_MAX_OCCLUSION_QUERIES);
   if (result != VK_SUCCESS)
      goto fail_meta;

   result = kk_init_sampler_heap(dev, &dev->samplers);
   if (result != VK_SUCCESS)
      goto fail_query_table;

   /* Shaders read the dummies (null texture select): the device fails
    * without them */
   result = kk_init_null_textures(dev);
   if (result != VK_SUCCESS) {
      fprintf(stderr, "kk: null texture select: creating the null textures "
                      "failed, vkCreateDevice fails\n");
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto fail_null_textures;
   }

   result = kk_init_library_cache(dev);
   if (result != VK_SUCCESS)
      goto fail_null_textures;

   result = kk_device_init_lib(dev);
   if (result != VK_SUCCESS)
      goto fail_library_cache;

   if (pdev->settings.gpu_capture_immediately) {
      mtl_start_gpu_capture(dev->mtl_handle, pdev->settings.gpu_capture_dir);
      dev->gpu_capture_active = true;
   }

   /* The binary check first: the compaction's preflight asks it which
    * library binaries exist. After the archives were loaded and the
    * precompiled shaders built. */
   if (dev->pso_cache &&
       (dev->library_cache.disk_cache || dev->library_cache.binary_dir))
      mtl_pso_cache_set_binary_check(kk_library_binary_on_disk, dev);
   kk_compact_pso_cache(dev, false);

   kk_fold_probe_init(dev);
#ifdef KK_DIAG
   if (kk_diag_fold_now())
      dev->fold_mode = KK_FOLD_MODE_NOW;
#endif

   *pDevice = kk_device_to_handle(dev);

   return VK_SUCCESS;

fail_library_cache:
   kk_destroy_library_cache(&dev->library_cache);
fail_null_textures:
   kk_destroy_null_textures(dev);
   kk_destroy_sampler_heap(dev, &dev->samplers);
fail_query_table:
   kk_query_table_finish(dev, &dev->occlusion_queries);
fail_meta:
   kk_device_finish_meta(dev);
fail_pipeline_cache:
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
fail_mem_cache:
   if (dev->has_queue) {
      kk_queue_finish(dev, &dev->queue);
      dev->has_queue = false;
   }
fail_vab_memory:
   mtl_release(dev->residency_set.host_imports);
fail_host_imports:
   mtl_release(dev->residency_set.handle);
   simple_mtx_destroy(&dev->residency_set.mutex);
fail_compiler:
   kk_cmd_allocators_finish(dev);
   kk_release_compiler(dev);
fail_init:
   kk_release_pso_cache(dev);
   vk_device_finish(&dev->vk);
fail_alloc:
   vk_free(&dev->vk.alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, _device);

   if (!dev)
      return;

   /* A thread cancelled in here (the application gives a stop up) would leave
    * a lock behind that exit() needs. Its waits end after some seconds. */
   int cancel_state;
   pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);

   /* While the compiler and library cache it uses still exist */
   kk_compact_pso_cache(dev, true);
   /* Once, before the last confirmation of the queued binaries, bounded */
   kk_air_cache_quiesce(dev->library_cache.disk_cache, 2000);
   mtl_pso_cache_set_binary_check(NULL, dev);

   /* End capture before we start releasing resources. Otherwise, Metal capture
    * may run into issues. */
   if (dev->gpu_capture_active) {
      mtl_stop_gpu_capture();
   }

   /* Meta first since it may destroy Vulkan objects */
   kk_device_finish_meta(dev);
   kk_device_finish_lib(dev);
   kk_query_table_finish(dev, &dev->occlusion_queries);
   kk_destroy_null_textures(dev);
   kk_destroy_sampler_heap(dev, &dev->samplers);
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
   kk_destroy_library_cache(&dev->library_cache);

   /* Geometry heap */
   if (dev->heap)
      kk_destroy_bo(dev, dev->heap);

   if (dev->has_queue) {
      kk_queue_finish(dev, &dev->queue);
      dev->has_queue = false;
   }
   /* Waits for the completion handlers still to run, which also finish GPU
    * time sampling; the counter heap is released only after that. */
   kk_cmd_allocators_finish(dev);
   kk_gputime_device_finish(dev->mtl_handle);

   /* Release the residency set last once all BOs are released. */
   mtl_release(dev->residency_set.host_imports);
   mtl_release(dev->residency_set.handle);
   simple_mtx_destroy(&dev->residency_set.mutex);

   kk_release_compiler(dev);
   kk_release_pso_cache(dev);

   vk_device_finish(&dev->vk);

   vk_free(&dev->vk.alloc, dev);
   pthread_setcancelstate(cancel_state, NULL);
}

/* We need to implement this ourselves so we give the fake ones for vk_common_*
 * to work when executing actual commands */
static PFN_vkVoidFunction
kk_device_get_proc_addr(const struct kk_device *device, const char *name)
{
   if (device == NULL || name == NULL)
      return NULL;

   struct vk_instance *instance = device->vk.physical->instance;
   return vk_device_dispatch_table_get_if_supported(
      &device->exposed_dispatch_table, name, instance->app_info.api_version,
      &instance->enabled_extensions, &device->vk.enabled_extensions);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
kk_GetDeviceProcAddr(VkDevice _device, const char *pName)
{
   VK_FROM_HANDLE(kk_device, device, _device);
   return kk_device_get_proc_addr(device, pName);
}

void
kk_device_add_heap_to_residency_set(struct kk_device *dev, mtl_heap *heap)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_add_allocation(dev->residency_set.handle, heap);
   dev->residency_set.dirty = true;
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_remove_heap_from_residency_set(struct kk_device *dev, mtl_heap *heap)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_remove_allocation(dev->residency_set.handle, heap);
   dev->residency_set.dirty = true;
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_add_buffer_to_residency_set(struct kk_device *dev, mtl_buffer *buffer)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_add_allocation(dev->residency_set.handle, buffer);
   dev->residency_set.dirty = true;
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_remove_buffer_from_residency_set(struct kk_device *dev,
                                           mtl_buffer *buffer)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_remove_allocation(dev->residency_set.handle, buffer);
   dev->residency_set.dirty = true;
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_add_host_import_to_residency_set(struct kk_device *dev,
                                           mtl_buffer *buffer)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_add_allocation(dev->residency_set.host_imports, buffer);
   dev->residency_set.host_imports_dirty = true;
   simple_mtx_unlock(&dev->residency_set.mutex);
}

/* The caller frees the import: no submitted work uses it any more (Vulkan
 * requires that for vkFreeMemory), so the removal is committed now and the
 * wiring goes with the buffer instead of waiting for the next submit. */
void
kk_device_remove_host_import_from_residency_set(struct kk_device *dev,
                                                mtl_buffer *buffer)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_remove_allocation(dev->residency_set.host_imports, buffer);
   mtl_residency_set_commit(dev->residency_set.host_imports);
   simple_mtx_unlock(&dev->residency_set.mutex);
}

/* A heap in the set covers the resources placed in it, but not texture views
 * of them: Metal resolves a view to its parent texture, so the parent has to
 * be in a set itself for its views to count as resident. Every texture KK
 * creates views from is added here, on top of its heap.
 */
void
kk_device_add_texture_to_residency_set(struct kk_device *dev,
                                       mtl_texture *texture)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_add_allocation(dev->residency_set.handle, texture);
   dev->residency_set.dirty = true;
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_remove_texture_from_residency_set(struct kk_device *dev,
                                            mtl_texture *texture)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_remove_allocation(dev->residency_set.handle, texture);
   dev->residency_set.dirty = true;
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_make_resources_resident_locked(struct kk_device *dev)
{
   /* commit only applies the add/remove requests made since the last commit,
    * and the set stays attached to every queue, so Metal keeps it resident for
    * all submitted work. Without a change there is nothing to apply: skip both
    * calls instead of paying for them on every submit.
    */
   simple_mtx_assert_locked(&dev->residency_set.mutex);
   if (!dev->residency_set.dirty && !dev->residency_set.host_imports_dirty)
      return;

   const uint64_t t0 = unlikely(kk_stats_enabled) ? kk_stats_mono_ns() : 0;
   if (dev->residency_set.dirty) {
      mtl_residency_set_commit(dev->residency_set.handle);
      mtl_residency_set_request_residency(dev->residency_set.handle);
      dev->residency_set.dirty = false;
      kk_stat_inc(KK_STAT_RESIDENCY_COMMITS);
   }
   /* No requestResidency here: the queue makes imports resident for the work
    * that uses them, and frees their wiring with them. */
   if (dev->residency_set.host_imports_dirty) {
      mtl_residency_set_commit(dev->residency_set.host_imports);
      dev->residency_set.host_imports_dirty = false;
      kk_stat_inc(KK_STAT_RESIDENCY_IMPORT_COMMITS);
   }
   if (unlikely(kk_stats_enabled))
      kk_stat_add(KK_STAT_RESIDENCY_COMMIT_NS, kk_stats_mono_ns() - t0);
}

void
kk_device_make_resources_resident(struct kk_device *dev)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   kk_device_make_resources_resident_locked(dev);
   simple_mtx_unlock(&dev->residency_set.mutex);
}

enum mtl_stages
kk_enabled_stages(struct kk_device *dev)
{
   /* Check whether ray tracing or sparse are enabled when we support those. */
   enum mtl_stages stages = MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT |
                            MTL_STAGE_DISPATCH | MTL_STAGE_BLIT;
   /* Object and mesh shaders run in render encoders at their own stages:
    * barriers naming TASK/MESH_SHADER (or ALL_GRAPHICS) must reach them. */
   if (dev->vk.enabled_features.meshShader ||
       dev->vk.enabled_features.taskShader)
      stages |= MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
   return stages;
}

/* VK_EXT_debug_utils */
VKAPI_ATTR VkResult VKAPI_CALL
kk_SetDebugUtilsObjectNameEXT(VkDevice device,
                              const VkDebugUtilsObjectNameInfoEXT *pNameInfo)
{
   VkResult result = vk_common_SetDebugUtilsObjectNameEXT(device, pNameInfo);
   if (result != VK_SUCCESS)
      return result;

   if (pNameInfo->pObjectName == NULL)
      return result;

#define CASE(obj_type, kk_type, vk_type)                                       \
   case VK_OBJECT_TYPE_##obj_type: {                                           \
      VK_FROM_HANDLE(kk_type, obj, (vk_type)pNameInfo->objectHandle);          \
      kk_type##_set_label(obj, pNameInfo->pObjectName);                        \
      break;                                                                   \
   }

   switch (pNameInfo->objectType) {
      CASE(COMMAND_BUFFER, kk_cmd_buffer, VkCommandBuffer);
      CASE(COMMAND_POOL, kk_cmd_pool, VkCommandPool);
      CASE(DEVICE_MEMORY, kk_device_memory, VkDeviceMemory);
      CASE(BUFFER, kk_buffer, VkBuffer);
      CASE(BUFFER_VIEW, kk_buffer_view, VkBufferView);
      CASE(IMAGE, kk_image, VkImage);
      CASE(IMAGE_VIEW, kk_image_view, VkImageView);
      CASE(DESCRIPTOR_POOL, kk_descriptor_pool, VkDescriptorPool);
      /* TODO: it would be nice to label pipelines and shaders, but we don't
       * have easy access to the relevant vulkan runtime objects inside
       * kk_compile_shaders(), where the Metal objects are set up.
       */
   default:
      break;
   }
#undef CASE

   return VK_SUCCESS;
}
