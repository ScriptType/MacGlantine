/*
 * Copyright © 2021 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifdef HAVE_COMPRESSION

#include <assert.h>
#include <string.h>

#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

/* Ensure that zlib uses 'const' in 'z_const' declarations. */
#ifndef ZLIB_CONST
#define ZLIB_CONST
#endif

#ifdef HAVE_ZLIB
#include "zlib.h"
#endif

#ifdef HAVE_ZSTD
#include "zstd.h"
#endif

#ifdef __APPLE__
#include <compression.h>
#endif

#include "util/compress.h"
#include "util/perf/cpu_trace.h"
#include "macros.h"

/* 3 is the recomended level, with 22 as the absolute maximum */
#define ZSTD_COMPRESSION_LEVEL 3

#ifdef __APPLE__
/* macOS 27's LZMESH (libcompression buffer API): about zlib-9's size at a
 * fraction of its encode time and half its decode time on shader cache
 * records. The records carry no codec tag; util_compress_format_id puts the
 * codec into the disk cache keys instead. */
static bool
util_compress_lzmesh(void)
{
   /* A cached OS version check: no lazy state of our own */
   if (__builtin_available(macOS 27.0, *))
      return true;
   return false;
}

/* An LZMESH record is the uncompressed size (uint32_t, little endian) and
 * the LZMESH stream. The buffer decoder cannot tell a stream that decodes to
 * more than the output buffer from one that fits exactly, and the disk
 * cache's CRC covers the compressed bytes but not its own uncompressed size
 * field: the prefix, inside the CRC, must match the size the caller expects. */
#define LZMESH_PREFIX sizeof(uint32_t)

/* No documented worst case: generous, checked by the encoder (it returns 0
 * when the output does not fit; 6 bytes over the input on random data) */
static size_t
util_compress_lzmesh_bound(size_t in_data_size)
{
   return LZMESH_PREFIX + in_data_size + in_data_size / 8 + 4096;
}

static size_t
util_compress_lzmesh_encode(const uint8_t *in_data, size_t in_data_size,
                            uint8_t *out_data, size_t out_buff_size)
{
   const uint32_t size = in_data_size;
   size_t ret;

   if (size != in_data_size || out_buff_size <= LZMESH_PREFIX)
      return 0;

   memcpy(out_data, &size, LZMESH_PREFIX);
   ret = compression_encode_buffer(out_data + LZMESH_PREFIX,
                                   out_buff_size - LZMESH_PREFIX, in_data,
                                   in_data_size, NULL, COMPRESSION_LZMESH);
   return ret ? LZMESH_PREFIX + ret : 0;
}

static bool
util_compress_lzmesh_decode(const uint8_t *in_data, size_t in_data_size,
                            uint8_t *out_data, size_t out_data_size)
{
   uint32_t size;

   if (in_data_size <= LZMESH_PREFIX)
      return false;

   memcpy(&size, in_data, LZMESH_PREFIX);
   if (size != out_data_size)
      return false;

   /* An empty input encodes to a non-empty stream that decodes to nothing */
   return compression_decode_buffer(out_data, out_data_size,
                                    in_data + LZMESH_PREFIX,
                                    in_data_size - LZMESH_PREFIX, NULL,
                                    COMPRESSION_LZMESH) == out_data_size;
}
#endif

unsigned
util_compress_format_id(void)
{
#ifdef __APPLE__
   if (util_compress_lzmesh())
      return 1;
#endif
   return 0;
}

size_t
util_compress_max_compressed_len(size_t in_data_size)
{
#ifdef __APPLE__
   if (util_compress_lzmesh())
      return util_compress_lzmesh_bound(in_data_size);
#endif
#ifdef HAVE_ZSTD
   /* from the zstd docs (https://facebook.github.io/zstd/zstd_manual.html):
    * compression runs faster if `dstCapacity` >= `ZSTD_compressBound(srcSize)`.
    */
   return ZSTD_compressBound(in_data_size);
#elif defined(HAVE_ZLIB)
   /* From https://zlib.net/zlib_tech.html:
    *
    *    "In the worst possible case, where the other block types would expand
    *    the data, deflation falls back to stored (uncompressed) blocks. Thus
    *    for the default settings used by deflateInit(), compress(), and
    *    compress2(), the only expansion is an overhead of five bytes per 16 KB
    *    block (about 0.03%), plus a one-time overhead of six bytes for the
    *    entire stream."
    */
   size_t num_blocks = (in_data_size + 16383) / 16384; /* round up blocks */
   return in_data_size + 6 + (num_blocks * 5);
#else
   STATIC_ASSERT(false);
#endif
}

/* Compress data and return the size of the compressed data */
size_t
util_compress_deflate(const uint8_t *in_data, size_t in_data_size,
                      uint8_t *out_data, size_t out_buff_size)
{
   MESA_TRACE_FUNC();
#ifdef __APPLE__
   if (util_compress_lzmesh())
      return util_compress_lzmesh_encode(in_data, in_data_size, out_data,
                                         out_buff_size);
#endif
#ifdef HAVE_ZSTD
   size_t ret = ZSTD_compress(out_data, out_buff_size, in_data, in_data_size,
                              ZSTD_COMPRESSION_LEVEL);
   if (ZSTD_isError(ret))
      return 0;

   return ret;
#elif defined(HAVE_ZLIB)
   size_t compressed_size = 0;

   /* allocate deflate state */
   z_stream strm;
   strm.zalloc = Z_NULL;
   strm.zfree = Z_NULL;
   strm.opaque = Z_NULL;
   strm.next_in = in_data;
   strm.next_out = out_data;
   strm.avail_in = in_data_size;
   strm.avail_out = out_buff_size;

   int ret = deflateInit(&strm, Z_BEST_COMPRESSION);
   if (ret != Z_OK) {
       (void) deflateEnd(&strm);
       return 0;
   }

   /* compress until end of in_data */
   ret = deflate(&strm, Z_FINISH);

   /* stream should be complete */
   assert(ret == Z_STREAM_END);
   if (ret == Z_STREAM_END) {
       compressed_size = strm.total_out;
   }

   /* clean up and return */
   (void) deflateEnd(&strm);
   return compressed_size;
#else
   STATIC_ASSERT(false);
# endif
}

bool util_compress_time_inflate;
__thread uint64_t util_compress_inflate_ns;

static bool
util_compress_inflate_impl(const uint8_t *in_data, size_t in_data_size,
                           uint8_t *out_data, size_t out_data_size);

/**
 * Decompresses data, returns true if successful.
 */
bool
util_compress_inflate(const uint8_t *in_data, size_t in_data_size,
                      uint8_t *out_data, size_t out_data_size)
{
   if (likely(!p_atomic_read_relaxed(&util_compress_time_inflate)))
      return util_compress_inflate_impl(in_data, in_data_size, out_data,
                                        out_data_size);

   const int64_t t0 = os_time_get_nano();
   const bool ok = util_compress_inflate_impl(in_data, in_data_size, out_data,
                                              out_data_size);
   util_compress_inflate_ns += os_time_get_nano() - t0;
   return ok;
}

static bool
util_compress_inflate_impl(const uint8_t *in_data, size_t in_data_size,
                           uint8_t *out_data, size_t out_data_size)
{
   MESA_TRACE_FUNC();
#ifdef __APPLE__
   if (util_compress_lzmesh())
      return util_compress_lzmesh_decode(in_data, in_data_size, out_data,
                                         out_data_size);
#endif
#ifdef HAVE_ZSTD
   size_t ret = ZSTD_decompress(out_data, out_data_size, in_data, in_data_size);
   return !ZSTD_isError(ret);
#elif defined(HAVE_ZLIB)
   z_stream strm;

   /* allocate inflate state */
   strm.zalloc = Z_NULL;
   strm.zfree = Z_NULL;
   strm.opaque = Z_NULL;
   strm.next_in = in_data;
   strm.avail_in = in_data_size;
   strm.next_out = out_data;
   strm.avail_out = out_data_size;

   int ret = inflateInit(&strm);
   if (ret != Z_OK)
      return false;

   ret = inflate(&strm, Z_NO_FLUSH);
   assert(ret != Z_STREAM_ERROR);  /* state not clobbered */

   /* Unless there was an error we should have decompressed everything in one
    * go as we know the uncompressed file size.
    */
   if (ret != Z_STREAM_END) {
      (void)inflateEnd(&strm);
      return false;
   }
   assert(strm.avail_out == 0);

   /* clean up and return */
   (void)inflateEnd(&strm);
   return true;
#else
   STATIC_ASSERT(false);
#endif
}

#endif
