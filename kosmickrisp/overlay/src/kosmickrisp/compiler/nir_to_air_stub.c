/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#include "nir_to_air.h"

__thread const uint64_t *nir_stop_mark;

/* Built without the static LLVM the AIR emitter needs */
bool
nir_to_air_available(void)
{
   return false;
}

bool
nir_to_air(struct nir_shader *nir, const struct nir_to_air_options *options,
           struct nir_to_air_result *result)
{
   (void)nir;
   (void)options;
   result->metallib = NULL;
   result->size = 0;
   result->reason = "no AIR emitter in this build";
   result->detail[0] = '\0';
   return false;
}
