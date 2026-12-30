/*
 * Copyright 2025 LunarG, Inc.
 * SPDX-License-Identifier: MIT
 */
#include "kk_debug.h"
#include "util/u_debug.h"

enum kk_debug kk_mesa_debug_flags = 0;

const struct debug_named_value debug_flags[] = {
   {"nir", KK_DEBUG_NIR},
   {"msl", KK_DEBUG_MSL},
   {"force_robustness", KK_DEBUG_FORCE_ROBUSTNESS},
   {"nosparseimage", KK_DEBUG_NO_SPARSE_IMAGE},
   {"nohmmahw", KK_DEBUG_NO_HMMA_HW},
   {"nohmmafwd", KK_DEBUG_NO_HMMA_FWD},
   {"hmmaprobe", KK_DEBUG_HMMA_PROBE},
   {"hmmaprobefail", KK_DEBUG_HMMA_PROBE_FAIL},
   {"hmmaprobefailfwd", KK_DEBUG_HMMA_PROBE_FAIL_FWD},
   {"gsfoldprobe", KK_DEBUG_GS_FOLD_PROBE},
   {"gsfoldprobefail", KK_DEBUG_GS_FOLD_PROBE_FAIL},
   {NULL, 0},
};

DEBUG_GET_ONCE_FLAGS_OPTION(mesa_kk_debug, "MESA_KK_DEBUG", debug_flags, 0);

enum kk_experimental kk_mesa_experimental_flags = 0;

const struct debug_named_value experimental_flags[] = {
   {"all", UINT64_MAX},
   {"custom_border", KK_EXPERIMENTAL_CUSTOM_BORDER},
   {"image_view_min_lod", KK_EXPERIMENTAL_IMAGE_VIEW_MIN_LOD},
   {"optimize_e5b9g9r9", KK_EXPERIMENTAL_OPTIMIZE_E5B9G9R9},
   {NULL, 0},
};

DEBUG_GET_ONCE_FLAGS_OPTION(mesa_kk_experimental, "MESA_KK_EXPERIMENTAL",
                            experimental_flags, 0);

void
kk_process_debug_variable(void)
{
   kk_mesa_debug_flags = debug_get_option_mesa_kk_debug();
   kk_mesa_experimental_flags = debug_get_option_mesa_kk_experimental();
}
