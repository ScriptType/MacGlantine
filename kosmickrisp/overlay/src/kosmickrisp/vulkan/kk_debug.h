/*
 * Copyright 2025 LunarG, Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_DEBUG_H
#define KK_DEBUG_H 1

enum kk_debug {
   /* Print out the NIR from the compiler */
   KK_DEBUG_NIR = 1ull << 0,
   /* Print out the generated MSL source code from the compiler */
   KK_DEBUG_MSL = 1ull << 1,
   /* Forces robustness for all shaders */
   KK_DEBUG_FORCE_ROBUSTNESS = 1ull << 2,
   /* Do not advertise sparseResidencyImage2D (no placement-sparse textures) */
   KK_DEBUG_NO_SPARSE_IMAGE = 1ull << 3,
   /* Keep HMMA on the software helper, never on simdgroup matrices */
   KK_DEBUG_NO_HMMA_HW = 1ull << 4,
   /* Keep each hardware HMMA one helper call (no layout forwarding) */
   KK_DEBUG_NO_HMMA_FWD = 1ull << 5,
   /* Log the HMMA self-test verdict and its cost on every start */
   KK_DEBUG_HMMA_PROBE = 1ull << 6,
   /* Corrupt one hardware result of the HMMA self-test (tests its fallback) */
   KK_DEBUG_HMMA_PROBE_FAIL = 1ull << 7,
   /* Corrupt one forwarded result of the HMMA self-test */
   KK_DEBUG_HMMA_PROBE_FAIL_FWD = 1ull << 8,
   /* Run the MESA_KK_GS_FOLD self-test on every start */
   KK_DEBUG_GS_FOLD_PROBE = 1ull << 9,
   /* Corrupt one result of it (tests that nothing folds then) */
   KK_DEBUG_GS_FOLD_PROBE_FAIL = 1ull << 10,
};

extern enum kk_debug kk_mesa_debug_flags;

#define KK_DEBUG(flag) unlikely(kk_mesa_debug_flags &KK_DEBUG_##flag)

enum kk_experimental {
   /* Advertise custom border features */
   KK_EXPERIMENTAL_CUSTOM_BORDER = 1ull << 0,
   /* Advertise image view min LOD feature */
   KK_EXPERIMENTAL_IMAGE_VIEW_MIN_LOD = 1ull << 1,
   /* Using allowGPUOptimizedContents for this format causes
    * vkCmdCopyImage() tests in CTS to fail, but it is otherwise usable */
   KK_EXPERIMENTAL_OPTIMIZE_E5B9G9R9 = 1ull << 2,
};

extern enum kk_experimental kk_mesa_experimental_flags;

#define KK_EXPERIMENTAL(flag)                                                  \
   unlikely(kk_mesa_experimental_flags &KK_EXPERIMENTAL_##flag)

extern void kk_process_debug_variable(void);

#endif /* KK_DEBUG_H */
