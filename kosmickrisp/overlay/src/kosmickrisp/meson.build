# Copyright 2025 LunarG, Inc.
# Copyright 2025 Google LLC
# SPDX-License-Identifier: MIT

subdir('bridge')
subdir('compiler')
subdir('util')
subdir('clc')
subdir('libkk')
subdir('vulkan')

executable(
    'kosmicomp',
    files('kosmicomp.c'),
    dependencies : [idep_nir, idep_vtn, idep_vulkan_runtime_headers, idep_vulkan_util_headers],
    link_with: [libkk],
    link_args: ['-Wl,-undefined,dynamic_lookup'],
)

# Direct AIR differential harness (not built by default: ninja kkair_replay)
executable(
    'kkair_replay',
    files('kkair_replay.m'),
    dependencies : [idep_nir, idep_mesautil, idep_vulkan_runtime_headers, kk_air_deps,
                    dependency('appleframeworks', modules : ['Foundation', 'Metal'])],
    link_with : [libmsl_compiler],
    objc_args : ['-fobjc-arc', '-Wno-unguarded-availability-new'],
    build_by_default : false,
)
