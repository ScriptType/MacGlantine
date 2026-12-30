# Copyright 2025 LunarG, Inc.
# Copyright 2025 Google LLC
# SPDX-License-Identifier: MIT

libmsl_compiler_files = files(
    'nir_to_msl.c',
    'msl_type_inference.c',
    'msl_iomap.c',
    'msl_nir_flat_vary.c',
    'msl_nir_gather_common.c',
    'msl_nir_lower_common.c',
    'msl_nir_lower_hmma.c',
    'msl_nir_lower_input_attachments.c',
    'msl_nir_lower_subgroups.c',
)

# Direct AIR emission (nir_to_air.cpp) links a static LLVM 15: typed-pointer
# bitcode, which Apple's AIR reader requires (LLVM 17+ writes opaque pointers)
kk_air_llvm_config = get_option('kosmickrisp-air-llvm-config')
kk_air_deps = []
if kk_air_llvm_config != ''
  # Typed pointers: LLVM 15 (16 still writes them, 17+ cannot)
  _kk_llvm_ver = run_command(kk_air_llvm_config, '--version', check : true).stdout().strip()
  if not _kk_llvm_ver.startswith('15.')
    error('kosmickrisp-air-llvm-config must be LLVM 15 (typed-pointer bitcode), got ' + _kk_llvm_ver)
  endif
  _kk_llvm_inc = run_command(kk_air_llvm_config, '--includedir', check : true).stdout().strip()
  _kk_llvm_obj = run_command(kk_air_llvm_config, '--obj-root', check : true).stdout().strip()
  _kk_llvm_libs = run_command(kk_air_llvm_config, '--link-static', '--libfiles', 'core', 'bitwriter', 'support',
    'scalaropts', 'instcombine', 'transformutils',
                              check : true).stdout().strip().split(' ')
  kk_air_deps += declare_dependency(
    compile_args : ['-isystem', _kk_llvm_inc, '-isystem', _kk_llvm_obj + '/include'],
    link_args : _kk_llvm_libs + ['-lc++'],
  )
  libmsl_compiler_files += files('nir_to_air.cpp')
else
  libmsl_compiler_files += files('nir_to_air_stub.c')
endif

msl_nir_algebraic_c = custom_target(
  input : 'msl_nir_algebraic.py',
  output : 'msl_nir_algebraic.c',
  command : [
    prog_python, '@INPUT@', '-p', dir_compiler_nir,
  ],
  capture : true,
  depend_files : nir_algebraic_depends,
)


libmsl_compiler = static_library(
    'msl_compiler',
    [libmsl_compiler_files, msl_nir_algebraic_c],
    dependencies : [idep_nir, idep_mesautil, idep_vulkan_runtime, kk_air_deps],
    cpp_args : ['-fno-rtti', '-fexceptions'],
    gnu_symbol_visibility: 'hidden',
    build_by_default: false,
)

idep_msl_to_nir = declare_dependency(
  link_with : libmsl_compiler,
  dependencies : kk_air_deps,
)

