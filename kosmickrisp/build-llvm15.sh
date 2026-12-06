#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: MIT
#
# usage: sh kosmickrisp/build-llvm15.sh
# The static LLVM 15.0.7 the driver's AIR emitter links (Metal's AIR is LLVM 15 bitcode): only
# the archives it needs, hidden visibility so the driver exports none of LLVM, no zlib, zstd,
# terminfo, libxml2 or libedit. Result: WORK/llvm15/build/bin/llvm-config (see common.sh).

set -eu
. "$(dirname -- "$0")/common.sh"

dir="$WORK/llvm15"
src="$dir/llvm-15.0.7.src"
if [ ! -f "$src/CMakeLists.txt" ] || [ ! -d "$dir/cmake/Modules" ]; then
    fetch "$(upstream_get LLVM15_URL)" "$(upstream_get LLVM15_SHA256)" \
        "$DOWNLOADS/llvm-15.0.7.src.tar.xz"
    fetch "$(upstream_get LLVM15_CMAKE_URL)" "$(upstream_get LLVM15_CMAKE_SHA256)" \
        "$DOWNLOADS/cmake-15.0.7.src.tar.xz"
    rm -rf "$src" "$dir/cmake" "$dir/cmake-15.0.7.src"
    mkdir -p "$dir"
    tar -xJf "$DOWNLOADS/llvm-15.0.7.src.tar.xz" -C "$dir"
    tar -xJf "$DOWNLOADS/cmake-15.0.7.src.tar.xz" -C "$dir"
    mv "$dir/cmake-15.0.7.src" "$dir/cmake" # LLVM 15 looks for its shared CMake modules in ../cmake
fi

export MACOSX_DEPLOYMENT_TARGET=27.0
if [ ! -f "$dir/build/build.ninja" ]; then
    cmake -G Ninja -S "$src" -B "$dir/build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang \
        -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
        -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0 \
        -DCMAKE_C_FLAGS="-fvisibility=hidden" \
        -DCMAKE_CXX_FLAGS="-fvisibility=hidden -fvisibility-inlines-hidden" \
        -DLLVM_TARGETS_TO_BUILD=AArch64 -DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_ENABLE_RTTI=OFF \
        -DLLVM_ENABLE_EH=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
        -DLLVM_ENABLE_TERMINFO=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_LIBEDIT=OFF \
        -DLLVM_ENABLE_LIBPFM=OFF -DLLVM_ENABLE_BINDINGS=OFF -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
        -DLLVM_BUILD_TOOLS=OFF -DLLVM_ENABLE_OCAMLDOC=OFF -DLLVM_ENABLE_PLUGINS=OFF \
        -DLLVM_BUILD_LLVM_DYLIB=OFF -DPython3_EXECUTABLE=/usr/bin/python3 \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
fi
ninja -C "$dir/build" LLVMCore LLVMBitWriter LLVMBitReader LLVMSupport LLVMAsmParser \
    LLVMTransformUtils LLVMInstCombine LLVMAggressiveInstCombine LLVMScalarOpts llvm-config
log "LLVM 15: $dir/build/bin/llvm-config"
