# macOS: release builds, ThinLTO and PGO

`tools/macos/build-release.sh` makes the build releases are packaged from: ThinLTO, tuned for
the M1 (`-mcpu=apple-m1`, so it runs on every Apple Silicon Mac), macOS 27.0 as the minimum, and
`-Werror=unguarded-availability-new`, so no API newer than the minimum is called without an
availability check.

```sh
sh tools/macos/build-release.sh                         # into build-release
sh tools/macos/build-release.sh --pgo glantine.profdata # the same, optimised with a profile
```

## ThinLTO

`ENABLE_LTO=ON` (externals/cmake-modules/UseLTO.cmake) turns on CMake IPO, which is `-flto=thin`
with Apple clang. It works in any build directory:

```sh
cmake -S . -B build -DENABLE_LTO=ON
cmake --build build
```

Measured on an M5 Max (16 jobs, Release, `-mcpu=native`), full rebuild:

| | wall time | CPU time | glantine-cli | glantine |
|---|---|---|---|---|
| `ENABLE_LTO=OFF` | 5:00 (cold, with configure) | 1494 s user | 29.0 MB | 32.9 MB |
| `ENABLE_LTO=ON` | 2:17 | 1601 s user | 24.6 MB | 28.3 MB |

## PGO

A profile comes from a training run of an instrumented build:

1. `sh tools/macos/build-release.sh --pgo-generate` builds the instrumented app into
   `build-pgo-generate`.
2. Train: play the scenes that matter with
   `LLVM_PROFILE_FILE=$PWD/pgo/glantine-%p-%m.profraw` set. The profile is written at a normal
   exit only, so quit through the menu.
3. Merge: `xcrun llvm-profdata merge -output=pgo/glantine.profdata pgo/*.profraw`
4. `sh tools/macos/build-release.sh --pgo pgo/glantine.profdata`

The profile is keyed by file name, not by the absolute path of the sources, so it applies in any
checkout of the commit it was trained on. Retrain after changes to hot code (the GPU thread, the
hypervisor loop, the macro engine): clang drops the profile of every function whose control flow
no longer matches.
