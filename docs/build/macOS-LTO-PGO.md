# macOS: release builds, ThinLTO and PGO

`tools/macos/build-release.sh` makes the build releases are packaged from: ThinLTO, tuned for
the M1 (`-mcpu=apple-m1`, so it runs on every Apple Silicon Mac), macOS 27.0 as the minimum, and
`-Werror=unguarded-availability-new`, so no API newer than the minimum is called without an
availability check.

```sh
sh tools/macos/build-release.sh                         # into build-release
sh tools/macos/build-release.sh --pgo glantine.profdata # the same, optimised with a profile
```

## Release configuration

The release app and its command-line frontend use ThinLTO and profile-guided optimisation
(PGO). The bundled KosmicKrisp driver uses a separate profile **without LTO**. The release
build does not use a linker order file. Neither profile is required for a normal source build.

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

To train the app alone, use an instrumented app with an ordinary driver:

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

## Training the driver as well

`KK_PGO=generate sh kosmickrisp/build.sh` builds an instrumented driver. When training the
app and driver together, keep `%p` and `%m` in the profile file name so that the two modules
write separate files. Use the instrumented driver with the instrumented app from the same
source revision. Include both first starts and repeat visits to the same scenes.

Group the raw profiles by module before merging. Merge the app files into the app profile
and the driver files into a separate driver profile. Use the app profile with `--pgo` as
above. For the driver, run `KK_PGO="$PWD/pgo/driver.profdata" sh kosmickrisp/build.sh`.
Package the resulting driver, not the instrumented one, as described in
[Building on macOS](../Build.md).
