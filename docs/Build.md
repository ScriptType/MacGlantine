# Building MacGlantine

MacGlantine builds on, and for, Apple Silicon Macs with macOS 27 or newer.

## Requirements

- Xcode or the Command Line Tools, with the macOS 27 SDK and a Swift 6 compiler.
- [Homebrew](https://brew.sh/) in `/opt/homebrew`.
- CMake 3.31 or newer, Ninja, and Python 3.10 or newer (Homebrew's `python`; macOS's own
  `/usr/bin/python3` is too old for the graphics driver's build).

```sh
brew install autoconf automake boost catch2 cmake ffmpeg fmt glslang hidapi libtool libusb lz4 \
    ninja nlohmann-json openssl pkg-config sdl3 speexdsp spirv-tools vulkan-loader \
    vulkan-utility-libraries zlib zstd
brew install meson llvm spirv-llvm-translator python   # for the graphics driver (kosmickrisp/)
```

Dependencies that are not installed are downloaded and built by CPM into `.cache/cpm`
(see [CPMUtil](CPMUtil.md)).

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/homebrew \
    -DCMAKE_C_FLAGS=-mcpu=apple-m1 -DCMAKE_CXX_FLAGS=-mcpu=apple-m1 \
    -DENABLE_WERROR=OFF
cmake --build build
```

This gives `build/bin/glantine.app` (the app) and `build/bin/glantine-cli` (a command-line
frontend). `-mcpu=apple-m1` keeps the build usable on every Apple Silicon Mac. See
[CMake Options](Options.md) for the options and [ThinLTO and PGO](build/macOS-LTO-PGO.md) for
optimised builds.

## Graphics driver

The emulator renders only through MacGlantine's own KosmicKrisp build (Vulkan on Metal), loaded
from the app bundle (`Contents/Resources/vulkan/icd.d` and the loader in `Contents/Frameworks`).
A development bundle without it must name the driver's ICD in `VK_DRIVER_FILES` (and may name the
loader, a `libvulkan.1.dylib`, in `LIBVULKAN_PATH`); the system's driver folders are never
searched.

The driver's source is the overlay in `kosmickrisp/` (a pinned Mesa release plus this project's
files); `sh kosmickrisp/build.sh` builds it into `build-kk/out`. See
[kosmickrisp/README.md](../kosmickrisp/README.md).

## Package

```sh
sh kosmickrisp/build.sh
sh tools/macos/build-release.sh --version v1.0.0
KK_DIR=build-kk/out VERSION=1.0.0 \
    sh tools/macos/package.sh build-release MacGlantine-macos-arm64.zip
```

`build-release.sh` makes the release build (see [ThinLTO and PGO](build/macOS-LTO-PGO.md));
`--version` sets the version the app shows (About, Settings, the log) exactly as given; without
it a build shows `<commit>-<branch>`, and git tags never count. `VERSION` is the same number
without the `v` for the bundle's Info.plist. `package.sh` also takes any other build directory.
`KK_DIR` names a KosmicKrisp build (`libvulkan_kosmickrisp.dylib`, `kosmickrisp_icd.json`);
packaging fails without it. The package holds the app as `MacGlantine.app` (the build's
`glantine.app` under the name people see), the command-line frontend at
`Contents/MacOS/glantine-cli`, every linked non-system library, the Vulkan loader and the driver. A Homebrew library built for a newer macOS than the
app's minimum is replaced by Homebrew's bottle for that minimum (downloaded into
`<build directory>/bottles`).

The script then checks the extracted archive (`tools/macos/distcheck.py`): ARM64 binaries only,
nothing built for a newer macOS than the minimum, no dependency outside the bundle, no
instruction an M1 lacks in the app's own code, no path of the build machine, valid signatures and
the hypervisor entitlement. It ends with a start of the command-line frontend, of the driver
check and of the app, all on a home folder of their own; `PACKAGE_SKIP_LAUNCH_CHECKS=1` skips
the starts.

Packages are ad-hoc signed (`tools/macos/sign.sh`: inside out, the hypervisor entitlement on
the app and the command-line frontend), not Developer ID signed or notarized: Gatekeeper asks for
approval in **System Settings > Privacy & Security** at the first start.

## Tests

The build also gives `build/bin/tests` (Catch2); `-DYUZU_TESTS=OFF` leaves the tests out.

## Where the app keeps its files

- `~/Library/Application Support/Glantine`: data (keys, saves, mods), with the settings in
  `config/` and your own switch file `nx2_switches.txt`.
- `~/Library/Caches/Glantine`: caches (shaders; the driver's own in `mesa/`).
- `~/Library/Logs/Glantine`: logs (`glantine_log.txt`).
