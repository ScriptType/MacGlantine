# Building MacGlantine

MacGlantine builds on, and for, Apple Silicon Macs with macOS 27 or newer.

## Requirements

- Xcode or the Command Line Tools, with the macOS 27 SDK and a Swift 6 compiler.
- [Homebrew](https://brew.sh/) in `/opt/homebrew`.
- CMake 3.31 or newer, Ninja, and Python 3.10 or newer (Homebrew's `python`; macOS's own
  `/usr/bin/python3` is too old for the graphics driver's build).

```sh
brew install autoconf automake boost brotli catch2 cmake ffmpeg fmt glslang hidapi libtool libusb \
    lz4 ninja nlohmann-json openssl pkg-config sdl3 speexdsp spirv-tools vulkan-loader \
    vulkan-utility-libraries zlib zstd
brew install meson bison llvm spirv-llvm-translator python   # for the graphics driver (kosmickrisp/)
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

### In-app updates (official releases)

Official releases update themselves with [Sparkle](https://sparkle-project.org) 2.10.1 (the
release's prebuilt framework, pinned in `cpmfile.json`). `build-release.sh --updater` (CMake
option `GLANTINE_UPDATER`) links it and copies `Sparkle.framework` into the app; the package then
needs the feed and its key:

```sh
KK_DIR=build-kk/out VERSION=1.0.1 SPARKLE_FEED_URL=https://example.org/appcast.xml \
    SPARKLE_PUBLIC_KEY=<generate_keys -p> SPARKLE_AUTO_CHECKS=on \
    sh tools/macos/package.sh build-release MacGlantine-macos-arm64.zip
SPARKLE_BIN=<Sparkle release>/bin sh tools/macos/appcast.sh MacGlantine-macos-arm64.zip \
    notes.md out --account <keychain account>
```

`package.sh` writes the feed, the EdDSA public key and the policy into the Info.plist: archive and
feed must both be signed with that key, and an update is installed only after the user confirms
it. `SPARKLE_AUTO_CHECKS=on` checks daily from the first start, `ask` lets Sparkle ask at the
second start. `VERSION` must be a plain dotted number (Sparkle compares `CFBundleVersion`).
`distcheck.py --expect-id app.glantine --expect-feed URL --expect-key KEY` checks a release
package. `appcast.sh` writes `appcast.xml` with exactly the given zip, its notes and the release's
download address (`DOWNLOAD_URL_PREFIX`, default the GitHub release of the version's tag); it signs
only with the app's own key (`SUPublicEDKey`) and verifies the enclosure's signature against it.

Forks and builds from source leave the option off, or use their own feed and key: the official
feed only accepts archives signed with the official key. The app has no updater without a feed in
its Info.plist, in scripted runs (`EDEN_NX2_UI_SCRIPT`), and when `GLANTINE_NO_UPDATER` is set;
the app must be in a folder the user can write to (Applications) to update itself.

## Tests

The build also gives `build/bin/tests` (Catch2); `-DYUZU_TESTS=OFF` leaves the tests out.

## Where the app keeps its files

- `~/Library/Application Support/Glantine`: data (keys, saves, mods), with the settings in
  `config/` and your own switch file `nx2_switches.txt`.
- `~/Library/Caches/Glantine`: caches (shaders; the driver's own in `mesa/`).
- `~/Library/Logs/Glantine`: logs (`glantine_log.txt`).
