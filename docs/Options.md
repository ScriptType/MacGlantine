# CMake Options

To change an option, add `-DOPTION_NAME=VALUE` to the configure command. Booleans take `ON` or
`OFF`. Format: `OPTION_NAME` (default) description. The tree keeps further options of its
upstream for other platforms; the ones below matter on macOS.

## Build

- `CMAKE_OSX_DEPLOYMENT_TARGET` (27.0) macOS 27 is the minimum
- `ENABLE_WERROR` (ON) Warnings are errors
- `ENABLE_LTO` (OFF) Link-time optimisation (ThinLTO), see [ThinLTO and PGO](build/macOS-LTO-PGO.md)
- `YUZU_TESTS` (ON) Compile the tests - requires Catch2
- `ENABLE_DEBUG_TOOLS` (OFF) Debugging and development tools, see [tools](../tools/README.md)
- `YUZU_CMD` (ON) Compile the command-line frontend (`glantine-cli`)

## Features

- `ENABLE_CUBEB` (ON) The cubeb audio backend
- `ENABLE_LIBUSB` (ON) The libusb input backend
- `ENABLE_LSFG` (ON) Frame generation
- `ENABLE_RESHADE` (ON) ReShade FX post-processing effects
- `ENABLE_UPDATE_CHECKER` (OFF) Leave off: there is no update service
- `GLANTINE_UPDATER` (OFF) Official releases only: in-app updates with Sparkle, see
  [In-app updates](Build.md#in-app-updates-official-releases)
- `ENABLE_WIFI_SCAN` (OFF) WiFi scanning - experimental

## Dependencies

- `CPMUTIL_FORCE_SYSTEM` (OFF) Use only installed packages
- `CPMUTIL_FORCE_BUNDLED` (OFF) Download and build every package
- `<Package>_FORCE_SYSTEM`, `<Package>_FORCE_BUNDLED` The same for one package
- `YUZU_DOWNLOAD_TIME_ZONE_DATA` (ON) Download the time zone data

See `src/dynarmic/CMakeLists.txt` for Dynarmic's options; they rarely need a change.
