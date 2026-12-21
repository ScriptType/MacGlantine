# KosmicKrisp for MacGlantine

MacGlantine's only graphics driver is KosmicKrisp, the Vulkan-on-Metal driver of the
[Mesa](https://mesa3d.org) project, with this project's changes. This folder holds those changes
as an overlay: whole files that replace or add to a pinned Mesa release.

- `UPSTREAM`: the Mesa commit the overlay belongs to, its source tarball and checksum, and the
  LLVM 15 sources the driver's AIR emitter links.
- `overlay/`: every file of `src/kosmickrisp/`, plus the shared Mesa files the driver needed to
  change (NIR, the disk cache, the Vulkan runtime and the Metal window-system code). Each file
  keeps the licence header it has in Mesa; the driver is MIT licensed like Mesa (see Mesa's
  `docs/license.rst`, copied next to every build).

## Build

```sh
brew install meson ninja pkg-config bison llvm spirv-llvm-translator spirv-tools glslang python
sh kosmickrisp/build.sh
```

Mesa needs Python 3.10 or newer (macOS's own `/usr/bin/python3` is too old): `build.sh` makes a
venv in `build-kk/venv` from the newest `python3.1x` it finds (or `PYTHON=<python3.x>`) and
installs mako, packaging and pyyaml into it. `MESA_VENV=<venv>` uses an existing venv instead.

`build.sh` downloads the pinned Mesa tarball (or takes `MESA_TARBALL=<file>`), checks its
checksum, copies the overlay over it and builds in `build-kk/`. The first build also builds the
static LLVM 15 (`build-llvm15.sh`, about 10 minutes). The result in `build-kk/out` is what
`tools/macos/package.sh` takes as `KK_DIR`.

## Checks and updates

- `sh kosmickrisp/check-overlay.sh <mesa clone> <rev>`: the tree-equality gate. The pinned release
  plus the overlay must be exactly the tree of `<rev>` in a Mesa clone that carries the changes
  as commits.
- `sh kosmickrisp/bump.sh <new mesa commit>`: moves the overlay to another Mesa commit with a
  three-way merge of each file (`git merge-file`), lists conflicts and updates `UPSTREAM`.

Credits for the changes: see [CREDITS.md](../CREDITS.md).
