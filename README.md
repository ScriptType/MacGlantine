<!--
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
-->
<!-- lang: en-GB -->

<h1 align="center">
  <img src="docs/readme/hero.svg" width="100%" alt="MacGlantine, a Switch 2 emulator for Apple Silicon. Built for the Mac, and much faster: 1.3 to 2.5 times upstream's frame rate in our tests on an M5 Max.">
</h1>

MacGlantine plays the Switch 2 games you own on an Apple Silicon Mac. It is free and open
source, and it needs macOS 27 or newer.

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#measured-against-upstream">Measurements</a> ·
  <a href="#limits">Limits</a> ·
  <a href="docs/Build.md">Build it yourself</a>
</p>

<p align="center">
  <img src="docs/readme/shot-library.png" width="100%" alt="The Library: a game in focus, with its cover and a Play button, above the grid of games.">
</p>
<p align="center">
  <img src="docs/readme/shot-game.png" width="51.5%" alt="The game bar over a game that is starting.">
  <img src="docs/readme/shot-settings.png" width="46.5%" alt="Settings, the Overview pane: keys, firmware, games and controller ready, and the picture presets Low memory, Balanced and Sharp.">
</p>

## Made for macOS

MacGlantine looks and behaves like a Mac app because it is one: written in SwiftUI and AppKit,
not ported from another system. Your games sit in a library of covers, with the menus and
shortcuts you know from the rest of macOS. And it plays from the couch. A controller steers the
library, the settings and the game bar, and the hints on screen show the buttons of the pad in
your hand.

## Made for Apple GPUs

Games reach your Mac's GPU through a driver we build ourselves. It starts from KosmicKrisp, the
Mesa project's Vulkan driver for Metal, and adds more than 200 changes of our own, tuned for how
Metal compiles shaders and moves data. Mesh shaders run natively on Metal. Shaders compile in
parallel, go straight into Metal's intermediate format without a detour through shader source,
and stay compiled between launches. Many small GPU copies become one. The driver ships inside
the app.

<p align="center">
  <img src="docs/readme/stack.svg" width="100%" alt="How MacGlantine fits together. In the app: the native Mac interface (Library, game bar, Settings, Who is playing?), the renderer that turns the console's graphics into Vulkan, and the KosmicKrisp driver that turns Vulkan into Metal. Part of macOS: Apple's Hypervisor, which runs the game code, and Metal.">
</p>

## Made for smooth play

All of it serves one thing: a steady picture. In [our tests](#measured-against-upstream) on an
M5 Max, MacGlantine ran two demanding scenes at about 1.3 to 2.5 times the frame rate of Lichii,
the emulator it is forked from, and with less memory. A game's shaders
are built ahead at its first start and kept, so a place you have seen once stays smooth.

## Measured against upstream

Upstream is [Lichii](https://github.com/zortos293/Lichii) (formerly Eglantine) by zortos293. The two share their emulation
core, and both run game code on Apple's Hypervisor. What differs is the app, the graphics driver
and the way frames reach the screen.

We ran both on one Mac, in two scenes, each at its fastest settings. Every scene ran cold (empty
shader cache, as after a fresh install) and warm (on the cache the cold run left; for MacGlantine
in Mario Kart World after untimed runs until no shaders were built in the measured window), at the
game's 60 fps and with the frame limit off.

<p align="center">
  <img src="docs/readme/compare.svg" width="100%" alt="Paired bars for MacGlantine and Lichii on an Apple M5 Max. Late frames at 60 fps: Mario Kart World title flyover 2.1% against 50% cold and 0.6% against 58% warm; Ocarina of Time camera turn 1.4% against 13% cold and 0.2% against 3.8% warm. Uncapped frame rate: Mario Kart World 65 against 50 fps cold and 82 against 47 fps warm; Ocarina of Time 120 against 49 fps cold and 130 against 62 fps warm. Peak memory as Activity Monitor shows it: Mario Kart World 14 against 30 GB cold and warm; Ocarina of Time 17 against 28 GB cold and 18 against 24 GB warm.">
</p>

**Mario Kart World, title flyover**

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Metric</th>
      <th colspan="2">Cold cache</th>
      <th colspan="2">Warm cache</th>
    </tr>
    <tr><th>MacGlantine</th><th>Lichii</th><th>MacGlantine</th><th>Lichii</th></tr>
  </thead>
  <tbody>
    <tr><td>Late&nbsp;frames&nbsp;at&nbsp;60&nbsp;fps&nbsp;↓</td><td align="right">2.1%</td><td align="right">50%</td><td align="right">0.6%</td><td align="right">58%</td></tr>
    <tr><td>99th-percentile&nbsp;frame&nbsp;↓</td><td align="right">25&nbsp;ms</td><td align="right">54&nbsp;ms</td><td align="right">17&nbsp;ms</td><td align="right">54&nbsp;ms</td></tr>
    <tr><td>Longest&nbsp;frame&nbsp;↓</td><td align="right">267&nbsp;ms</td><td align="right">338&nbsp;ms</td><td align="right">58&nbsp;ms</td><td align="right">204&nbsp;ms</td></tr>
    <tr><td>Uncapped&nbsp;↑</td><td align="right">65&nbsp;fps</td><td align="right">50&nbsp;fps</td><td align="right">82&nbsp;fps</td><td align="right">47&nbsp;fps</td></tr>
    <tr><td>Peak&nbsp;memory&nbsp;↓</td><td align="right">14&nbsp;GB</td><td align="right">30&nbsp;GB</td><td align="right">14&nbsp;GB</td><td align="right">30&nbsp;GB</td></tr>
    <tr><td>GPU&nbsp;memory&nbsp;↓</td><td align="right">4&nbsp;GB</td><td align="right">22&nbsp;GB</td><td align="right">4&nbsp;GB</td><td align="right">22&nbsp;GB</td></tr>
  </tbody>
</table>

**Ocarina of Time, camera turn**

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Metric</th>
      <th colspan="2">Cold cache</th>
      <th colspan="2">Warm cache</th>
    </tr>
    <tr><th>MacGlantine</th><th>Lichii</th><th>MacGlantine</th><th>Lichii</th></tr>
  </thead>
  <tbody>
    <tr><td>Late&nbsp;frames&nbsp;at&nbsp;60&nbsp;fps&nbsp;↓</td><td align="right">1.4%</td><td align="right">13%</td><td align="right">0.2%</td><td align="right">3.8%</td></tr>
    <tr><td>99th-percentile&nbsp;frame&nbsp;↓</td><td align="right">25&nbsp;ms</td><td align="right">92&nbsp;ms</td><td align="right">17&nbsp;ms</td><td align="right">25&nbsp;ms</td></tr>
    <tr><td>Longest&nbsp;frame&nbsp;↓</td><td align="right">150&nbsp;ms</td><td align="right">2,083&nbsp;ms</td><td align="right">25&nbsp;ms</td><td align="right">33&nbsp;ms</td></tr>
    <tr><td>Uncapped&nbsp;↑</td><td align="right">120&nbsp;fps</td><td align="right">49&nbsp;fps</td><td align="right">130&nbsp;fps</td><td align="right">62&nbsp;fps</td></tr>
    <tr><td>Peak&nbsp;memory&nbsp;↓</td><td align="right">17&nbsp;GB</td><td align="right">28&nbsp;GB</td><td align="right">18&nbsp;GB</td><td align="right">24&nbsp;GB</td></tr>
    <tr><td>GPU&nbsp;memory&nbsp;↓</td><td align="right">6&nbsp;GB</td><td align="right">14&nbsp;GB</td><td align="right">6&nbsp;GB</td><td align="right">10&nbsp;GB</td></tr>
  </tbody>
</table>

↓ lower is better, ↑ higher is better.

**Tested on** an Apple M5 Max with 64 GB of memory, macOS 27.0.1 and a 4K display at 120 Hz.
MacGlantine: Mario Kart World with release v0.2.3 on 10 December 2026; Ocarina of Time is still
the measurement of the first release build, v0.1.0, from 6 December 2026. Lichii: upstream's own
build of commit `7b324b4` (branch `nx2`, 5 December 2026) with the MoltenVK it bundles, measured
on 6 December 2026.

Read it with care:

- **Few runs.** In Mario Kart World, MacGlantine has one run per 60 fps cell and four per
  uncapped cell, Lichii two per cell; Ocarina of Time has one. The tables show the mean. Lichii's
  cold late frames in Mario Kart World were 34% in one run and 65% in the other. The title flyover
  shows a different track each run: uncapped fps and the longest frame depend on the track, and a
  warm run can still meet shaders for a track it hasn't shown before. Trust the size of the gaps,
  not the decimals.
- **Our home ground.** These are the scenes we tune for, on one Mac.
- **A slower first start.** MacGlantine builds a game's shaders ahead at its first start. Its
  first frame came after about 9 s in Mario Kart World (4 s on a warm cache) and after about a
  minute in Ocarina of Time (40 s at the second start). Lichii showed its first frame within 10 s
  every time.
- **Pop-in on both sides.** Both emulators leave out some drawing while a shader is still being
  built.
- **What the words mean.** A late frame stayed on screen longer than its 60 Hz slot (more than
  20.8 ms). Peak memory is the physical footprint Activity Monitor shows, GPU memory included,
  on a 64 GB Mac. For MacGlantine that figure counts part of the game's memory twice; its real
  total in Mario Kart World, each page counted once, was about 11.5 GB.
- **A snapshot.** Lichii changes quickly. These numbers describe the two builds named above.

<details>
<summary><b>Method and settings</b></summary>
<br>

Both apps ran through their command-line frontends in the same sandbox (no network beyond the
Mac itself), at 1× internal resolution (native), docked, without sound output, in the same
scene. The measured windows are 60 s (Mario Kart World) and about 20 s (Ocarina of Time). One
small library, loaded into both, recorded the time every frame was presented. In the v0.2.3
measurement, frame captures served only to find the scene and stopped before the measured window,
and no performance overlay ran.
Frame generation and upscalers were off. Frame limit: speed limit 100% with V-Sync on, or speed limit off with
V-Sync off.

Beyond that, each app ran at its fastest settings. MacGlantine: its release defaults. Lichii: GPU
accuracy Low, asynchronous shaders and asynchronous presentation on, anti-aliasing off,
nearest-neighbour scaling, shader precache "Always" with all cached shaders built, render thread
on, native async draws "Skip", unbuilt mesh draws skipped, GPU threads pinned, and the two
switches its bundle ships with (`SPLIT=2`, `FENCE_BATCH=1`).

</details>

The run scripts, the frame recorder's source, both apps' settings and every single run are in
[docs/benchmark](docs/benchmark/). It holds no game files and no game images.

## Install

You need an Apple Silicon Mac (M1 or later) with macOS 27 or newer.

1. Download the latest build from [Releases](../../releases/latest), unzip it and move
   MacGlantine to your Applications folder.
2. Open it once. macOS refuses, because the build is not notarised. Close the message.
3. Open **System Settings > Privacy & Security**, scroll to **Security** and click **Open
   Anyway**. macOS asks only this once.

   No **Open Anyway** button? Run this in Terminal, then open MacGlantine again:

   ```sh
   xattr -dr com.apple.quarantine /Applications/MacGlantine.app
   ```

   It removes the "downloaded from the internet" mark that makes macOS block the app.
4. Follow the welcome flow: your keys, your firmware, your games, and a controller if you have
   one.

**On an external drive?** If MacGlantine or your games are on an external or removable drive,
macOS asks once for permission to access that volume. Allow it.

**HDR.** On an HDR screen (a MacBook Pro with an XDR display, a Pro Display XDR, or an HDR TV
or monitor), games that support HDR, like Mario Kart World, show their HDR picture. **Auto**, the
default, uses HDR on such a screen, but not while anti-aliasing, FSR, SGSR, a post-processing effect
or frame generation is on, because HDR leaves these out. **On** always uses HDR; choose it for a
screen with weak HDR that Auto does not count. All this applies to every game on that screen, also to games
without HDR, and HDR always scales with Bilinear. Change it in
**Settings > Graphics > Display > HDR**, in Quick Settings (⌘J) or with the **HDR** button in the
game bar. For an external screen, turn on **High Dynamic Range** for it in **System Settings > Displays** first.

**Low memory mode.** For Macs with little memory: Low memory mode keeps big games running at
lower picture quality, so textures are softer and details can appear late. Turn it on in
**Settings > Overview** on any Mac; it applies to all games from the next game start. If a game
runs out of graphics memory, MacGlantine stops it, tells you why and offers to turn the mode on.

**Mods.** Right-click a game and choose **Open Mod Folder**; each mod goes into a folder of its
own there. Mods also work for games you added as `.nup` files.

**Playing with the keyboard.** A controller is recommended, but the buttons games use all have keys. These
are the defaults; change them in **Settings > Input**. Keys go by the letter printed on them.

| Switch | Key | Switch | Key |
|---|---|---|---|
| A | C | L | Q |
| B | X | R | E |
| X | V | ZL | R |
| Y | Z | ZR | T |
| + | M | − | N |
| Left stick | W A S D (hold Shift for half tilt) | Left stick click | F |
| Right stick | I J K L | Right stick click | G |
| D-pad | arrow keys | | |

So "Press L + R" means Q and E together.

**Covers and names.** NSP, XCI and NUP files carry a game's name and picture. Folder dumps
(`exefs` and `romfs`) usually do not: they show a generated cover and the folder's name. After
the first session, a game without a picture gets a picture of where you stopped as its cover. To
choose one yourself, right-click the game (**Choose Cover…**, **Use Last Picture as Cover**) or
drop an image on its tile. A folder dump also takes its control files: put `control.nacp` and
`icon_AmericanEnglish.dat` next to the `exefs` folder or in the game folder.

**Keys, firmware and games come from you.** MacGlantine contains none of them. Encrypted games
need `prod.keys` from your own console, and some games need its firmware (a folder or a `.zip`).
Dump both from a console you own, and play games you own. Please do not ask for them or share
them here.

Your data lives in `~/Library/Application Support/Glantine`, caches in
`~/Library/Caches/Glantine` and logs in `~/Library/Logs/Glantine`. Settings > Library & Data
moves old saves, shader caches or mods to the Trash.

## Limits

- Apple Silicon and macOS 27 or newer only.
- Switch 2 comes first. Switch 1 games are not tested.
- No online or LAN multiplayer, and no save states.
- Not notarised, hence the Open Anyway step.
- No prebuilt shader caches: a game's first start builds its shaders, and a new place can still
  hitch the first time you see it.
- Tuned and measured on one Mac, an M5 Max. Reports from other Macs are welcome.

## Build it yourself

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/homebrew \
    -DCMAKE_C_FLAGS=-mcpu=apple-m1 -DCMAKE_CXX_FLAGS=-mcpu=apple-m1 \
    -DENABLE_WERROR=OFF
cmake --build build
```

The [build guide](docs/Build.md) has the requirements, the driver and the packaging. The driver's
source is in [kosmickrisp/overlay](kosmickrisp/overlay/), our changes on a pinned Mesa release.
To report a problem or send a change, see [CONTRIBUTING](CONTRIBUTING.md).

## Licence

MacGlantine is free software under the [GPL-3.0-or-later](LICENSE.txt). The packaged app also
contains work under other licences, among them KosmicKrisp and the rest of Mesa (MIT), LLVM 15
(Apache-2.0 with LLVM exception), which is linked into the driver, and FFmpeg as built by
Homebrew. [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) says what belongs to which part,
and the texts are in [LICENSES](LICENSES). The app carries both in `Contents/Resources/Licenses`.

## Credits

MacGlantine stands on other people's work:

- yuzu and Eden, the emulators this code descends from.
- [Lichii](https://github.com/zortos293/Lichii) by zortos293, the upstream this fork follows.
- [Mesa](https://www.mesa3d.org/) and the authors of KosmicKrisp, the base of our driver, and
  Robin Kertels, squidbus and neudarkness, whose KosmicKrisp patches our build includes.
- The authors of fixes from other forks that went into MacGlantine: Fandry96 (the `LEA.HI` carry
  in the shader recompiler), DuskDarf1 (never replacing a `profiles.dat` that could not be
  read), marcusbooker77 (size checks in the file-system service) and Vampinity (memory accesses
  across a 4 KiB page boundary).

MacGlantine is not affiliated with Nintendo. Nintendo Switch is a trademark of Nintendo.
