# Benchmark: MacGlantine vs Lichii

This kit compares MacGlantine with Lichii, the upstream project it was forked from. It measures both apps on the same
Mac, in the same game scenes, from outside the apps.

Everything needed to repeat the measurement is here:
- the run scripts;
- the frame probe (source);
- the sandbox profile;
- the settings for both apps;
- the published results as data.

No game files, saves or game images are included. You supply your own.

## Results (Mario Kart World 2026-12-10, Ocarina of Time 2026-12-06)

The results come from one machine:

| Item | Value |
|---|---|
| Machine | Apple M5 Max (40-core GPU), 64 GB, macOS 27.0.1 |
| Display | one external display, 120 Hz |
| MacGlantine | Mario Kart World: v0.2.3 (release build), measured 2026-12-10. Ocarina of Time: v0.1.0 (first release build), measured 2026-12-06 |
| Lichii | nx2 `7b324b4`, an official CI build, measured 2026-12-06 |

The Ocarina of Time rows are the 2026-12-06 measurement, made with the kit as it was then (see the git history).

Full conditions are in [`results/conditions.json`](results/conditions.json). Per-run data is in
[`results/results.csv`](results/results.csv) and `results.json`.

| Scene | Cache | Emulator | 60 fps: late /1k ↓ | p99 ms ↓ | max ms ↓ | Uncapped fps ↑ | Peak memory MB ↓ | GPU MB ↓ | runs (orig/uncapped) |
|---|---|---|---|---|---|---|---|---|---|
| Mario Kart World, title flyover | cold | MacGlantine | 21.4 | 25.0 | 267 | 64.8 (58.3–71.9) | 13926 (13312–14336) | 4273 (3916–4593) | 1/4 |
| Mario Kart World, title flyover | cold | Lichii | 496.2 (342.1–650.4) | 54.1 (50.0–58.3) | 338 (317–358) | 49.7 (48.6–50.7) | 30976 (29696–31744) | 22407 (21372–23073) | 2 |
| Mario Kart World, title flyover | warm | MacGlantine | 6.4 | 16.7 | 58 | 81.9 (59.6–106.0) | 14336 (12288–15360) | 4290 (3732–4600) | 1/4 |
| Mario Kart World, title flyover | warm | Lichii | 579.3 (532.8–625.8) | 54.1 (50.0–58.3) | 204 (158–250) | 47.0 (46.5–47.5) | 30720 (29696–31744) | 22109 (21234–22943) | 2 |
| Ocarina of Time, camera turn | cold | MacGlantine | 14.3 | 25.0 | 150 | 119.7 | 17408 (17408–17408) | 6090 (6088–6092) | 1 |
| Ocarina of Time, camera turn | cold | Lichii | 132.4 | 91.7 | 2083 | 48.8 | 28160 (26624–29696) | 14634 (13312–15956) | 1 |
| Ocarina of Time, camera turn | warm | MacGlantine | 2.4 | 16.7 | 25 | 130.2 | 17920 (17408–18432) | 6147 (5846–6448) | 1 |
| Ocarina of Time, camera turn | warm | Lichii | 37.5 | 25.0 | 33 | 62.4 | 24064 (23552–24576) | 10218 (10167–10270) | 1 |

![chart](results/chart.svg)

**How to read the table**
- **Late /1k** counts frames that reached the screen later than their 60 Hz slot, per 1,000 frames (intervals
  > 20.8 ms). On a 120 Hz display such a frame shows up as a 25 ms interval. A run can average 60 fps and still have
  late frames, if 25 ms intervals alternate with short ones: that is uneven pacing, which is visible as judder.
- **Cold** means the first run with an empty shader cache: the emulator's own cache and macOS's Metal shader cache are
  both empty, and no shader seed is shipped. **Warm** is a run on the cache the cold run left: for MacGlantine in Mario
  Kart World after untimed priming runs on the same cache until the measuring window shows no shader builds (at most
  four); otherwise the second run.
- **Ranges** are shown where a cell has more than one run. Other cells have a single run.
- **Memory** is the peak physical footprint (the figure Activity Monitor shows) and the peak Metal allocation. On Apple
  silicon the GPU memory is part of the footprint, not extra.

**Other measurements not in the table**
- **Boot to first frame**, cold / warm:
  - MacGlantine: MKW 9 / 4 s, OoT 62 / 44 s.
  - Lichii: MKW 9 / 8.5 s, OoT 6.7 / 6.4 s.
- **Why MacGlantine's OoT start is long:** it builds the game's shaders before the first frame.

**Limits**
- One Mac. Other Macs (M1–M4, other displays) differ. Lichii is under active development, so these numbers age.
- Both scenes are ones MacGlantine was tuned on. They were picked because they are demanding, not at random.
- The runs are few (one to four per cell). Cold runs are not repeatable frame for frame. Read the differences in kind
  (a factor of several in late frames), not the decimals.
- MKW's title flyover shows a different track each run; uncapped fps and the longest frame depend on the track, and a
  warm run can still meet shaders for a track it hasn't shown before.
- Each app runs at its fastest settings (listed below). Both skip some draws while their shaders compile (MacGlantine by
  default, Lichii `use_asynchronous_shaders`/`native_async_draws=Skip`), so both can show brief
  pop-in on a cold cache.

## Settings

The rule: the basics are the same for both apps, and everything else is set to whatever is fastest for that app.

**The same for both** ([`mkini.py`](mkini.py)):
- internal render resolution 1× (the game's native resolution) in Docked mode; null audio, fixed RNG seed (4660);
- frame generation off;
- no option that changes what the game renders;
- **original fps:** speed limit 100 %, vsync FIFO;
- **uncapped:** speed limit off, vsync Immediate.

**MacGlantine:**
- release defaults (including its shipped `nx2_switches.txt`);
- GPU: bundled KosmicKrisp (Vulkan on Metal). CPU: Hypervisor.framework.

**Lichii:**

| Setting | Value | Lichii default |
|---|---|---|
| `gpu_accuracy` | Low | High |
| `use_asynchronous_shaders` | on | on |
| `async_presentation` | on | off |
| `anti_aliasing` | None | FXAA |
| `scaling_filter` | NearestNeighbor | ScaleForce |
| `precache_shaders` | Always | — |
| `build_all_cached_shaders` | on | — |
| `render_thread` | on | experimental option |
| `native_async_draws` | Skip | Bounded |
| `skip_unbuilt_mesh_draws` | on | — |
| `pin_gpu_threads` | on | on |
| `fps_limit` | 0 | 0 |

- Game frame-rate patches (`mkw_*fps`, `hyrule_*`) and `ocarina_fsr` are off.
- Its shipped `nx2_switches.txt` defaults are applied too: `EDEN_NX2_SPLIT=2`, `EDEN_NX2_FENCE_BATCH=1`.
- GPU: its bundled MoltenVK 1.4.1-ryujinx (SPIRV-Cross 95fe5ad4). CPU: Hypervisor.framework.

**Why both apps run through their command-line frontend:** both run through the frontend bundled inside the app
(`glantine-cli` in MacGlantine, `eden-cli` in Lichii). It uses the same emulator core and renderer as the app's window.
Lichii's GUI cannot be driven by script; its `eden-cli` can, and so can MacGlantine's `glantine-cli`.

## Method

- **Frames.** `presentprobe.dylib` is loaded into both apps with `DYLD_INSERT_LIBRARIES`. It records the time each
  frame reached the screen (`MTLDrawable.presentedTime`) and the Metal allocation size.
  - The same probe goes into both apps, and neither app's own counters are used.
  - No Metal Performance HUD runs: its overlay would be drawn into the measured frames.
- **Memory.** `footprint --noCategories` at the end of the measuring window gives the current and the kernel-kept
  peak physical footprint. `ps` samples RSS.
- **Scenes.**
  - **MKW:** the title-screen flyover, no input. The window starts at the first frame showing the title.
  - **OoT:** A is tapped until two frames in a row show the house of the save, then one round of camera turns runs
    as timed key holds.
  - Both scenes are detected from the apps' frame captures, with the same rule for both ([`detect.py`](detect.py)).
    Captures stop once the scene is found, before the measuring window starts.
- **Input.** One key file drives both apps, one `code,` / `-code,` line per press or release (SDL scancodes).
  MacGlantine reads it through `EDEN_NX2_KEY_LIVE`, Lichii through `EDEN_NX2_KEY_PIPE` (polled every 100 ms), so holds
  are timed by the wall clock.
- **Cold and warm.**
  - Cold: every pair starts from a new app copy with a new bundle identifier ([`mkcold.zsh`](mkcold.zsh)). macOS keys
    its Metal shader cache by bundle identifier, so this empties it without deleting anything. The pair also gets an
    empty emulator cache directory.
  - Warm: the next run of the pair reuses the same app copy and cache directory. For MacGlantine, untimed priming
    runs come first until the measuring window shows no shader builds (at most four).
- **Isolation.** Each run gets a copy of your data directory, its own HOME/XDG directories and an empty working
  directory. Both apps run under [`sandbox.sb`](sandbox.sb):
  - no network except loopback (both emulators open a local input socket at start);
  - no writes under your home folder or `/Volumes` except the run's data copy, run directory and cache directory;
  - the app bundle is read-only.
- **Validity.** A frame the system presented but never showed (window covered, Space switched) is counted. A streak of
  over 30 such frames marks the run invalid (`display_stall`), and `table.py` leaves it out.
- **Order.** The apps alternate (A-B-B-A) in [`showcase.zsh`](showcase.zsh).

## Running it yourself

**Requirements:**
- an Apple silicon Mac, macOS 27;
- Xcode command-line tools (`clang`, `codesign`);
- Python 3 with `numpy` and `Pillow`;
- both apps;
- your own game dumps, keys and firmware, set up the way the apps expect them;
- for OoT, a save whose file starts inside a house.

1. **Build the probe:** `zsh presentprobe/build.sh --test`. The offscreen self-test needs no window.
2. **Set the environment:**
   - `MAPP` / `LAPP`: the two app bundles;
   - `DATA`: your emulator data directory, with `keys/`, `nand/` and so on. It is only read: each run uses a clone;
   - `GAME_MKW` / `GAME_OOT`: the game files;
   - `SAVE`: the OoT save directory;
   - `SAVE_REL`: its place in the data directory, e.g. `nand/user/save/0000000000000000/<profile id>/0400486024DEC000`;
   - `REFS`: a directory for the scene references.
3. **Make the scene references from your own captures.** This kit ships no game images.
   - Run one pair per scene with full-size captures kept (e.g. `KEEP_TGA=1 GAME=$GAME_MKW zsh pair.zsh m o mkw try`). It ends with "title not reached",
     because there is no reference yet, but keeps the captures.
   - Then run `python3 make_refs.py title <a capture TGA showing the title> $REFS` and
     `python3 make_refs.py house <a capture showing the house> $REFS`. Captures are in `bench-out/runs/*/cap`.
   - Keep these files to yourself.
4. **Run the set:** `zsh showcase.zsh`, then
   `python3 table.py bench-out/results.jsonl --chart bench-out/chart.svg`.
   - It takes about 2 hours. Keep the windows visible, close other apps, and don't switch Spaces.
   - Single runs: `zsh pair.zsh m|l o|u mkw|oot TAG`.

## Files

| File | What |
|---|---|
| `run.zsh` | one run: data copy, config, sandboxed launch, probe, scene driver, memory, quit, `result.json` |
| `pair.zsh` | a cold and a warm run on a fresh app copy and cache |
| `showcase.zsh` | the published run set |
| `mkcold.zsh` | app copy with a new bundle identifier (empty OS shader cache) |
| `mkini.py` | the settings of both apps (minimal config; each app fills in its own defaults) |
| `detect.py`, `make_refs.py` | scene detection from frame captures; references made from your own captures |
| `presentprobe/` | the frame/memory probe (Objective-C) and its build script with self-test |
| `stats.py` | per-run metrics from the probe and the memory samples |
| `table.py` | the table and chart from `results.jsonl` |
| `sandbox.sb` | the sandbox profile used for both apps |
| `results/` | the published data: `results.csv`, `results.json`, `results.jsonl`, `conditions.json`, `table.md`, `chart.svg` |

## Credits and licence

- Lichii (<https://github.com/zortos293/Lichii>, GPL-3.0) is the project MacGlantine was forked from, and both descend
  from Eden and yuzu. Thanks to its developers. This comparison is ours and is not endorsed by them.
- Mario Kart World and The Legend of Zelda: Ocarina of Time are trademarks of Nintendo. They are named here only to
  identify the test scenes.
- This kit is GPL-3.0-or-later.
