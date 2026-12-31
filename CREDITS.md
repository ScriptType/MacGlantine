# Credits

MacGlantine exists because of the work of many people.

## The projects it descends from

- **Lichii (formerly Eglantine)** by zortos293 and its contributors: the Switch 2 emulator that
  MacGlantine is a fork of. The fork point is commit d8a9528ba2, and this repository keeps the
  history up to it.
- **Eden**, **yuzu**, **Torzu** and **Citra**, the emulators Lichii itself descends from. Their
  authors are named in the copyright lines of the files they wrote.
- **Dynarmic** and the other libraries listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

## Fixes and features taken from Lichii and its forks after the fork point

These were ported by hand, so the history of this repository does not carry their authors'
names. In particular:

- **Fandry96**: lowering of LEA.HI with a carry-out predicate (concept and test design).
- **DuskDarf1**: a `profiles.dat` that cannot be read is never replaced; a moved file keeps its
  source until the copy is whole; releasing presented buffers through fences (concept).
- **marcusbooker77**: file and storage requests bounded by their IPC buffers; a rename of a
  missing file fails cleanly.
- **Vampinity**: scalar guest memory accesses that cross a 4 KiB page boundary (concept and
  helper).
- **jpasqui**: the shadow table for mirrored semaphore releases.
- **Takoroka**, **Duck912**, **jpkto**, **mattpetters** and **exploitizm**: shader lowering,
  storage buffer binding, swapchain and locking fixes from their forks.

Contributors to earlier ports, alphabetically:

a55uka, ale, Andy, BlAnK182C-bak, brickframe, BXYMartin, cerroverb, chuppatricky, cira0100,
CletusYetus, conongnang, DahBard, Daniel Jesús Martín Flores, Dee1, Dimitris Zervas, Dominic,
Dr. Sergio, Duck912, DuskDarf1, Eduardo Gomes, Emílio B. Pedrollo, exploitizm, Fandry96,
Franseven, Frizti, FrsrG, Frysix, Hazmad, Hutch, Iago Freire, janvitos, Jay, JoaoVSF99, Jonas,
jpasqui, jpkto, Kalivins, kdegonia-star, kraibse, Kurebayashi, Liam McFadden, marcusbooker77,
Mateus Augusto de Faria Brito, Matt Artist, mattpetters, Mcm190, Noble-Delta, nyakuoff,
néo Luigi, panicacid, PantACRO4life, Paulius, Paulo Rossatto, PreTenD, pvns1108, Radu Ursache,
rdenno, RsMan-Dev, Sssnowyyy, Takoroka, Vampinity, Walnutoast830, Whovian64, win, Wout Stiens,
ymatrix1, zirulo.

zortos293's own later commits were ported as well.

### Further adaptations from Lichii and its forks

These references name the upstream changes we used, sometimes only in part. The commit IDs
belong to Lichii unless another project is named. Author names follow the original commits.

- **AreChen**: frame generation after a change of frame rate (`6c106191cf`).
- **cerroverb**: wide shader loads (`b9c2460265`).
- **Daniel Jesús Martín Flores**: shader reads and writes, texture formats, services and
  shutdown (`3e8dc5d014`, `71eb1e5d52`, `f510dbc4be`, `3cbc761526`, `e3dcf649d3`,
  `585ffd19f8`, `1ea1d8e993`, `f922f2331b`).
- **danieljesus**: audio effects, Joy-Cons, image clears, shaders and shutdown (`734f65b2a7`,
  `0946e1be06`, `0ebe584965`, `b63a43b762`, `2b69fc3d3c`, `d01fe504aa`, `74f3dda2e3`,
  `9f0f4caf95`, `54dddb3f78`, `d47476a446`, `e42e9336bd`, `eda15dd802`).
- **Danny**: texture channel formats and controller input (`5ae14e2de7`, `a0ea1617fe`).
- **DuskDarf1**: saving settings and Mii data (`6f2eddfaec`).
- **GoatTech-42**: copies of pixels that cross a tile boundary (`8a89f30bee`).
- **Jaimin Layne**: counting visible samples (`27eea918ae`).
- **Kurebayashi**: shader accesses with large address offsets (`4d6b865f2a`).
- **Mendeln00**: touch input (`3ea4a679ef`).
- **sozialamt**: shader arithmetic and memory access (`307632fb16`).
- **Taco**: movie recording service and shader precompilation (`4280030a4e`, `a203a20c69`).
- **Tennis**: preserving the payload of pixel count reports (`35b8cf4746`).
- **Zortos**: shader instructions, image copies, controller input, clock and system services
  (`3e8f0c0efa`, `ad964ede57`, `ce9a6ca748`, `4b6657d544`, `4f7e809adb`, `d75fcc3797`,
  `ccf2d24e94`, `25435c8019`, `9c1f925dc8`, `7d07d4dc22`, `ffb2ab292f`, `0bc3a67e65`,
  `69b529fc05`, `8bedcf085f`, `b16107c9c6`, `2c75e08c99`, `7be28fa9e1`, `5020b81398`,
  `91880da4ce`, `0607ad5d86`, `9f2f5b7e9f`, `5831a5fc8d`, `feb4722ab5`, `70970da107`,
  `da7594db6b`, `272379ee9a`).
- **zortos293**: line drawing, multisampling, shaders and touch input (`4ad2284cd4`,
  `839f425e39`, `9f941dd2aa`, `4c64e409db`, `b9efda456d`, `fb6cd3abac`).
- **kraibse** (Eglantine): half-float conversion for image copies (`556ca226d8`).
- **Taco** (KARichii): geometry shaders, uniform registers and system services (`034de9e62c`,
  `e8a64ae187`, `5282c21d3b`).
- **NNHeadPOV** (Headchii): audio processing (`7df7efc7ed`).

The NDSR layout in [seedds/nxnative](https://github.com/seedds/nxnative) (MIT) was a
reference for the upscaler archive reader. The reader itself was written for MacGlantine.

## KosmicKrisp

The graphics driver is KosmicKrisp, the Vulkan-on-Metal driver of the Mesa project, with this
project's changes (see `kosmickrisp/`). Besides Mesa's authors and ours, the changes include
patches by **Robin Kertels**, **squidbus** and **neudarkness**.

We also adapted these changes from Mesa's KosmicKrisp driver:

- **niltonperimneto**: patch numbers after tessellation ([!47655](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47655)).
- **nivogli**: narrow integer shifts and floating-point values ([!47560](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47560), [!47561](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47561)).
- **Gonic0** and **daniel.neto**: preserving floating-point bit patterns ([!46688](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/46688), [!47835](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47835)).
- **willieabrams**: allocation sizes in the command pool ([!47023](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47023)).

If your work is here and your name is not, or is not the name you want, please open an issue.
