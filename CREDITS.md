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

Everyone whose commits were ported, alphabetically:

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

## KosmicKrisp

The graphics driver is KosmicKrisp, the Vulkan-on-Metal driver of the Mesa project, with this
project's changes (see `kosmickrisp/`). Besides Mesa's authors and ours, the changes include
patches by **Robin Kertels**, **squidbus** and **neudarkness**.

If your work is here and your name is not, or is not the name you want, please open an issue.
