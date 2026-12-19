# World Engine desktop app: plan (local only)

The World Engine has moved from the browser to a native app. The desktop app
([desktop/README.md](../../desktop/README.md), v0.2.0, merged in PR #4) is the
product from now on. The browser server stays for phones and debugging.
There is **no cloud** in this plan: every model runs on the user's NVIDIA
GPU. Optimising for the integrated GPU waits until the engine reliably
produces solid worlds.

## Where it stands (2026-10-20)

**The app**

- An Electron window around the engine's own viewer.
- The engine is a child process speaking JSON lines over stdio
  (`view-finder world desktop`), so no network port is opened.
- NVIDIA GPU only. The app checks WebGL, CUDA and the offscreen renderer,
  and refuses to run anywhere else.
- File > Open Photo, drag and drop, recent worlds, GPU status and the
  engine log.
- First-run setup for installed builds: Python environment, CUDA PyTorch,
  models. An NSIS installer via electron-builder.
- Tests: 29 for the app, 7 for the engine side, all passing.

**The engine**, as of 9330548:

- A generated 360° panorama around the photo, then a full 360° world at
  each walking spot: 4 spots on desktop.
- GeoCLIP places the photo where it is sure, and the prompt names the
  region and the kind of country there.
- Depth guidance at the walking spots for nature only. Built places are
  repainted unguided, which fixed issue #3.
- A canopy prompt for upward views; no fog on clear days.
- All on the RTX 4060.

**Measured on the RTX 4060 Laptop, plugged in**

| What | Measurement |
|---|---|
| Desktop world | 17–28 min: ~4–5 for the panorama (skipped when cached), then ~4–5.5 per walking spot |
| VRAM | 7.1 of 8 GB at peak. Over 8 GB it spills into system RAM and runs about 5× slower |
| On battery | The GPU is held to ~28 W instead of 60–100 W: builds take about twice as long and drain the battery |
| Weak chargers | A ~65 W charger drained the battery from 21% to 11% during a build, even plugged in |
| System RAM | Only 1.2–3.8 GB of 23 GB free while building, with the user's other apps open |

**Open quality issues**, seen on the lake, street and corridor test photos:

- **Streets:** a few odd generated details at the side walking spots (a
  crossed marking, a tree standing in the road).
- **6.5 m in:** looking back toward the start, a pale, sand-like patch
  (pine lake).
- **Scale:** occasionally a huge close-up object right beside the start
  point (a tree trunk).
- **Sharpness:** looking up is sharper than it was, but generation tops out
  at ~10 px per degree, so the viewer magnifies it ~1.8× on a large window.

## What the app is missing

1. **Control over a running build.** There is no way to cancel it, no queue
   view, and progress is one bar with a stage name and no time estimate.
2. **Power awareness.** A 20-minute build needs the machine plugged in and
   awake. Today the app neither warns on battery nor keeps the computer from
   sleeping.
3. **Finishing.** Nothing notifies when a world is ready. Building is a
   wait, so the user should be free to leave.
4. **A library.** Recent worlds show as names only: no thumbnails, no
   delete or rename, no "open in folder" per world. Worlds built earlier by
   the server (`local-data/worlds`) are not shown.
5. **A way to judge the engine.** There is no one-step way to run a set of
   photos and see how the engine did.
6. **Settings.** These are environment variables today (`VIEWFINDER_GPU`,
   `VIEWFINDER_ENGINE_ARGS`, quality).
7. **An installer proven on a clean machine.** It is unsigned (SmartScreen
   will warn), has no disk-space check for the ~13 GB, and model downloads
   have no resume.

## Plan

### D1. Measure the engine (first, because everything else is judged by it)

**Status: built.** `view-finder world eval` (evaluate.py), the set in
`benchmark-harness/world_eval_set.json` (33 photos, 10 core), the
walkthrough in the package (walkthrough.py), and
`benchmark-harness/world_ab.py`. Not built yet: the seams signal, and a
first full run to set the baseline.

- **An evaluation set** of 20–30 photos covering every kind the engine
  claims: lake, forest, mountain, desert, beach, gorge, overlook, city
  street, country road, square, room, corridor, church, airplane cabin, car,
  a photo with people, a night photo, a blurry or ambiguous one. Taken from
  `images/` (country-named) plus the user's own. Photos stay local.
- **`view-finder world eval`**, one command:
  - builds the set through the same engine as the app (panorama cache on);
  - writes per photo: build time per stage, peak VRAM, GeoCLIP region and
    trust, the scene prompt, and the walkthrough sheet
    (`benchmark-harness/world_walk.py`);
  - computes simple automatic signals: hole fraction, sharpness by height,
    seams;
  - produces one HTML report to page through.
- **A single-view A/B tool** in `benchmark-harness/`, so a fix can be judged
  in seconds, not 25-minute rebuilds. The local prototype is what found the
  ripple rings and the warped walls.
- **The bar:** "solid" means no tears, melted structure, ripples, figures
  or haze at any walking spot, and the place is recognisably the photo's.
  Track the pass rate per kind of scene.

### D2. The app: control, power, notifications, library

- **Cancel:** a Cancel button and a `cancel` op in the protocol, which stops
  between views. Keep the panorama cache, so a rebuild skips it.
- **Progress:**
  - progress per walking spot ("Walking spot 2 of 4"), with a time estimate
    from measured stage times;
  - show the queue when a second photo is dropped.
- **Power:**
  - keep the computer awake while building (Electron `powerSaveBlocker`);
  - warn when a build starts on battery;
  - pause between views when the battery falls below ~25% or is draining
    while plugged in (weak charger), and resume when it recovers.
- **Notifications:** a Windows notification when a world is ready or a
  build fails, and the taskbar progress bar (`setProgressBar`).
- **Library:**
  - thumbnails: the start view, rendered by the engine at export;
  - rename, delete, open folder, export `.glb`;
  - import worlds from `local-data/worlds`.
- **Settings window:**
  - default quality;
  - GPU policy, with a clear warning;
  - where worlds are kept;
  - location on or off (`VIEWFINDER_WORLD_LOCATE`), with the privacy note
    shown.
- **Robustness:** if the engine crashes mid-build, the app says so and
  offers to retry. The engine log is attached to the error.

### D3. Engine quality (local models only)

Driven by D1's report. **The main route is now swapping in pretrained
models**, not tuning the current pipeline. See
[MODEL-SURVEY.md](MODEL-SURVEY.md):

- MoGe-2 for the field of view: done.
- A one-pass 360° panorama with FLUX.2-klein-base-4B and a 360 outpaint
  LoRA: the panorama for outdoor photos (rooms keep the SDXL views).
- Next: walking spots. Their SDXL views are still the weakest part of a
  FLUX world.
- Depth Anything 3 for joint depth across views.

All MIT or Apache-2.0, all within 8 GB.

Other known work:

- **Generated oddities in built places:** a tree in the road, crossed
  markings. Ideas: road- and street-aware negative prompts, and checking
  repainted views against the panorama's layout.
- **Pale patches at far walking spots:** check colour against the source
  bubble and re-run the view when it drifts.
- **Scale of near objects:** compare an object's depth with the size the
  model drew it at.
- **People and figures in generated areas:** the negative prompt is not
  enough. Detect and repaint, reusing the project's person detector
  (`--crop-person`).
- **Sharpness:** a higher-resolution panorama on the `high` profile
  (narrower views), and a detail pass on near surfaces.
- **Better local depth models, licence permitting:** Depth Anything V2
  Base/Large are CC-BY-NC, so not usable as a default. Candidates to check
  on Hugging Face: MoGe, Depth Pro, Metric3D, each for its licence and VRAM
  at 8 GB.

### D4. Speed (local)

**Target:** a desktop world in 8–10 minutes on the RTX 4060 Laptop, without
losing quality.

- **Fewer denoising steps:** distilled SDXL variants (SDXL-Lightning, DMD2,
  LCM-LoRA), checked for licence and inpainting support. The walking-spot
  repaints run at strength 0.7–0.9, where few-step models do well.
- **Less wasted work:** skip views with nothing to repaint (partly done);
  overlap CPU work (depth stitching, meshing) with the next view's
  generation.
- **Faster runtime:** `torch.compile` or channels-last for the UNet;
  measure fp16 against bf16.
- **Memory headroom:** keep peak VRAM under ~7 GB, so it never spills when
  the user has other apps open.

### D5. Installer and first run (no cloud)

- Test the installer on a clean Windows user account: Python detection,
  venv, CUDA PyTorch, models.
- **First-run guard rails:**
  - a disk-space check (~13 GB, plus space for worlds);
  - an NVIDIA driver version check;
  - resumable model downloads with progress, and checksum checks;
  - optionally, install the models from a folder or USB drive with no
    network.
- Code signing, to avoid SmartScreen warnings. This needs a certificate, so
  it is the user's decision.
- An uninstaller that offers to delete the runtime, models and worlds.

### Later (deferred by decision)

- The integrated-GPU path, once the engine is solid on NVIDIA.
- A cloud backend (`ViewBackend` already allows one).
- macOS (no CUDA, so it needs another backend).

## Order

1. **D1:** the evaluation set and report, so every later change is
   measured.
2. **D2:** cancel, power and notifications. These remove the biggest daily
   frustrations: a stuck-looking build, a drained battery, waiting by the
   screen.
3. **D3 and D4,** alternating, judged by D1.
4. **D2:** the library and settings.
5. **D5.**

Each step lands as tested commits on `3D-engine` and merges to `main` when
the user says so.
