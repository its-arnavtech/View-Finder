# Pretrained models for the World Engine (Hugging Face survey, 2026-10-20)

Goal: build a solid 3D world from **any** photo with pretrained models, with
no training of our own, running locally on an RTX 4060 Laptop (8 GB VRAM,
23 GB RAM). Licences and sizes below are read from the Hub's model cards on
2026-10-20.

## Why the current pipeline hits a ceiling

Seen on a slot canyon and a Zion canyon photo in the desktop app:

- **Torn foliage at the start point.** The photo itself shatters into
  shards and streaks at depth edges. It is meshed from one relative depth
  map (Depth Anything V2 Small), whose edges are soft, so the mesh is cut in
  the wrong places.
- **Walls far too close and blurry.** Scale comes from assuming the eye is
  1.6 m above a ground plane. In a canyon or a close-up that guess is wrong,
  and every walking spot is then painted from a stretched render.
- **Seams and slivers.** The panorama is painted as 11 separate SDXL views,
  and depth is estimated per view and stitched. The views disagree at their
  edges.

Each of these is a weakness of a component, and each component has a
better pretrained replacement on the Hub.

## End-to-end world models: not usable here

| Model | What it does | Licence | Weights | Why not |
|---|---|---|---|---|
| `nvidia/Lyra-2.0` | One image to an explorable 3DGS world (WAN-14B) | NVIDIA internal research only | 97 GB | Research only; H100 |
| `tencent/HY-World-2.0` | Image/text to a 3D world: HY-Pano-2.0 plus WorldMirror-2.0 | Tencent community (`tencent-hy-world-2.0-community`) | 175 GB (panorama model 169 GB) | Panorama model far beyond 8 GB |
| `tencent/HY-WorldPlay` | Interactive world video | Tencent community | 34–42 GB per model | Multi-GPU (4×) |
| `Skywork/Matrix-3D` | Panorama video to 3D world | MIT | LoRAs on Wan 2.1/2.2 | ≥12–16 GB even in low-VRAM mode; ~1 h per video on an A800 |
| `imlixinyang/FlashWorld` | Image to a 3DGS scene in seconds (WAN2.2-5B) | CC BY-NC-SA 4.0 | 21 GB | Non-commercial; too large |
| `tencent/HunyuanWorld-1` | Panorama to layered world (FLUX.1-dev LoRAs) | Tencent community, on a non-commercial base | 1.6 GB + FLUX.1-dev | "Lite" needs 24 GB |

These are the right ideas, but at data-centre scale. They become candidates
only if a cloud backend is ever allowed. The local path is to swap
components.

## Components that fit 8 GB

| Slot | Today | Candidate | Licence | Size | Expected effect |
|---|---|---|---|---|---|
| Geometry of the photo and panorama | Depth Anything V2 Small (relative depth) | **MoGe-2** `Ruicheng/moge-2-vitl-normal` / **MoGe-3** `Ruicheng/moge-3-vitl` | MIT | 1.3 / 1.5 GB | Metric scale from the image itself (no eye-height guess, so canyons stop being "far too close"); much sharper object boundaries (fewer torn edges); normals; panorama inference built in |
| Depth consistent across many views | Per-view estimate, aligned by hand | **Depth Anything 3** `depth-anything/DA3-BASE`, `DA3METRIC-LARGE` | Apache-2.0 (Large and Giant are CC BY-NC) | 0.5 / 1.3 GB | One consistent geometry (and camera poses) for all views of a walking spot at once: no seams or slivers between views |
| The 360° panorama | 11 SDXL inpainting views | **FLUX.2-klein-base-4B** + **`nomadoor/flux-2-klein-4B-360-erp-outpaint-lora`** | Apache-2.0, both | 7.8 GB transformer + 8 GB text encoder; LoRA 46 MB | The photo placed on a 2:1 canvas and the whole panorama painted in one pass, trained for seam and horizon continuity; no per-view haze or seams |
| Reconstruction from generated views | Our meshing | `tencent/HY-World-2.0` → HY-WorldMirror-2.0 (1.2B) | Tencent community | 5.1 GB | Feed-forward point maps and 3DGS from several views. Fit at 8 GB unverified (the paper's numbers start at 32 views on data-centre GPUs) |
| Near-field view of the photo | Mesh layers | `apple/Sharp` | Apple research licence (`apple-amlr`) | 2.8 GB | 3D Gaussians from one photo in under a second, sharp under head motion. Research-only, so not a default |
| Painting the walking spots | SDXL inpainting + depth ControlNet | FLUX.2-klein-4B (edit or inpaint) | Apache-2.0 | as above | Better detail and prompt following than SDXL. It cannot stay loaded beside SDXL in 8 GB, so one replaces the other |

Also seen, not recommended:

- `facebook/map-anything`: CC BY-NC.
- `apple/DepthPro-hf`: Apple research licence.
- Panorama LoRAs on FLUX.1-dev (DiT360, LayerPano3D) and FLUX.2-klein-9B:
  non-commercial base models.

## Running FLUX.2-klein on 8 GB

- The transformer in bf16 is 7.8 GB, so it needs fp8 or 4-bit quantization
  (diffusers' GGUF/bnb loaders).
- The 8 GB text encoder runs once per prompt, then is unloaded.
- It needs a newer `diffusers` than the pinned 0.35.2. Check that against
  GeoCLIP's pin of transformers 4.57.
- The add-on's author warns that the distilled model gives poor results, so
  it needs the base model with CFG: roughly 2× the steps of a distilled
  model.
- Expect a few minutes per 2048×1024 panorama on the 4060. That is
  comparable to today's ~4–5 minutes for 11 SDXL views, but one coherent
  image.

## Recommendation (all MIT or Apache-2.0, all local)

1. **MoGe-2 (or MoGe-3) for geometry.** Smallest change, biggest expected
   effect: real scale, sharp edges. Judge it on the canyon, the pine lake
   and the street with `view-finder world eval`.
2. **FLUX.2-klein-base-4B with the 360° outpaint add-on for the panorama.**
   Prototype it separately first and measure VRAM and time on the 4060.
3. **Depth Anything 3 (Base or Metric-Large) for joint depth** across a
   walking spot's views.
4. Later: Gaussian splats for the near field, built from MoGe's point map
   by our own code, since SHARP's licence is research-only.

## Measured here

**MoGe-2 against Depth Anything V2 Small**, on seven photos (the
canyon, pine lake, slot canyon, road, coffee cup, corridor, forest):

- **Edges:** about the same. MoGe-2 is clearly crisper only on the pine
  lake's tree line (edge alignment 0.85 against 0.68). Neither fixes torn
  foliage in the photo: that comes from meshing a thin branch in front of
  a far background as one sheet.
- **What MoGe-2 adds:**
  - real-world distances: a cup at 0.3–1.4 m, a corridor at 2–11 m, a slot
    canyon at 4–32 m;
  - a sky mask, and good surface normals;
  - the camera's field of view (see below).
- **Speed:** 0.3 s per photo, 0.7 GB of VRAM in fp16.

**Field of view.** None of the 2,010 test photos in `images/` carries a
focal length, so the engine assumed a 26 mm lens for all of them. On 80
photos with known focal lengths (`local-data/landmarks`):

| Estimate | Median error | Within 10 % |
|---|---|---|
| MoGe-2 | 18 % | 28 % |
| 26 mm default | 37 % | 12 % |

MoGe-2 was closer on 89 % of the photos. It is now used when EXIF has
none (`fov.py`).

**Why the slot-canyon world failed** (desktop app, 2026-10-20): CLIP
called a wide Zion canyon "a narrow slot canyon with a river", and SDXL
painted huge rounded slot-canyon walls right beside the camera, under a pink
sky. The panorama followed the label, not the photo. A whole-panorama
outpainter conditioned on the photo itself (the FLUX.2-klein add-on) is the
candidate fix. The input photo was also only 638×480.

**FLUX.2-klein-base-4B + 360 ERP outpaint LoRA**
(`benchmark-harness/proto_flux2_pano.py`, 4-bit NF4, the text encoder run
once and unloaded first):

| Mode | Size | Time / panorama | Peak VRAM | Result |
|---|---|---|---|---|
| Edit, the LoRA's own mode (canvas as reference) | 2048×1024 | 5.1–5.4 min | 7.0 GB | One coherent world all round, true to the photo's kind of place: a desert canyon with buttes, an open Ontario lake with islands, an arid plain with a track. **But the photo itself is repainted**, not kept |
| Inpaint, with the canvas as reference | 2048×1024 | – | spilled past 8 GB | Stopped after 35 min |
| Inpaint, no reference | 1440×720 (pipeline caps ~1 MP) | 2.9–3.0 min | 4.6 GB | The photo kept exactly. The lake world fits around it; the canyon world does not (a green forest under a teal sky). A hard edge and colour shift at the photo's border |

Compared with today's 11 SDXL views, edit mode removes the prompt-driven
clichés: no giant slot-canyon walls pressed against the camera, no
overhanging trunks, no pink sky. Indoors it is weaker. With the trigger
words alone, the Gothic corridor became a big white hall with furniture and
a few people, so the engine's scene description ("empty", the style) would
go after the trigger.

**Keeping the photo** (canyon, pine lake, an arid plain; 2026-10-21):

| Method | Time | Result |
|---|---|---|
| Hybrid: edit mode, the photo pasted back, a band round it repainted (inpaint, LoRA off) | 5.1 min + 0.8–1.4 min | The photo kept, but the world does not carry on from it: the canyon's red walls stop dead against a green hillside. The band repaint also left blocky patches |
| **Pinned** edit mode: after every step the photo's latent tokens are reset to the photo at that step's noise level (RePaint); the LoRA keeps the canvas as its reference | 4.9–5.2 min, 7.1 GB | The world grows out of the photo: the canyon's walls continue as red cliffs beyond its edge, and the lake's shore and islands carry on |

Two details of the pinned method:

- **Colour.** The VAE decodes the whole panorama at once (group norms), so the
  painted world tints even the pinned photo, blue up by 15–35 levels.
  Decoding the photo's own latents inside the painted ones reproduced the
  tint exactly. A per-channel gain and offset fitted over the pinned region
  takes it off the whole panorama (error against the photo 16 → 10–15, the
  VAE's own round trip is 8–10).
- **The edge.** One ring of tokens inside the photo's edge is left to the
  model, and the photo's pixels fade in over 16 px.

- **The edge, the sky, and behind.** Pinned or not, the model paints its own
  sky. The pine lake's hazy photo sat in a deeper blue as a pale box. A
  smooth colour field fixes it: the difference along the photo's edge,
  spread outward and fading over ~160 px. Differences too large to be a
  cast are ignored, because spreading "trees minus sky" smudged the sky.
  The panorama's two ends, which meet behind you, also differed in light;
  each side takes half the step over 256 columns.

**Whole worlds, SDXL views against the FLUX panorama** (mobile, the same
engine otherwise, `local-data/world-eval/builds-{sdxl,flux}`, 2026-10-21):

| Photo | SDXL views | FLUX panorama |
|---|---|---|
| Zion canyon (the user's) | Slot-canyon walls all round the camera; walking in leads into an Antelope-style slot | An open Zion valley: red cliffs on every side, desert scrub. But the walking spot's SDXL views still painted slot walls, prompted with CLIP's "narrow slot canyon" |
| Pine lake | Underwater rock shelves, trees pressing in, mismatched light | An open lake ringed by pine shore and islands, consistent at the walking spot too |
| Gothic corridor | A clean Gothic cloister | Walls lit green: the add-on's green canvas spills into rooms |

So:

- **Outdoors, FLUX makes the panorama**, wherever it's installed.
- **Rooms keep the SDXL views** (`surround.py`).
- **At walking spots in a FLUX world**, out in nature, the SDXL views are
  prompted without CLIP's name for the place, only GeoCLIP's country and
  region and the light (`flux.follow_panorama`).

Time: about 10–11 min a world against 7–8.5 with SDXL, ~6 min of it the
panorama.

**Integration.** diffusers 0.41 needs huggingface_hub ≥ 1.32 and
transformers 5, and GeoCLIP's pin keeps transformers 4.57. So the panorama
runs in a helper process (`viewfinder/world/flux_worker.py`) on the
engine's PyTorch, with its own library folder: `local-data/flux-libs` in a
checkout, `runtime/flux-libs` beside the desktop app's runtime.

- **Install:** `view-finder world setup --flux` (the app's setup runs it).
- **Off switch:** `VIEWFINDER_PANORAMA=sdxl`.
- **Memory:** SDXL is released while the helper runs and read back from
  disk after, in 5 s. Parked in RAM it took 8.3 GB, and with the helper
  loading its own weights a 24 GB laptop fell to 0.2 GB free.
- **Offline:** the helper runs with `HF_HUB_OFFLINE=1`.

## Sources

- Model cards on huggingface.co for every repository named above, read
  through the Hub API on 2026-10-20 (licence, files, sizes).
- Lyra 2.0: https://arxiv.org/abs/2604.13036
- HY-World 2.0: https://arxiv.org/abs/2604.14268
- Matrix-3D: https://github.com/SkyworkAI/Matrix-3D
- FlashWorld: https://arxiv.org/abs/2510.13678
- MoGe-2: https://arxiv.org/abs/2507.02546
- MoGe-3: https://arxiv.org/abs/2607.17967
- SHARP: https://github.com/apple/ml-sharp
