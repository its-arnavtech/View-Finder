"""The 360-degree panorama in one pass: FLUX.2-klein-base-4B with a 360
equirectangular outpaint LoRA (both Apache-2.0). Runs as a helper process.

It needs diffusers 0.41 and transformers 5, which the engine's environment
cannot take (GeoCLIP 1.2.0 breaks under transformers 5), so the engine
starts it with its own small library folder in front of the engine's
PyTorch (flux.py) and talks to it in JSON lines on stdin/stdout. One request
per photo, then the process exits and its GPU memory is gone:

    -> {"op": "panorama", "control": "c.png", "out": "p.png", "prompt": "...", "seed": 1000}
    <- {"ok": true, "seconds": 290.4, "peak_vram_gb": 7.0}

``control`` is the photo on a 2048x1024 equirectangular canvas with pure
green (0, 255, 0) wherever nothing is known. The LoRA paints the whole
world in one go, coherent all round (no per-view seams, no prompt clichés
pressed against the camera), but repaints the photo too; so the photo's own
pixels are pasted back and a band round its border is repainted
(inpainting, LoRA off, on a crop at full resolution) so they meet without a
seam. Measured on an RTX 4060 Laptop: ~5 min per panorama, 7.0 GB peak, the
text encoder run first and unloaded. See docs/3d-engine/MODEL-SURVEY.md.

Imports nothing from the engine: it runs on other library versions.
"""

from __future__ import annotations

import gc
import json
import sys
import time

BASE = "black-forest-labs/FLUX.2-klein-base-4B"
LORA = "nomadoor/flux-2-klein-4B-360-erp-outpaint-lora"
LORA_FILE = "flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors"
LORA_WEIGHT = 0.9  # the LoRA's reference workflow
TRIGGER = ("Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama "
           "(2:1). Keep the horizon level. Match left and right edges.")
NEGATIVE = "text, worst quality, blurry, ugly, people, person, crowd"
BAND_PROMPT = ("a seamless photograph, the scene continues naturally across the frame, consistent lighting, "
               "sharp focus, realistic")
SIZE = (2048, 1024)
STEPS, GUIDANCE = 20, 5.0
# The band round the photo's border repainted to join it to the world
# (pixels of the 2048-wide panorama): outside it, and inside its edge.
BAND_OUTSIDE, BAND_INSIDE, BAND_STRENGTH = 48, 16, 0.85
GREEN = (0, 255, 0)


def _quant(component: str):
    import torch
    from diffusers.quantizers import PipelineQuantizationConfig

    return PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
        components_to_quantize=[component],
    )


def encode(prompts: list[str]):
    """Prompt embeddings from the 4-bit text encoder, which is then unloaded:
    beside the transformer it pushed generation past 8 GB."""
    import torch
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(
        BASE, transformer=None, vae=None, quantization_config=_quant("text_encoder"), torch_dtype=torch.bfloat16
    )
    pipe.text_encoder.to("cuda")
    with torch.no_grad():
        embeds = [pipe.encode_prompt(prompt, device=torch.device("cuda"))[0].cpu() for prompt in prompts]
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return embeds


def load():
    import torch
    from diffusers import Flux2KleinInpaintPipeline, Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(
        BASE, text_encoder=None, tokenizer=None, quantization_config=_quant("transformer"), torch_dtype=torch.bfloat16
    )
    pipe.load_lora_weights(LORA, weight_name=LORA_FILE, adapter_name="erp")
    pipe.set_adapters(["erp"], adapter_weights=[LORA_WEIGHT])
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    band = Flux2KleinInpaintPipeline.from_pipe(pipe)  # the same transformer, no second copy
    band.set_progress_bar_config(disable=True)
    return pipe, band


def band_masks(known, outside: int = BAND_OUTSIDE, inside: int = BAND_INSIDE):
    """(band to repaint, the photo's interior kept exact) round ``known``."""
    import cv2
    import numpy as np

    grown = cv2.dilate(known.astype(np.uint8), np.ones((2 * outside + 1,) * 2, np.uint8)) > 0
    core = cv2.erode(known.astype(np.uint8), np.ones((2 * inside + 1,) * 2, np.uint8)) > 0
    return grown & ~core, core, grown


def crop_box(region, size=SIZE, pad: int = 96) -> tuple[int, int, int, int]:
    """(top, left, height, width) round ``region``, in multiples of 16 (the
    latent patch) and at most ~1 MP so the inpainting pipeline keeps it at
    full size."""
    import numpy as np

    rows, cols = np.nonzero(region)
    top, bottom = max(0, int(rows.min()) - pad), min(size[1], int(rows.max()) + pad)
    left, right = max(0, int(cols.min()) - pad), min(size[0], int(cols.max()) + pad)
    height, width = (bottom - top) // 16 * 16, (right - left) // 16 * 16
    while height * width > 1024 * 1024:
        height, width = height - 16, width - 16
    return top, left, height, width


def panorama(pipe, band_pipe, control, prompt_embeds, negative, band_embeds, seed: int):
    """The world painted round ``control`` (RGB array, green = unknown), the
    photo's pixels kept and joined to it."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    known = ~np.all(control == GREEN, axis=-1)
    generated = pipe(
        image=[Image.fromarray(control)], prompt_embeds=prompt_embeds, negative_prompt_embeds=negative,
        height=SIZE[1], width=SIZE[0], num_inference_steps=STEPS, guidance_scale=GUIDANCE,
        generator=torch.Generator("cuda").manual_seed(seed),
    ).images[0]
    canvas = np.asarray(generated.convert("RGB").resize(SIZE)).copy()
    canvas[known] = control[known]
    band, core, grown = band_masks(known)
    top, left, height, width = crop_box(grown)
    window = (slice(top, top + height), slice(left, left + width))
    pipe.disable_lora()
    try:
        repaint = band_pipe(
            image=Image.fromarray(canvas[window]), mask_image=Image.fromarray((band[window] * 255).astype(np.uint8)),
            prompt_embeds=band_embeds, negative_prompt_embeds=negative, height=height, width=width,
            strength=BAND_STRENGTH, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
            generator=torch.Generator("cuda").manual_seed(seed + 1),
        ).images[0]
    finally:
        pipe.enable_lora()
    repainted = np.asarray(repaint.convert("RGB").resize((width, height))).astype(np.float32)
    weight = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 6)
    weight = np.where(core, 0.0, weight)[window][..., None]
    canvas[window] = (canvas[window].astype(np.float32) * (1 - weight) + repainted * weight).astype(np.uint8)
    canvas[core] = control[core]
    return canvas


def handle(request: dict) -> dict:
    import numpy as np
    import torch
    from PIL import Image

    if request.get("op") != "panorama":
        raise ValueError(f"unknown op {request.get('op')!r}")
    started = time.perf_counter()
    control = np.asarray(Image.open(request["control"]).convert("RGB"))
    if control.shape[:2] != (SIZE[1], SIZE[0]):
        raise ValueError(f"control image must be {SIZE[0]}x{SIZE[1]}")
    prompt = f"{TRIGGER} {request.get('prompt', '')}".strip()
    embeds, negative, band_embeds = encode([prompt, NEGATIVE, BAND_PROMPT])
    pipe, band_pipe = load()
    torch.cuda.reset_peak_memory_stats()
    result = panorama(pipe, band_pipe, control, embeds.to("cuda"), negative.to("cuda"), band_embeds.to("cuda"),
                      int(request.get("seed", 1000)))
    Image.fromarray(result).save(request["out"])
    return {"seconds": round(time.perf_counter() - started, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def main() -> int:
    # Stdout carries the protocol only (libraries print progress bars).
    protocol = sys.stdout
    sys.stdout = sys.stderr
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = {"ok": True, "result": handle(json.loads(line))}
        except Exception as exc:  # reported to the engine, which falls back to SDXL
            reply = {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
        protocol.write(json.dumps(reply) + "\n")
        protocol.flush()
        break  # one panorama per process: exiting returns every byte of GPU memory
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
