"""The 360-degree panorama in one pass: FLUX.2-klein-base-4B with a 360
equirectangular outpaint LoRA (both Apache-2.0). Runs as a helper process.

It needs diffusers 0.41 and transformers 5, which the engine's environment
cannot take (GeoCLIP 1.2.0 breaks under transformers 5), so the engine
starts it with its own small library folder in front of the engine's
PyTorch (flux.py) and talks to it in JSON lines on stdin/stdout. One request
per photo, then the process exits and its GPU memory is gone:

    -> {"op": "panorama", "control": "c.png", "out": "p.png", "prompt": "...", "seed": 1000}
    <- {"ok": true, "seconds": 290.4, "peak_vram_gb": 7.1}

``control`` is the photo on a 2048x1024 equirectangular canvas with pure
green (0, 255, 0) wherever nothing is known. The LoRA paints the whole
world in one go, coherent all round (no per-view seams, no prompt clichés
pressed against the camera). Left alone it repaints the photo too, and its
world then carries on from its own version of the place, not the photo's;
so the photo is pinned in place while it paints (see ``panorama``).
Measured on an RTX 4060 Laptop: ~5 min per panorama, 7.1 GB peak, the text
encoder run first and unloaded. See docs/3d-engine/MODEL-SURVEY.md.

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
SIZE = (2048, 1024)
STEPS, GUIDANCE = 20, 5.0
# Rings of latent tokens (16 px each) inside the photo's edge left to the
# model, so the photo's border is painted, not pasted.
PIN_INSET = 1
# The photo's own pixels fade in over this many pixels inside its edge.
FEATHER = 16
# The painted world's colour follows the photo's along its edge (read over
# RING pixels inside it) and lets go over about REACH pixels; the two ends of
# the panorama meet over WRAP_REACH. All at 2048 wide.
RING, REACH, WRAP_REACH = 24, 160, 256
# A colour difference (RGB levels) beyond about this is a different thing,
# not a colour cast.
CAST = 40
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
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(
        BASE, text_encoder=None, tokenizer=None, quantization_config=_quant("transformer"), torch_dtype=torch.bfloat16
    )
    pipe.load_lora_weights(LORA, weight_name=LORA_FILE, adapter_name="erp")
    pipe.set_adapters(["erp"], adapter_weights=[LORA_WEIGHT])
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def pinned_tokens(known, size=SIZE, inset: int = PIN_INSET):
    """The latent tokens (16x16 pixels each) wholly inside the photo, less
    ``inset`` rings of them: pinned to the photo. The rest are painted."""
    import cv2
    import numpy as np

    rows, cols = size[1] // 16, size[0] // 16
    cells = known[: rows * 16, : cols * 16].reshape(rows, 16, cols, 16).all(axis=(1, 3)).astype(np.uint8)
    if inset:
        cells = cv2.erode(cells, np.ones((2 * inset + 1,) * 2, np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cells > 0


def photo_latents(pipe, control):
    """``control`` as packed latents [1, tokens, 128], as the pipeline makes
    its own: encoded, patchified, normalised."""
    import torch
    from PIL import Image

    image = pipe.image_processor.preprocess(Image.fromarray(control), height=SIZE[1], width=SIZE[0])
    with torch.no_grad():
        latents = pipe._encode_vae_image(image.to("cuda", pipe.vae.dtype), generator=None)
    return pipe._pack_latents(latents)


def match_colours(generated, photo, region, max_gain: float = 1.1):
    """``generated`` with one gain and an offset per channel fitted so that
    over ``region`` it matches ``photo``. The VAE decodes the whole panorama
    at once (group norms), so the painted world tints even the pinned photo:
    measured, blue up 15-35 levels. The pinned region shows how much. One
    gain for all three channels, and a small one: a gain per channel (1.26
    on green in the corridor) tripled the green the add-on's canvas had
    spilled onto the painted walls."""
    import numpy as np

    source = generated[region].astype(np.float64)
    target = photo[region].astype(np.float64)
    centred = source - source.mean(axis=0)
    gain = float((centred * (target - target.mean(axis=0))).sum() / max((centred ** 2).sum(), 1e-6))
    gain = float(np.clip(gain, 1 / max_gain, max_gain))
    offset = target.mean(axis=0) - gain * source.mean(axis=0)
    return (generated * gain + offset).clip(0, 255).astype(np.uint8)


def _blur_wrapped(image, sigma: float):
    """Gaussian blur that wraps round left-right, as the panorama does."""
    import cv2
    import numpy as np

    pad = min(image.shape[1], int(3 * sigma) + 1)
    wide = np.concatenate([image[:, -pad:], image, image[:, :pad]], axis=1)
    return cv2.GaussianBlur(wide, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)[:, pad:-pad]


def harmonise(generated, control, known, ring: int = RING, reach: int = REACH):
    """The painted world's colours bent to the photo's along its edge, fading
    out over ``reach`` pixels. Pinned, the model still paints its own sky:
    the pine lake's photo, hazy at the horizon, sat in a deeper blue as a
    pale box. Only the colour moves (a smooth field, 1/4 scale), never the
    detail. The difference is read over the ``ring`` of pixels inside the
    photo's edge, where both are known, and spread outward."""
    import cv2
    import numpy as np

    height, width = known.shape
    small = (width // 4, height // 4)
    inner = cv2.erode(known.astype(np.uint8), np.ones((2 * ring + 1,) * 2, np.uint8)) > 0
    difference = control.astype(np.float32) - generated.astype(np.float32)
    # A cast, not a different thing: where the model painted sky beside the
    # photo's trees the difference is the trees, and spreading it smudged
    # them across the sky. Large differences barely count.
    alike = np.exp(-(np.linalg.norm(difference, axis=-1) / CAST) ** 2)
    band = (known & ~inner) * alike
    difference = cv2.resize(difference * band[..., None], small, interpolation=cv2.INTER_AREA)
    band = cv2.resize(band.astype(np.float32), small, interpolation=cv2.INTER_AREA)
    # Normalised convolution, coarse to fine: every pixel near the photo
    # gets the local average difference along the nearest stretch of edge.
    field = np.zeros_like(difference)
    for sigma in (64, 32, 16, 8, 4):
        weight = _blur_wrapped(band, sigma)
        local = _blur_wrapped(difference, sigma) / np.maximum(weight, 1e-6)[..., None]
        trust = np.clip(weight / 0.05, 0, 1)[..., None]
        field = trust * local + (1 - trust) * field
    outside = cv2.resize((~known).astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, 5) * 4
    falloff = np.exp(-distance / reach)[..., None]
    field = cv2.resize(field * falloff, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(generated + field, 0, 255).astype(np.uint8)


def close_wrap(panorama, reach: int = WRAP_REACH):
    """The panorama's left and right edges, which meet behind the viewer,
    brought to the same colour: each side takes half the step, fading out
    over ``reach`` columns. The LoRA keeps their content continuous but not
    always their light (a lit cliff beside a shaded one)."""
    import cv2
    import numpy as np

    image = panorama.astype(np.float32)
    step = image[:, :4].mean(axis=1) - image[:, -4:].mean(axis=1)  # (rows, 3)
    step = cv2.GaussianBlur(step[:, None, :], (0, 0), sigmaX=0.1, sigmaY=12)[:, 0, :]
    ramp = np.clip(1 - np.arange(reach) / reach, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)  # smoothstep: no kink where it ends
    image[:, :reach] -= step[:, None, :] / 2 * ramp[None, :, None]
    image[:, -reach:] += step[:, None, :] / 2 * ramp[::-1][None, :, None]
    return np.clip(image, 0, 255).astype(np.uint8)


def join(generated, control, known, feather: int = FEATHER):
    """The photo's own pixels in ``generated``, fading in over ``feather``
    pixels inside its edge."""
    import cv2
    import numpy as np

    core = cv2.erode(known.astype(np.uint8), np.ones((2 * feather + 1,) * 2, np.uint8)) > 0
    weight = np.where(known, cv2.GaussianBlur(core.astype(np.float32), (0, 0), feather / 2), 0.0)[..., None]
    canvas = (generated * (1 - weight) + control * weight).astype(np.uint8)
    canvas[core] = control[core]
    return canvas


def panorama(pipe, control, prompt_embeds, negative, seed: int):
    """The world painted round ``control`` (RGB array, green = unknown), the
    photo's pixels kept and joined to it.

    Pinned: after every denoising step the photo's tokens are set to the
    photo at that step's noise level, (1 - sigma) * photo + sigma * noise,
    with the noise the run started from (as RePaint does). The LoRA still sees
    the whole control as its reference, so it paints the world round a photo
    it cannot move: walls, horizon and light carry on from the photo's own.
    Left to repaint the photo, its world carried on from its own version of
    the place, and pasting the photo back left a step at the seam."""
    import numpy as np
    import torch
    from PIL import Image

    known = ~np.all(control == GREEN, axis=-1)
    photo = photo_latents(pipe, control)
    noise = torch.randn((1, pipe.transformer.config.in_channels, SIZE[1] // 16, SIZE[0] // 16),
                        generator=torch.Generator("cuda").manual_seed(seed), device="cuda", dtype=photo.dtype)
    tokens = pinned_tokens(known)
    pinned = torch.from_numpy(tokens.reshape(-1)).to("cuda")[None, :, None]
    start = pipe._pack_latents(noise)

    def pin(pipe_, i, t, tensors):
        sigma = float(pipe_.scheduler.sigmas[i + 1])  # where this step left the latents; 0 after the last
        latents = tensors["latents"]
        target = ((1 - sigma) * photo + sigma * start).to(latents.dtype)
        return {"latents": torch.where(pinned, target, latents)}

    generated = pipe(
        image=[Image.fromarray(control)], prompt_embeds=prompt_embeds, negative_prompt_embeds=negative,
        height=SIZE[1], width=SIZE[0], num_inference_steps=STEPS, guidance_scale=GUIDANCE, latents=noise,
        callback_on_step_end=pin,
    ).images[0]
    generated = np.asarray(generated.convert("RGB").resize(SIZE))
    return finish(generated, control, known, np.kron(tokens, np.ones((16, 16), bool)))


def finish(generated, control, known, pinned):
    """The decoded panorama made one with the photo: its colours matched to
    the photo's (over the ``pinned`` pixels), bent to meet it at its edge,
    the photo's own pixels faded in, and the panorama's two ends matched."""
    matched = match_colours(generated, control, pinned)
    return close_wrap(join(harmonise(matched, control, known), control, known))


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
    embeds, negative = encode([prompt, NEGATIVE])
    pipe = load()
    torch.cuda.reset_peak_memory_stats()
    result = panorama(pipe, control, embeds.to("cuda"), negative.to("cuda"), int(request.get("seed", 1000)))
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
