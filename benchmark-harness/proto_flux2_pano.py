"""Prototype: the 360-degree panorama in one pass with FLUX.2-klein-base-4B and
the 360 ERP outpaint LoRA (both Apache-2.0), instead of 11 SDXL views.

Runs with the isolated libraries in local-data/proto-libs/flux2 (diffusers
0.41 needs huggingface_hub >= 1.32, which the engine's environment cannot
take while GeoCLIP pins transformers 4.57):

    set PYTHONPATH=local-data/proto-libs/flux2
    .venv/Scripts/python.exe benchmark-harness/proto_flux2_pano.py OUT_DIR photo [photo ...]

For each photo: MoGe-2 estimates its field of view; the photo is projected
onto a 2048x1024 equirectangular canvas exactly as the engine does
(panorama.photo_to_equirect) with green where nothing is known; FLUX.2-klein
(4-bit NF4 transformer and text encoder) fills the green. Writes
<name>_control.png and <name>_pano.png, and prints time and peak VRAM.
See docs/3d-engine/MODEL-SURVEY.md.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from viewfinder.world.camera import intrinsics_for  # noqa: E402
from viewfinder.world.panorama import photo_to_equirect  # noqa: E402

BASE = "black-forest-labs/FLUX.2-klein-base-4B"
LORA = "nomadoor/flux-2-klein-4B-360-erp-outpaint-lora"
LORA_FILE = "flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors"
TRIGGER = ("Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama "
           "(2:1). Keep the horizon level. Match left and right edges.")
SIZE = (2048, 1024)


def field_of_view(rgb: np.ndarray) -> float:
    """Horizontal field of view (degrees) from MoGe-2."""
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").cuda().eval().half()
    with torch.no_grad():
        x = torch.tensor(rgb / 255.0, dtype=torch.float16, device="cuda").permute(2, 0, 1)
        fx = model.infer(x)["intrinsics"][0, 0].item()  # normalised by image width
    del model
    torch.cuda.empty_cache()
    return math.degrees(2 * math.atan(0.5 / fx))


def control_image(rgb: np.ndarray, hfov: float) -> Image.Image:
    camera = intrinsics_for(rgb.shape[1], rgb.shape[0], focal_35mm=18.0 / math.tan(math.radians(hfov) / 2))
    panorama, known = photo_to_equirect(rgb, camera, *SIZE)
    panorama[~known] = (0, 255, 0)
    return Image.fromarray(panorama)


NEGATIVE = "text, worst quality, blurry, ugly"  # the LoRA's reference workflow


def _quant(component: str):
    from diffusers.quantizers import PipelineQuantizationConfig

    return PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
        components_to_quantize=[component],
    )


def encode(prompts: list[str]) -> list[torch.Tensor]:
    """Prompt embeddings with the text encoder alone (4-bit, ~2.6 GB), which
    is then unloaded: kept beside the transformer it pushed generation past
    8 GB and into system memory."""
    import gc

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


def load_pipeline(mode: str = "edit"):
    from diffusers import Flux2KleinInpaintPipeline, Flux2KleinPipeline

    cls = Flux2KleinInpaintPipeline if mode == "inpaint" else Flux2KleinPipeline
    pipe = cls.from_pretrained(
        BASE, text_encoder=None, tokenizer=None, quantization_config=_quant("transformer"), torch_dtype=torch.bfloat16
    )
    pipe.load_lora_weights(LORA, weight_name=LORA_FILE, adapter_name="erp")
    pipe.set_adapters(["erp"], adapter_weights=[0.9])
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--prompt", default="", help="extra text after the trigger words")
    parser.add_argument("--mode", choices=("edit", "inpaint"), default="edit",
                        help="edit: the LoRA's own mode, repaints the whole canvas; inpaint: keeps the photo's "
                             "pixels and paints only the green")
    parser.add_argument("--reference", action="store_true",
                        help="inpaint: also give the canvas as a reference image (the LoRA's training input); "
                             "doubles the tokens and spills past 8 GB at 2048x1024")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for photo in args.photos:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(photo)).convert("RGB"))
        hfov = field_of_view(rgb)
        control = control_image(rgb, hfov)
        control.save(args.out / f"{photo.stem[:24]}_control.png")
        jobs.append((photo, hfov, control))
        print(f"{photo.name[:40]}: hFOV {hfov:.0f} deg", flush=True)

    started = time.perf_counter()
    positive, negative = encode([f"{TRIGGER} {args.prompt}".strip(), NEGATIVE])
    print(f"prompts encoded in {time.perf_counter() - started:.0f} s", flush=True)
    started = time.perf_counter()
    pipe = load_pipeline(args.mode)
    print(f"pipeline loaded in {time.perf_counter() - started:.0f} s; VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB",
          flush=True)
    for photo, hfov, control in jobs:
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        common = dict(
            prompt_embeds=positive.to("cuda"), negative_prompt_embeds=negative.to("cuda"), height=SIZE[1],
            width=SIZE[0], num_inference_steps=args.steps, guidance_scale=args.guidance,
            generator=torch.Generator("cuda").manual_seed(args.seed),
        )
        if args.mode == "inpaint":
            green = np.all(np.asarray(control) == (0, 255, 0), axis=-1)
            mask = Image.fromarray((green * 255).astype(np.uint8))
            reference = [control] if args.reference else None
            image = pipe(image=control, mask_image=mask, image_reference=reference, strength=1.0, **common).images[0]
        else:
            image = pipe(image=[control], **common).images[0]
        seconds = time.perf_counter() - started
        image.save(args.out / f"{photo.stem[:24]}_{args.mode}_pano.png")
        print(f"{photo.name[:40]}: {seconds:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
