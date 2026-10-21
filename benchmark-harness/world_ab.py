"""A/B a walking spot's repaint views in seconds instead of a 25-minute rebuild.

Renders a built world's walking spot from the bubble it was made from (as
exploration does), records what ``explore.heal_canvas`` hands the generator
for every view under each variant, then runs SDXL on the chosen views only
and lays the results side by side. This is how the ripple rings (PDD-REVIEW
W33) and the warped walls (issue #3) were found.

    python benchmark-harness/world_ab.py <world dir> --spot 1 --views 1,2,4 --out ab.png \\
        engine unguided "guided:wipe=3,wiped=0.97"

Spots are numbered as the manifest lists them (``explore.stations``; 0 is the
first, 3 m in). Views are the station view plan's indices (0–5 the horizon
ring, 6–9 tilted up, 10 straight down).

Variants: ``engine`` (what the engine itself decides), ``guided``,
``unguided``, each optionally with ``:key=value,...`` from
``snap`` (explore.GROUND_SNAP), ``wipe`` (GUIDED_WIPE_SCALE), ``wiped``
(WIPED_STRENGTH), ``end`` (generate.CONTROL_END), ``scale``
(generate.CONTROL_SCALE).

``--dry-run`` skips SDXL: the sheet shows each view's start image and depth
guidance only (no GPU memory for the generator).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from viewfinder.world import explore as ex  # noqa: E402
from viewfinder.world import generate as gen  # noqa: E402
from viewfinder.world.scene import Scene  # noqa: E402
from viewfinder.world.surround import PANORAMA_SIZE  # noqa: E402
from viewfinder.world.walkthrough import build_renderer, load  # noqa: E402

SETTINGS = {
    "snap": (ex, "GROUND_SNAP"),
    "wipe": (ex, "GUIDED_WIPE_SCALE"),
    "wiped": (ex, "WIPED_STRENGTH"),
    "end": (gen, "CONTROL_END"),
    "scale": (gen, "CONTROL_SCALE"),
}
ENGINE_DEPTH_GUIDED = ex.depth_guided
DEFAULTS = {key: getattr(module, name) for key, (module, name) in SETTINGS.items()}


def spot_of(manifest: dict, index: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(eye, source eye, seed number, hops) of walking spot ``index``, as
    explore() built it: built spots come first and in order, a spot's
    ``source`` is -1 (the start point) or an earlier spot."""
    stations = manifest["explore"]["stations"]
    station = stations[index]
    if not station.get("built"):
        raise SystemExit(f"walking spot {index} was not built")

    def hops_of_bubble(k: int) -> int:
        source = stations[k]["source"]
        return 1 + (0 if source < 0 else hops_of_bubble(source))

    source = station["source"]
    source_eye = np.zeros(3) if source < 0 else np.array(stations[source]["position"], float)
    hops = 0 if source < 0 else hops_of_bubble(source)
    return np.array(station["position"], float), source_eye, index, hops


def scene_of(manifest: dict) -> Scene:
    info = manifest["surround"]["scene"]
    return Scene(
        info["place"], info["setting"], info["lighting"], info["confidence"], info.get("season", ""),
        info.get("style", ""), info.get("elevated", False), terrain=info.get("terrain", ""),
        region=info.get("region", ""),
    )


def parse(variant: str) -> tuple[str, dict]:
    name, _, rest = variant.partition(":")
    if name not in ("engine", "guided", "unguided"):
        raise SystemExit(f"unknown variant {variant!r}: engine, guided or unguided[:key=value,...]")
    settings = dict(DEFAULTS)
    for item in filter(None, rest.split(",")):
        key, value = item.split("=")
        if key not in SETTINGS:
            raise SystemExit(f"unknown setting {key!r}: {', '.join(SETTINGS)}")
        settings[key] = float(value)
    return name, settings


def apply(name: str, settings: dict) -> None:
    for key, (module, attribute) in SETTINGS.items():
        setattr(module, attribute, settings[key])
    if name == "engine":
        ex.depth_guided = ENGINE_DEPTH_GUIDED
    else:
        ex.depth_guided = lambda backend, scene, guided=(name == "guided"): guided


class Recorder:
    """Stands in for the generator: keeps what each view would be given."""

    depth_control = True

    def __init__(self, seed: int) -> None:
        self.seed, self.calls = seed, {}

    def inpaint(self, image, mask, prompt, negative, seed, strength=0.99, strength_map=None, control_depth=None):
        self.calls[seed - self.seed] = dict(
            image=image.copy(), mask=mask.copy(), prompt=prompt, negative=negative, seed=seed,
            strength=strength, strength_map=None if strength_map is None else strength_map.copy(),
            control_depth=control_depth,
        )
        return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", type=Path, help="a world directory or .glb")
    parser.add_argument("--spot", type=int, required=True, help="walking spot index in the manifest")
    parser.add_argument("--views", default="0,1,2,3,4,5", help="view plan indices (default: the horizon ring)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="record only; no SDXL")
    parser.add_argument("variants", nargs="*", default=["engine", "unguided"])
    args = parser.parse_args(argv)

    glb, manifest, images = load(args.world)
    eye, source, number, hops = spot_of(manifest, args.spot)
    scene = scene_of(manifest)
    renderer = build_renderer(glb, images, holes=False)
    try:
        start = ex.render_canvas(renderer, eye, PANORAMA_SIZE, [source], face=min(ex.FACE_SIZE, PANORAMA_SIZE[0] // 4))
    finally:
        renderer.release()
    seed = 1000 + 100 * number
    view_size = PANORAMA_SIZE[0] // 4
    wanted = [int(v) for v in args.views.split(",")]
    print(f"spot {args.spot}: eye {eye.round(1)}, from {source.round(1)}, {hops} repaint(s) behind; {scene.prompt()}")

    recorded = {}
    for variant in args.variants:
        name, settings = parse(variant)
        apply(name, settings)
        canvas = ex.Canvas(start.rgb.copy(), start.distance, start.coverage, start.density)
        recorder = Recorder(seed)
        ex.heal_canvas(canvas, scene, recorder, view_size, seed, None, hops=hops)
        recorded[variant] = recorder.calls
    backend = None if args.dry_run else gen.load_backend()

    tile, rows = 384, []
    for index in wanted:
        first = recorded[args.variants[0]].get(index)
        if first is None:
            print(f"view {index}: nothing to repaint")
            continue
        row = [("start image", first["image"])]
        for variant in args.variants:
            name, settings = parse(variant)
            apply(name, settings)
            call = dict(recorded[variant][index])
            if backend is not None:
                image, mask = call.pop("image"), call.pop("mask")
                result = backend.inpaint(image, mask, call.pop("prompt"), call.pop("negative"), call.pop("seed"), **call)
                row.append((variant, result))
            if recorded[variant][index]["control_depth"] is not None:
                row.append((f"{variant}: depth guidance", recorded[variant][index]["control_depth"]))
            print(f"view {index}: {variant}", flush=True)
        rows.append((index, first["prompt"], row))
    apply("engine", DEFAULTS)
    if not rows:
        raise SystemExit("no chosen view had anything to repaint")

    columns = max(len(r[2]) for r in rows)
    sheet = Image.new("RGB", (columns * tile, len(rows) * (tile + 34)), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for r, (index, prompt, row) in enumerate(rows):
        y = r * (tile + 34)
        draw.text((4, y + 2), f"view {index}: {prompt[:160]}", fill=(220, 220, 220))
        for c, (label, image) in enumerate(row):
            sheet.paste(Image.fromarray(image).resize((tile, tile)), (c * tile, y + 32))
            draw.text((c * tile + 4, y + 18), label, fill=(255, 220, 120))
    sheet.save(args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
