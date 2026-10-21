"""Walk through a built world: eye-height views along the world's own path.

A single view from the start point cannot show whether a world holds up
when you walk into it, which is how a world is judged. This renders a
world's GLB on the GPU (render.py, milliseconds per frame) from the start
point and from its walking spots, looking ahead, left and back, the way a
visitor would, and measures what it can: how much of each view shows
nothing built (holes).

Used by ``view-finder world eval`` (evaluate.py) and
``benchmark-harness/world_walk.py``.
"""

from __future__ import annotations

import gzip
import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .gltf import read_glb
from .render import BACKDROP, DOME, HOLE, SURFACE, Camera, WorldRenderer

# Without walking spots (a world seen from one point): a fixed path.
PATH = (
    ("start: ahead", (0.0, 0.0, 0.0), 0.0),
    ("start: left", (0.0, 0.0, 0.0), -90.0),
    ("start: behind", (0.0, 0.0, 0.0), 180.0),
    ("3 m in: ahead", (0.0, 0.0, -3.0), 0.0),
    ("3 m in: left", (0.0, 0.0, -3.0), -90.0),
    ("3 m in: right", (0.0, 0.0, -3.0), 90.0),
    ("3 m in: back to start", (0.0, 0.0, -3.0), 180.0),
    ("6.5 m in: ahead", (0.0, 0.0, -6.5), 0.0),
    ("6.5 m in: back", (0.0, 0.0, -6.5), 180.0),
    ("2 m right: ahead", (2.0, 0.0, 0.0), 0.0),
    ("2 m left: ahead", (-2.0, 0.0, 0.0), 0.0),
    ("3 m behind: ahead", (0.0, 0.0, 3.0), 0.0),
)


@dataclass
class Walk:
    title: str
    tiles: list[tuple[str, np.ndarray]]  # (label, RGB)
    holes: list[float] | None  # per tile: share of pixels where nothing is built (None: no land mask to tell)


def path_for(manifest: dict) -> tuple:
    """The world's own walk: the start, then each standing point it was
    explored from (where the viewer lets a visitor go), looking ahead and
    back. A fixed path walks into the walls of a narrow canyon or a room."""
    stations = manifest.get("navigation", {}).get("stations") or [
        [s["position"][0], s["position"][2]] if isinstance(s, dict) else [s[0], s[2]]
        for s in manifest.get("explore", {}).get("stations", [])
    ]
    if not stations:
        return PATH
    path = [("start: ahead", (0.0, 0.0, 0.0), 0.0), ("start: left", (0.0, 0.0, 0.0), -90.0),
            ("start: behind", (0.0, 0.0, 0.0), 180.0)]
    others = [s for s in stations if abs(s[0]) + abs(s[1]) > 1e-6]
    others.sort(key=lambda s: math.hypot(s[0], s[1]))
    picked = others[:2] + others[-1:] if len(others) > 3 else others
    for x, z in picked:
        heading = math.degrees(math.atan2(x, -z))
        where = f"({x:+.1f}, {z:+.1f}) m"
        path.append((f"{where}: walking on", (x, 0.0, z), heading))
        path.append((f"{where}: left", (x, 0.0, z), heading - 90.0))
        path.append((f"{where}: back toward start", (x, 0.0, z), heading + 180.0))
    return tuple(path[:12])


def load(world: Path) -> tuple:
    """(glb, manifest, decoded images) of a world directory or ``.glb``."""
    path = world / "world.glb" if world.is_dir() else world
    data = path.read_bytes() if path.exists() else gzip.decompress(Path(str(path) + ".gz").read_bytes())
    glb = read_glb(data)
    manifest = glb.extras["viewfinder_world"]
    images = [
        np.asarray(Image.open(io.BytesIO(glb.image_bytes(i))).convert("RGB"))
        for i in range(len(glb.document.get("images", [])))
    ]
    return glb, manifest, images


def texture_of(glb, images: list, mesh_name: str) -> np.ndarray | None:
    """A mesh's base colour texture (e.g. the start panorama, ``surround``)."""
    mesh = glb.mesh(mesh_name)
    if mesh is None:
        return None
    material = glb.document["materials"][mesh["primitives"][0]["material"]]
    texture = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if texture is None:
        return None
    return images[glb.document["textures"][texture["index"]]["source"]]


def build_renderer(glb, images, holes: bool) -> WorldRenderer:
    """The world's meshes on the GPU, as the viewer draws them. ``holes``:
    the dome counts as a hole wherever the panorama says land."""
    renderer = WorldRenderer()
    overlays = glb.extras["viewfinder_world"].get("overlays", {})
    renderer.holes_measured = False
    land = None
    for mesh in glb.document["meshes"]:
        if mesh["name"] == "surround":
            material = glb.document["materials"][mesh["primitives"][0]["material"]]
            ref = material.get("extras", {}).get("viewfinder_mask")
            if ref is not None:
                land = images[glb.document["textures"][ref]["source"]][..., 0]
    for mesh in glb.document["meshes"]:
        primitive = mesh["primitives"][0]
        attributes = primitive["attributes"]
        if "TEXCOORD_0" not in attributes:
            continue
        material = glb.document["materials"][primitive["material"]]
        texture = images[glb.document["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
        ref = material.get("extras", {}).get("viewfinder_mask")
        mask = images[glb.document["textures"][ref]["source"]][..., 0] if ref is not None else None
        kind = SURFACE
        if mesh["name"] == "sky" or mesh["name"].endswith("_dome"):
            kind = BACKDROP
        elif mesh["name"] == "dome":
            kind = DOME if holes and land is not None else BACKDROP
            renderer.holes_measured = kind == DOME
        renderer.add(
            glb.accessor(attributes["POSITION"]), glb.accessor(attributes["TEXCOORD_0"]),
            glb.accessor(primitive["indices"]), texture, mask, kind, land=land if kind == DOME else None,
            # Every mesh but the sky belongs to a station: its bubble's (and
            # dome's), or the start point's.
            station=None if mesh["name"] == "sky" else overlays.get(mesh["name"], {}).get("station", [0.0, 0.0, 0.0]),
        )
    return renderer


def walk(world: Path, width: int = 640, height: int = 400, fov: float = 75.0, mark_holes: bool = False) -> Walk:
    """Render the world's walk. Holes are measured where the world has a
    land mask (a generated panorama); ``mark_holes`` also paints them
    magenta in the tiles."""
    glb, manifest, images = load(world)
    renderer = build_renderer(glb, images, holes=True)
    try:
        tiles, holes = [], []
        for label, eye, yaw in path_for(manifest):
            frame = renderer.render(Camera.looking(np.array(eye), yaw, -5.0, fov, width, height))
            hole = frame.coverage == HOLE
            holes.append(float(hole.mean()))
            rgb = frame.rgb.copy()
            if mark_holes:
                rgb[hole] = (255, 0, 255)
            tiles.append((label, rgb))
    finally:
        renderer.release()
    explore = manifest.get("explore", {})
    title = (
        f"{world.name[:24]}  {manifest['profile']}  views generated: surround "
        f"{manifest.get('surround', {}).get('views', 0)} + walking {explore.get('views', 0)}"
        f"  ({manifest.get('glb_bytes', 0) / 1e6:.1f} MB)"
    )
    return Walk(title, tiles, holes if getattr(renderer, "holes_measured", False) else None)


def sheet(walked: Walk, columns: int = 3) -> Image.Image:
    """The walk as one contact sheet."""
    height, width = walked.tiles[0][1].shape[:2]
    rows = (len(walked.tiles) + columns - 1) // columns
    out = Image.new("RGB", (columns * width, rows * (height + 18) + 20), (20, 20, 24))
    draw = ImageDraw.Draw(out)
    draw.text((6, 4), walked.title, fill=(230, 230, 230))
    for index, (label, rgb) in enumerate(walked.tiles):
        x, y = (index % columns) * width, 20 + (index // columns) * (height + 18)
        out.paste(Image.fromarray(rgb), (x, y + 16))
        draw.text((x + 6, y + 2), label, fill=(210, 210, 210))
    return out


def walk_sheet(world: Path, holes: bool = False, width: int = 640, height: int = 400, fov: float = 75.0) -> Image.Image:
    return sheet(walk(world, width, height, fov, mark_holes=holes))
