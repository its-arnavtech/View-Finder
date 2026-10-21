"""Measure the World Engine on a fixed set of photos (DESKTOP-PLAN.md, D1).

``view-finder world eval`` builds every photo of an evaluation set through
the same engine as the desktop app (the same model loading, the same
panorama cache) and records, for each:

* time per stage, and the GPU memory it peaked at;
* what the engine made of the photo: the scene, and where GeoCLIP put it
  and how sure it was;
* holes: the share of each walkthrough view where nothing was built;
* sharpness of the start panorama by elevation (Laplacian variance):
  overhead is where generation used to go soft;
* the walkthrough sheet: the start point and the walking spots, looking
  ahead, left and back (walkthrough.py), which is how a world is judged.

Under ``--out``, one directory per photo (``world.glb``, ``manifest.json``,
``walk.png``, ``result.json``) and ``report.html``, one page to look
through. A run resumes where it stopped: photos with a ``result.json`` are
kept unless ``--force``. Photos stay on this computer.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
import logging
import subprocess
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SET = REPO / "benchmark-harness" / "world_eval_set.json"
TIERS = ("core", "full")
# Elevation bands (degrees) of the start panorama, for sharpness.
BANDS = (("overhead", 45.0, 90.0), ("above horizon", 10.0, 45.0), ("horizon", -10.0, 10.0), ("ground", -90.0, -10.0))


@dataclass(frozen=True)
class EvalPhoto:
    id: str
    photo: Path
    kind: str
    tier: str = "full"
    watch: str = ""


def load_set(path: Path = DEFAULT_SET) -> list[EvalPhoto]:
    """An evaluation set: JSON ``{"photos": [{id, photo, kind, tier, watch}]}``.
    Photo paths are relative to the repository (the set file's parent's
    parent) unless absolute."""
    path = Path(path)
    root = path.resolve().parent.parent
    data = json.loads(path.read_text(encoding="utf-8"))
    photos, seen = [], set()
    for entry in data["photos"]:
        if entry["id"] in seen:
            raise ValueError(f"duplicate id in the evaluation set: {entry['id']}")
        seen.add(entry["id"])
        photo = Path(entry["photo"])
        photos.append(EvalPhoto(
            entry["id"], photo if photo.is_absolute() else root / photo, entry.get("kind", ""),
            entry.get("tier", "full"), entry.get("watch", ""),
        ))
    return photos


def select(photos: list[EvalPhoto], tier: str = "core", only: tuple[str, ...] = ()) -> list[EvalPhoto]:
    """``tier`` core: the quick set; full: every photo. ``only`` keeps the
    photos whose id, or kind or kind prefix ("nature", "built/road"), is
    named."""
    chosen = [p for p in photos if tier == "full" or p.tier == "core"]
    if only:
        chosen = [p for p in photos if any(p.id == o or p.kind == o or p.kind.startswith(o.rstrip("/") + "/") for o in only)]
    return chosen


# -- measurements ---------------------------------------------------------------

def gpu_memory_used_mib() -> int | None:
    """Memory in use on the NVIDIA GPU, all processes (nvidia-smi), or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


class GpuMemorySampler:
    """Peak GPU memory (nvidia-smi, every process) while a world builds:
    the number that decides whether the 8 GB card spills."""

    def __init__(self, interval: float = 1.0, read: Callable[[], int | None] = gpu_memory_used_mib) -> None:
        self.interval, self.read = interval, read
        self.peak: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            value = self.read()
            if value is not None:
                self.peak = value if self.peak is None else max(self.peak, value)
            self._stop.wait(self.interval)

    def __enter__(self) -> "GpuMemorySampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


def panorama_sharpness(panorama: np.ndarray) -> dict[str, float]:
    """Laplacian variance of an equirectangular panorama per elevation band:
    a soft band (blurred branches overhead, smeared ground) scores low."""
    import cv2

    grey = cv2.cvtColor(np.ascontiguousarray(panorama), cv2.COLOR_RGB2GRAY).astype(np.float32)
    height = grey.shape[0]
    elevation = 90.0 - (np.arange(height) + 0.5) / height * 180.0
    laplacian = cv2.Laplacian(grey, cv2.CV_32F)
    scores = {}
    for name, low, high in BANDS:
        rows = (elevation >= low) & (elevation < high)
        scores[name] = round(float(laplacian[rows].var()), 1) if rows.any() else 0.0
    return scores


def summarize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """What the engine made of the photo, and how long each stage took."""
    surround = manifest.get("surround", {})
    scene = surround.get("scene") or {}
    location = scene.get("location") or {}
    explore = manifest.get("explore") or {}
    stations = explore.get("stations") or []
    timings = manifest.get("timings_ms") or {}
    return {
        "scene": {
            "place": scene.get("place", ""),
            "setting": scene.get("setting", ""),
            "terrain": scene.get("terrain", ""),
            "region": scene.get("region", ""),
            "lighting": scene.get("lighting", ""),
            "elevated": scene.get("elevated", False),
            "prompt": scene.get("prompt", ""),
        },
        "location": {
            "confidence": location.get("confidence"),
            "trusted": location.get("trusted", False),
            "guess": location.get("region", ""),
        },
        "generator": surround.get("generator", "none"),
        "walking_spots": sum(1 for s in stations if s.get("built")),
        "walking_views": explore.get("views", 0),
        "depth_guided": explore.get("depth_guided", False),
        "stage_seconds": {k: round(v / 1000.0, 1) for k, v in timings.items()},
        "glb_mb": round(manifest.get("glb_bytes", 0) / 1e6, 1),
        "warnings": manifest.get("warnings", []),
    }


def measure_world(world_dir: Path, render: bool = True) -> dict[str, Any]:
    """Sharpness of the start panorama, and holes along the walk (with its
    sheet saved as ``walk.png``) when OpenGL is available."""
    from . import walkthrough

    glb, manifest, images = walkthrough.load(world_dir)
    metrics: dict[str, Any] = {}
    panorama = walkthrough.texture_of(glb, images, "surround")
    if panorama is not None:
        metrics["sharpness"] = panorama_sharpness(panorama)
    if render:
        from .render import RendererUnavailable

        try:
            walked = walkthrough.walk(world_dir)
        except RendererUnavailable as exc:
            metrics["walk"] = f"not rendered: {exc}"
        else:
            walkthrough.sheet(walked).save(world_dir / "walk.png")
            if walked.holes is not None:
                metrics["holes"] = {
                    "mean": round(float(np.mean(walked.holes)), 4),
                    "max": round(float(np.max(walked.holes)), 4),
                    "worst_view": walked.tiles[int(np.argmax(walked.holes))][0],
                }
    return metrics


# -- running --------------------------------------------------------------------

@dataclass
class EngineParts:
    estimator: Any
    inpainter: Any = None
    generator: Any = None
    classify: Any = None


def _thumbnail(photo: Path, target: Path, side: int = 360) -> None:
    from PIL import Image, ImageOps

    with Image.open(photo) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((side, side))
        image.save(target, quality=85)


def evaluate_photo(
    photo: EvalPhoto, out: Path, quality: str, engine: EngineParts, surround_cache: Path | None,
    build: Callable[..., Any] | None = None, render: bool = True,
) -> dict[str, Any]:
    """Build one photo, measure it, and write ``<out>/<id>/result.json``."""
    from .validate import validate_world

    if build is None:
        from .pipeline import build_world as build
    target = out / photo.id
    target.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "id": photo.id, "kind": photo.kind, "tier": photo.tier, "watch": photo.watch,
        "photo": str(photo.photo), "quality": quality,
    }
    if not photo.photo.is_file():
        result["skipped"] = "photo not found"
        (target / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        return result
    try:
        _thumbnail(photo.photo, target / "photo.jpg")
    except Exception:  # the build reports an unreadable photo better
        pass
    torch = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        else:
            torch = None
    except ImportError:
        pass
    started = time.perf_counter()
    try:
        with GpuMemorySampler() as sampler:
            world = build(
                photo.photo, profile=quality, estimator=engine.estimator, inpainter=engine.inpainter,
                generator=engine.generator, classify=engine.classify, surround_cache=surround_cache,
            )
    except Exception as exc:
        result["error"] = f"{exc.__class__.__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=8)
        result["seconds"] = round(time.perf_counter() - started, 1)
        (target / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        return result
    finally:
        if engine.generator is not None and hasattr(engine.generator, "release_memory"):
            engine.generator.release_memory()
    result["seconds"] = round(time.perf_counter() - started, 1)
    result["gpu_peak_mib"] = sampler.peak
    if torch is not None:
        result["torch_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (target / "world.glb").write_bytes(world.glb)
    (target / "manifest.json").write_text(json.dumps(world.manifest), encoding="utf-8")
    result["issues"] = validate_world(world)
    result.update(summarize_manifest(world.manifest))
    try:
        result.update(measure_world(target, render=render))
    except Exception as exc:  # a measurement failing must not lose the build
        result["measure_error"] = f"{exc.__class__.__name__}: {exc}"
    (target / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def run(
    photos: list[EvalPhoto], out: Path, quality: str, engine: EngineParts, surround_cache: Path | None,
    force: bool = False, build: Callable[..., Any] | None = None, render: bool = True,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Evaluate ``photos`` in order, keeping finished ones unless ``force``."""
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for number, photo in enumerate(photos, 1):
        done = out / photo.id / "result.json"
        if done.is_file() and not force:
            results.append(json.loads(done.read_text(encoding="utf-8")))
            log(f"[{number}/{len(photos)}] {photo.id}: kept from an earlier run")
            continue
        log(f"[{number}/{len(photos)}] {photo.id} ({photo.kind})…")
        result = evaluate_photo(photo, out, quality, engine, surround_cache, build=build, render=render)
        results.append(result)
        outcome = result.get("error") or result.get("skipped") or f"{result['seconds'] / 60:.1f} min"
        log(f"[{number}/{len(photos)}] {photo.id}: {outcome}")
        write_report(results, out, {"quality": quality})
    return results


def collect(out: Path) -> list[dict[str, Any]]:
    """Every result under ``out`` (for ``--report-only``)."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*/result.json"))]


# -- report ---------------------------------------------------------------------

def _engine_version() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception:
        return ""


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and medians per group of kinds (nature, built, indoor...)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(result.get("kind", "").split("/")[0] or "other", []).append(result)
    table = {}
    for group, members in sorted(groups.items()):
        built = [r for r in members if "seconds" in r and "error" not in r]
        minutes = [r["seconds"] / 60 for r in built]
        holes = [r["holes"]["mean"] for r in built if isinstance(r.get("holes"), dict)]
        overhead = [r["sharpness"]["overhead"] for r in built if isinstance(r.get("sharpness"), dict)]
        table[group] = {
            "photos": len(members),
            "built": len(built),
            "failed": sum(1 for r in members if "error" in r),
            "median_minutes": round(float(np.median(minutes)), 1) if minutes else None,
            "mean_holes": round(float(np.mean(holes)), 4) if holes else None,
            "median_overhead_sharpness": round(float(np.median(overhead)), 1) if overhead else None,
        }
    return table


def write_report(results: list[dict[str, Any]], out: Path, meta: dict[str, Any]) -> Path:
    """``report.json`` and ``report.html`` (self-contained, local links)."""
    meta = {
        **meta,
        "written": _dt.datetime.now().isoformat(timespec="seconds"),
        "engine": _engine_version(),
        "photos": len(results),
    }
    groups = summary(results)
    (out / "report.json").write_text(json.dumps({"meta": meta, "summary": groups, "results": results}, indent=1),
                                     encoding="utf-8")
    path = out / "report.html"
    path.write_text(_html(results, meta, groups), encoding="utf-8")
    return path


def _fmt(value: Any, suffix: str = "", digits: int = 1) -> str:
    if value is None or value == "":
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _row(result: dict[str, Any]) -> str:
    e = html.escape
    rid = e(result["id"])
    status = "error" if "error" in result else "skipped" if "skipped" in result else "ok"
    location = result.get("location") or {}
    where = location.get("guess") or ""
    trust = location.get("confidence")
    where_text = (f"{e(where)} ({trust:.0%})" if where else f"unsure ({trust:.0%})") if trust is not None else "–"
    scene = result.get("scene") or {}
    holes = result.get("holes") if isinstance(result.get("holes"), dict) else {}
    sharp = result.get("sharpness") if isinstance(result.get("sharpness"), dict) else {}
    stages = result.get("stage_seconds") or {}
    gpu = result.get("gpu_peak_mib")
    problem = result.get("error") or result.get("skipped") or "; ".join(result.get("issues") or []) or ""
    return (
        f'<tr class="{status}"><td><a href="#{rid}"><img src="{rid}/photo.jpg" alt="" loading="lazy"></a></td>'
        f'<td><a href="#{rid}"><b>{rid}</b></a><br><span class="muted">{e(result.get("kind", ""))}</span></td>'
        f'<td>{_fmt(result.get("seconds", 0) / 60 if "seconds" in result else None, " min")}'
        f'<br><span class="muted">pano {_fmt(stages.get("generate"), " s", 0)} · walk {_fmt(stages.get("explore"), " s", 0)}</span></td>'
        f'<td>{_fmt(gpu / 1024 if gpu else None, " GB")}</td>'
        f'<td>{e(scene.get("place", ""))}<br><span class="muted">{e(scene.get("terrain", ""))}</span></td>'
        f'<td>{where_text}</td>'
        f'<td>{_fmt(holes.get("mean", None) * 100 if holes else None, " %")} / {_fmt(holes.get("max", None) * 100 if holes else None, " %")}</td>'
        f'<td>{_fmt(sharp.get("overhead"), "", 0)} · {_fmt(sharp.get("horizon"), "", 0)}</td>'
        f'<td class="problem">{e(problem)}</td></tr>'
    )


def _section(result: dict[str, Any]) -> str:
    e = html.escape
    rid = e(result["id"])
    scene = result.get("scene") or {}
    body = (
        f'<p class="muted">{e(result.get("kind", ""))} · watch: {e(result.get("watch", ""))}</p>'
        f'<p><b>Prompt:</b> {e(scene.get("prompt") or "none (no generated surround)")}</p>'
    )
    if "error" in result:
        body += f'<pre>{e(result.get("traceback", result["error"]))}</pre>'
    elif "skipped" in result:
        body += f'<p>Skipped: {e(result["skipped"])}</p>'
    else:
        body += f'<a href="{rid}/walk.png"><img class="walk" src="{rid}/walk.png" alt="walkthrough of {rid}" loading="lazy"></a>'
    return f'<section id="{rid}"><h2>{rid}</h2>{body}<p><a href="#top">Back to the table</a></p></section>'


def _html(results: list[dict[str, Any]], meta: dict[str, Any], groups: dict[str, Any]) -> str:
    e = html.escape
    group_rows = "".join(
        f"<tr><td>{e(name)}</td><td>{g['built']} of {g['photos']}</td><td>{g['failed']}</td>"
        f"<td>{_fmt(g['median_minutes'], ' min')}</td><td>{_fmt(g['mean_holes'] * 100 if g['mean_holes'] is not None else None, ' %', 2)}</td>"
        f"<td>{_fmt(g['median_overhead_sharpness'], '', 0)}</td></tr>"
        for name, g in groups.items()
    )
    rows = "".join(_row(r) for r in results)
    sections = "".join(_section(r) for r in results)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>World Engine evaluation</title>
<style>
:root {{ --bg:#ffffff; --fg:#1b1f24; --muted:#5f6b7a; --line:#d8dee6; --bad:#b42318; --head:#f3f5f8; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111418; --fg:#e7ebf0; --muted:#98a3b3; --line:#2a313a; --bad:#ff8a7a; --head:#181d23; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; margin:0 auto; padding:16px; max-width:1500px; }}
h1 {{ font-size:22px; margin:4px 0 2px; }} h2 {{ font-size:18px; margin:28px 0 4px; }}
.muted {{ color:var(--muted); font-size:12px; }}
table {{ border-collapse:collapse; width:100%; margin:12px 0 20px; }}
th, td {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top; }}
th {{ background:var(--head); position:sticky; top:0; font-weight:600; }}
td img {{ width:110px; height:74px; object-fit:cover; border-radius:4px; }}
tr.error td, .problem {{ color:var(--bad); }}
img.walk {{ width:100%; height:auto; border-radius:6px; }}
pre {{ white-space:pre-wrap; font-size:12px; }}
a {{ color:inherit; }}
.scroll {{ overflow-x:auto; }}
</style></head><body id="top">
<h1>World Engine evaluation</h1>
<p class="muted">Quality {e(str(meta.get('quality', '')))} · engine {e(str(meta.get('engine', '')))} · {meta.get('photos', 0)} photos · written {e(str(meta.get('written', '')))}</p>
<p class="muted">Holes: share of each walkthrough view showing nothing built (mean / worst view). Sharpness: Laplacian variance of the start panorama, overhead · horizon (higher is sharper). GPU: peak memory in use on the card, every process.</p>
<div class="scroll"><table><thead><tr><th>Group</th><th>Built</th><th>Failed</th><th>Median time</th><th>Mean holes</th><th>Overhead sharpness</th></tr></thead><tbody>{group_rows}</tbody></table></div>
<div class="scroll"><table><thead><tr><th>Photo</th><th>Id</th><th>Time</th><th>GPU</th><th>Scene</th><th>Location</th><th>Holes</th><th>Sharpness</th><th>Problems</th></tr></thead>
<tbody>{rows}</tbody></table></div>
{sections}
</body></html>
"""
