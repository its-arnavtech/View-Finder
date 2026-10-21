import json

import numpy as np
import pytest

from viewfinder.world import evaluate
from viewfinder.world.pipeline import build_world

from world_fixtures import SceneEstimator, scene_jpeg


def _set(tmp_path, photos):
    harness = tmp_path / "repo" / "harness"
    harness.mkdir(parents=True)
    path = harness / "set.json"
    path.write_text(json.dumps({"photos": photos}), encoding="utf-8")
    return path


def test_the_set_resolves_photos_from_the_repository_and_selects_by_tier_and_kind(tmp_path):
    path = _set(tmp_path, [
        {"id": "lake", "photo": "images/lake.jpg", "kind": "nature/lake", "tier": "core"},
        {"id": "road", "photo": "local/road.jpg", "kind": "built/road"},
        {"id": "room", "photo": str(tmp_path / "room.jpg"), "kind": "indoor/room", "tier": "core"},
    ])
    photos = evaluate.load_set(path)
    assert photos[0].photo == tmp_path / "repo" / "images" / "lake.jpg"  # relative to the repository
    assert photos[2].photo == tmp_path / "room.jpg"  # absolute stays
    assert [p.id for p in evaluate.select(photos, "core")] == ["lake", "room"]
    assert [p.id for p in evaluate.select(photos, "full")] == ["lake", "road", "room"]
    assert [p.id for p in evaluate.select(photos, "core", ("built",))] == ["road"]  # kind prefix, any tier
    assert [p.id for p in evaluate.select(photos, "core", ("nature/lake", "room"))] == ["lake", "room"]


def test_duplicate_ids_are_refused(tmp_path):
    path = _set(tmp_path, [{"id": "a", "photo": "a.jpg"}, {"id": "a", "photo": "b.jpg"}])
    with pytest.raises(ValueError):
        evaluate.load_set(path)


def test_the_shipped_set_covers_every_kind_of_scene():
    photos = evaluate.load_set()
    groups = {p.kind.split("/")[0] for p in photos}
    assert {"nature", "built", "indoor", "vehicle", "hard"} <= groups
    assert 8 <= sum(p.tier == "core" for p in photos) <= 12
    assert len({p.id for p in photos}) == len(photos)


def test_sharpness_is_measured_per_elevation_band():
    rng = np.random.default_rng(0)
    panorama = np.full((180, 360, 3), 120, np.uint8)
    panorama[:40] = rng.integers(0, 255, (40, 360, 3))  # sharp detail overhead only
    scores = evaluate.panorama_sharpness(panorama)
    assert scores["overhead"] > 100 * max(scores["ground"], 1.0)
    assert set(scores) == {name for name, _, _ in evaluate.BANDS}


def test_peak_gpu_memory_is_sampled():
    readings = iter([1000, 3000, 2000] + [None] * 100)
    sampler = evaluate.GpuMemorySampler(interval=0.001, read=lambda: next(readings))
    with sampler:
        import time

        time.sleep(0.05)
    assert sampler.peak == 3000


def test_a_run_builds_measures_resumes_and_reports(tmp_path):
    photo = tmp_path / "scene.jpg"
    photo.write_bytes(scene_jpeg())
    photos = [
        evaluate.EvalPhoto("scene", photo, "nature/test", "core", "watch this"),
        evaluate.EvalPhoto("missing", tmp_path / "nope.jpg", "built/test", "core"),
    ]
    out = tmp_path / "run"
    engine = evaluate.EngineParts(SceneEstimator())
    lines = []
    results = evaluate.run(photos, out, "mobile", engine, None, build=build_world, log=lines.append)
    scene = results[0]
    assert "error" not in scene and scene["seconds"] > 0
    assert (out / "scene" / "world.glb").is_file() and (out / "scene" / "photo.jpg").is_file()
    assert scene["issues"] == [] and scene["glb_mb"] > 0
    # The walk is rendered (OpenGL) or says why not. Without a generated
    # panorama there is no land mask, so holes are not claimed.
    if "walk" in scene:
        assert scene["walk"].startswith("not rendered")
    else:
        assert (out / "scene" / "walk.png").is_file() and "holes" not in scene
    assert "explore" in scene["stage_seconds"] or "total" in scene["stage_seconds"]
    assert results[1]["skipped"] == "photo not found"
    report = (out / "report.html").read_text(encoding="utf-8")
    assert "scene" in report and "missing" in report and "watch this" in report
    summary = json.loads((out / "report.json").read_text(encoding="utf-8"))["summary"]
    assert summary["nature"]["built"] == 1 and summary["built"]["built"] == 0
    # A second run keeps what is done.
    again = evaluate.run(photos, out, "mobile", engine, None, build=build_world, log=lines.append)
    assert again[0]["seconds"] == scene["seconds"] and any("kept" in line for line in lines)
    assert len(evaluate.collect(out)) == 2


def test_a_failed_build_is_recorded_not_raised(tmp_path):
    photo = tmp_path / "scene.jpg"
    photo.write_bytes(scene_jpeg())

    def broken(*args, **kwargs):
        raise RuntimeError("out of GPU memory")

    result = evaluate.evaluate_photo(evaluate.EvalPhoto("x", photo, "hard/x"), tmp_path / "run", "mobile",
                                     evaluate.EngineParts(None), None, build=broken)
    assert "out of GPU memory" in result["error"] and "Traceback" in result["traceback"]
    assert evaluate.summary([result])["hard"]["failed"] == 1
