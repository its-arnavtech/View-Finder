import json
import sys

import numpy as np
import pytest

from viewfinder.world import flux
from viewfinder.world.camera import intrinsics_for
from viewfinder.world.panorama import equirect_directions, photo_to_equirect, project_to_photo
from viewfinder.world.scene import Scene
from viewfinder.world.surround import PANORAMA_SIZE, flux_panorama, photo_interior

FAKE_WORKER = """
import json, sys
import cv2, numpy as np
request = json.loads(sys.stdin.readline())
if request.get("prompt") == "fail":
    print(json.dumps({"ok": False, "error": "RuntimeError: out of memory"}), flush=True)
    sys.exit(0)
image = cv2.imread(request["control"])
green = np.all(image == (0, 255, 0), axis=-1)
image[green] = (90, 120, 140)
cv2.imwrite(request["out"], image)
print("progress noise on stderr", file=sys.stderr)
print(json.dumps({"ok": True, "result": {"seconds": 1.0, "peak_vram_gb": 0.0}}), flush=True)
"""


@pytest.fixture
def worker(tmp_path):
    path = tmp_path / "fake_worker.py"
    path.write_text(FAKE_WORKER, encoding="utf-8")
    return flux.FluxPanorama(python=sys.executable, libs=tmp_path, worker=path)


def _control():
    control = np.zeros((flux.SIZE[1], flux.SIZE[0], 3), np.uint8)
    control[...] = flux.GREEN
    control[400:600, 900:1100] = (200, 50, 50)  # the photo
    return control


def test_the_helper_paints_the_green_and_keeps_the_photo(worker):
    out = worker.generate(_control(), "a prompt")
    assert out.shape == (flux.SIZE[1], flux.SIZE[0], 3)
    assert tuple(out[500, 1000]) == (200, 50, 50) and tuple(out[100, 100]) == (140, 120, 90)


def test_a_helper_failure_is_reported(worker):
    with pytest.raises(flux.FluxUnavailable, match="out of memory"):
        worker.generate(_control(), "fail")


def test_prompts_keep_cliches_away_from_the_camera():
    outdoors = Scene("a narrow slot canyon with a river", "nature", "on a sunny day", 0.9, "in summer",
                     terrain="arid red rock desert with canyons and mesas", region="Utah, United States")
    prompt = flux.prompt_for(outdoors)
    assert "slot canyon" not in prompt and "Utah" in prompt and "no people" in prompt
    unlocated = Scene("a narrow slot canyon with a river", "nature", "on a sunny day", 0.9)
    assert "canyon" not in flux.prompt_for(unlocated)
    room = Scene("a corridor", "indoor", "lit by indoor lights", 0.9, style="with gothic stone arches")
    assert "corridor with gothic stone arches, an empty room" in flux.prompt_for(room)


def test_the_panorama_keeps_the_photo_exact_and_fades_it_into_the_world():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    camera = intrinsics_for(640, 480, 26.0)
    photo, known = photo_to_equirect(rgb, camera, *PANORAMA_SIZE)
    u, v, inside = project_to_photo(camera, equirect_directions(*PANORAMA_SIZE))
    protected = photo_interior(camera, u, v, inside & known)

    class Painter:
        def generate(self, control, prompt, seed=1000):
            assert control.shape == (flux.SIZE[1], flux.SIZE[0], 3)
            assert (np.all(control == flux.GREEN, axis=-1)).mean() > 0.8
            out = control.copy()
            out[np.all(control == flux.GREEN, axis=-1)] = (10, 200, 10)
            return out

    class Backend:
        calls = []

        def offload(self):
            self.calls.append("offload")

        def restore(self):
            self.calls.append("restore")

    backend = Backend()
    scene = Scene("a lake", "nature", "on a sunny day", 0.9)
    completion = flux_panorama(rgb, camera, scene, backend, Painter(), photo, known, protected)
    assert backend.calls == ["offload", "restore"]  # SDXL out of GPU memory meanwhile
    assert np.array_equal(completion.panorama[protected], photo[protected])
    assert completion.generated[~known].all() and not completion.generated[protected].any()
    far = ~known
    assert np.abs(completion.panorama[far].astype(int) - (10, 200, 10)).mean() < 20


def test_off_unless_turned_on_and_installed(monkeypatch, tmp_path):
    monkeypatch.delenv(flux.PANORAMA_ENV, raising=False)
    assert flux.load() is None
    monkeypatch.setenv(flux.PANORAMA_ENV, "flux")
    monkeypatch.setenv(flux.LIBS_ENV, str(tmp_path))
    assert not flux.installed() and flux.load() is None  # falls back to the SDXL views
    (tmp_path / "diffusers-0.41.0.dist-info").mkdir()
    (tmp_path / "transformers-5.20.2.dist-info").mkdir()
    assert flux.installed()
