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


def test_on_wherever_installed_unless_turned_off(monkeypatch, tmp_path):
    monkeypatch.setenv(flux.LIBS_ENV, str(tmp_path))
    monkeypatch.delenv(flux.PANORAMA_ENV, raising=False)
    assert not flux.installed() and flux.load() is None  # falls back to the SDXL views
    (tmp_path / "diffusers-0.41.0.dist-info").mkdir()
    (tmp_path / "transformers-5.20.2.dist-info").mkdir()
    monkeypatch.setattr(flux, "weights_cached", lambda: True)
    assert flux.installed() and isinstance(flux.load(), flux.FluxPanorama)
    monkeypatch.setenv(flux.PANORAMA_ENV, "sdxl")
    assert flux.load() is None
    monkeypatch.setenv(flux.PANORAMA_ENV, "flux")
    monkeypatch.setattr(flux, "weights_cached", lambda: False)
    assert flux.load() is None


def test_walking_spots_in_nature_follow_the_panorama_not_clips_name():
    canyon = Scene("a narrow slot canyon with a river", "nature", "on a sunny day", 0.9,
                   terrain="arid red rock desert with canyons and mesas", region="Utah, United States")
    followed = flux.follow_panorama(canyon)
    assert "slot canyon" not in followed.prompt() and "Utah" in followed.prompt()
    street = Scene("a narrow old town street", "urban", "on a sunny day", 0.9, style="with old stone buildings")
    assert flux.follow_panorama(street) == street


def test_only_tokens_well_inside_the_photo_are_pinned():
    from viewfinder.world.flux_worker import pinned_tokens

    known = np.zeros((flux.SIZE[1], flux.SIZE[0]), bool)
    known[400:600, 904:1100] = True  # whole tokens inside: rows 25..36, cols 57..67 (904 is mid-token)
    tokens = pinned_tokens(known)
    assert tokens.shape == (flux.SIZE[1] // 16, flux.SIZE[0] // 16)
    rows, cols = np.nonzero(tokens)
    # one ring of whole tokens left to the model all round
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (26, 35, 58, 66)
    assert not pinned_tokens(np.zeros_like(known)).any()


def test_the_painted_world_takes_the_photos_colours_and_the_photo_fades_in():
    from viewfinder.world.flux_worker import join, match_colours

    rng = np.random.default_rng(1)
    photo = rng.integers(40, 200, (64, 96, 3)).astype(np.uint8)
    tinted = (photo.astype(int) + (0, 5, 30)).astype(np.uint8)  # what the decoder made of it
    region = np.zeros((64, 96), bool)
    region[16:48, 24:72] = True
    matched = match_colours(tinted, photo, region)
    assert np.abs(matched.astype(int) - photo).max() <= 1
    known = np.zeros((64, 96), bool)
    known[8:56, 16:80] = True
    flat = np.full_like(photo, 200)
    joined = join(np.zeros_like(photo), flat, known, feather=4)
    assert (joined[20:44, 28:68] == 200).all()  # the photo's interior exact
    assert not joined[~known].any()  # nothing of it outside
    edge = joined[30, 16:22, 0].astype(int)
    assert (np.diff(edge) >= 0).all() and edge[0] < edge[-1] == 200  # fading in from its edge


def test_the_world_meets_the_photos_colour_at_its_edge_and_the_two_ends_meet():
    from viewfinder.world.flux_worker import close_wrap, harmonise

    height, width = 256, 512
    known = np.zeros((height, width), bool)
    known[96:160, 224:288] = True
    photo = np.full((height, width, 3), 150, np.uint8)
    painted = np.full((height, width, 3), 110, np.uint8)  # a deeper sky all round
    out = harmonise(painted, photo, known, ring=6, reach=40).astype(int)
    assert abs(out[128, 296, 0] - 150) < abs(out[128, 400, 0] - 150)  # near the photo: its colour
    assert abs(out[20, 20, 0] - 110) <= 2  # far away: the world's own
    tree = painted.copy()
    tree[known] = (20, 90, 20)  # a different thing, not a cast: leaves the world alone
    assert np.abs(harmonise(painted, tree, known, ring=6, reach=40).astype(int) - 110).max() <= 2
    stepped = np.full((height, width, 3), 100, np.uint8)
    stepped[:, width // 2:] = 140
    closed = close_wrap(stepped, reach=64).astype(int)
    assert abs(closed[:, 0] - closed[:, -1]).max() <= 2  # the ends meet behind the viewer
    assert (closed[:, width // 4] == 100).all() and (closed[:, 3 * width // 4] == 140).all()
