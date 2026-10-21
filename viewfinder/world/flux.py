"""The FLUX.2-klein panorama helper (flux_worker.py), from the engine's side.

The helper paints the whole 360-degree panorama in one pass with
FLUX.2-klein-base-4B and a 360 outpaint LoRA (Apache-2.0): one coherent
world, true to the photo's kind of place, instead of eleven SDXL views that
each follow the prompt's idea of the place. It needs newer libraries than
the engine can take (diffusers 0.41 and transformers 5; GeoCLIP 1.2.0
breaks under transformers 5), so it runs as its own process: the engine's
Python and PyTorch, with a small folder of those libraries in front
(``requirements-flux.txt``, installed by ``view-finder world setup --flux``
into ``local-data/flux-libs``). One process per panorama; it exits and its
GPU memory is returned. The engine lets SDXL go meanwhile.

The panorama for outdoor photos wherever it is installed (rooms keep the
SDXL views, surround.py). ``VIEWFINDER_PANORAMA=sdxl`` turns it off;
``=flux`` insists, and warns when it is missing. Any failure falls back to
the SDXL views.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("flux_worker.py")
LIBS_ENV = "VIEWFINDER_FLUX_LIBS"
PANORAMA_ENV = "VIEWFINDER_PANORAMA"
DEFAULT_LIBS = REPO / "local-data" / "flux-libs"
REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements-flux.txt"
BASE = "black-forest-labs/FLUX.2-klein-base-4B"
LORA = "nomadoor/flux-2-klein-4B-360-erp-outpaint-lora"
LORA_FILE = "flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors"
SIZE = (2048, 1024)
GREEN = (0, 255, 0)
TIMEOUT_S = 40 * 60  # a panorama takes ~5 min; loading the first time much longer


class FluxUnavailable(RuntimeError):
    """The helper is not installed, or it failed."""


def libs_dir() -> Path:
    return Path(os.environ.get(LIBS_ENV) or DEFAULT_LIBS)


def installed(libs: Path | None = None) -> bool:
    libs = libs or libs_dir()
    return any(libs.glob("diffusers-0.4*.dist-info")) and any(libs.glob("transformers-5*.dist-info"))


def weights_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover
        return False
    return all(isinstance(try_to_load_from_cache(repo, name), str) for repo, name in (
        (BASE, "transformer/config.json"), (BASE, "text_encoder/config.json"), (BASE, "vae/config.json"),
        (LORA, LORA_FILE),
    ))


def choice() -> str:
    """"flux" (insisted on), "sdxl" (turned off) or "" (when installed)."""
    value = os.environ.get(PANORAMA_ENV, "").strip().lower()
    return value if value in ("flux", "sdxl") else ""


def prompt_for(scene) -> str:
    """What follows the LoRA's trigger words. Outdoors the photo itself says
    what the place is; CLIP's name for it ("a narrow slot canyon") pressed a
    cliché against the camera, so only the region and the kind of country
    GeoCLIP is sure of, and the light. Rooms keep their name and style, and
    are empty."""
    parts = []
    if scene.enclosed:
        parts.append(f"{scene.subject}, an empty room")
    elif scene.region:
        parts.append(f"{scene.terrain}, in {scene.region}" if scene.terrain else f"in {scene.region}")
    parts.append(f"{scene.conditions}, no people".strip(", "))
    return ". ".join(p for p in parts if p) + "."


def follow_panorama(scene):
    """The scene the walking spots' SDXL views are prompted with inside a
    FLUX world. Out in nature CLIP's name for the place stays out of them as
    it stays out of the panorama: given "a narrow slot canyon", the views
    3 m into an open Zion valley painted slot walls round the camera again.
    GeoCLIP's country and region and the light stay. Built places keep
    their name (and their style)."""
    from dataclasses import replace

    return replace(scene, place="a natural landscape") if scene.setting == "nature" else scene


class FluxPanorama:
    """Runs one panorama per helper process."""

    name = "flux2-klein-base-4b+360-erp-lora+pinned+harmonised"

    def __init__(self, python: str = sys.executable, libs: Path | None = None, timeout: float = TIMEOUT_S,
                 worker: Path = WORKER) -> None:
        self.python, self.libs, self.timeout, self.worker = python, libs or libs_dir(), timeout, worker
        self._lock = threading.Lock()

    def generate(self, control: np.ndarray, prompt: str, seed: int = 1000) -> np.ndarray:
        """``control``: the photo on a 2048x1024 equirectangular canvas, pure
        green where nothing is known. Returns the painted panorama, the
        photo's pixels kept."""
        import cv2

        if control.shape[:2] != (SIZE[1], SIZE[0]):
            raise ValueError(f"control must be {SIZE[0]}x{SIZE[1]}")
        with self._lock, tempfile.TemporaryDirectory(prefix="vf-flux-") as tmp:
            control_path, out_path, log_path = Path(tmp) / "control.png", Path(tmp) / "out.png", Path(tmp) / "log"
            cv2.imwrite(str(control_path), cv2.cvtColor(control, cv2.COLOR_RGB2BGR))
            request = {"op": "panorama", "control": str(control_path), "out": str(out_path), "prompt": prompt,
                       "seed": seed}
            # Offline: the weights are on disk (load() checks), and a build
            # should not ask the Hugging Face Hub about them every time.
            env = {**os.environ, "PYTHONPATH": str(self.libs), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                   "HF_HUB_OFFLINE": "1"}
            with open(log_path, "w", encoding="utf-8") as log:
                try:
                    done = subprocess.run(
                        [self.python, str(self.worker)], input=json.dumps(request) + "\n", stdout=subprocess.PIPE,
                        stderr=log, text=True, env=env, timeout=self.timeout, check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise FluxUnavailable(f"the FLUX panorama helper took over {self.timeout / 60:.0f} min") from exc
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:])
            reply = next((json.loads(line) for line in done.stdout.splitlines() if line.strip().startswith("{")), None)
            if not reply or not reply.get("ok"):
                error = reply.get("error") if reply else f"exited with {done.returncode}"
                raise FluxUnavailable(f"the FLUX panorama helper failed: {error}\n{tail}")
            logger.info("FLUX panorama in %.0f s, peak %.1f GB", reply["result"]["seconds"],
                        reply["result"]["peak_vram_gb"])
            image = cv2.imread(str(out_path))
        if image is None:
            raise FluxUnavailable("the FLUX panorama helper wrote no image")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load() -> FluxPanorama | None:
    """The helper when it is installed and not turned off, else None."""
    wanted = choice()
    if wanted == "sdxl":
        return None
    missing = None
    if not installed():
        missing = f"its libraries are not in {libs_dir()}"
    elif not weights_cached():
        missing = "FLUX.2-klein is not downloaded"
    if missing:
        (logger.warning if wanted == "flux" else logger.info)(
            "No FLUX panorama (%s): run `view-finder world setup --flux`; using SDXL views", missing)
        return None
    return FluxPanorama()


def install(log=print) -> Path:
    """The helper's libraries (pinned, without dependencies: PyTorch and the
    rest come from the engine's environment) and its weights."""
    libs = libs_dir()
    libs.mkdir(parents=True, exist_ok=True)
    log(f"Installing the FLUX helper's libraries into {libs}…")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--upgrade", "--target", str(libs),
                    "-r", str(REQUIREMENTS)], check=True)
    log(f"Downloading {BASE} (~16 GB) and the 360 LoRA into the Hugging Face cache…")
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download(BASE, allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*",
                                            "transformer/*", "vae/*"], max_workers=1)
    hf_hub_download(LORA, LORA_FILE)
    return libs
