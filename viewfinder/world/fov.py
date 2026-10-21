"""A photo's field of view when its EXIF has none: MoGe-2 (MIT).

Most photos reach the engine without a focal length (stripped by sites and
messengers: none of the 2,010 test photos in ``images/`` has one), and the
engine used to assume a 26 mm phone lens for all of them. A wrong field of
view stretches or squeezes the whole world and misplaces the photo in its
panorama. MoGe-2 ("Ruicheng/moge-2-vitl-normal", ViT-L, ~1.3 GB) estimates
it from the image: on 80 photos with known focal lengths
(local-data/landmarks) its median error was 18 % against 37 % for the
26 mm default, and it was closer on 89 % of them.

Optional: without the ``moge`` package or its cached weights the engine
keeps the default. Install with
``pip install --no-deps -r viewfinder/requirements-moge.txt`` (MoGe's own
dependency list pulls in Gradio and a CUDA extension that inference does not
need), then ``view-finder world setup``.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MOGE_MODEL = "Ruicheng/moge-2-vitl-normal"
MOGE_FILE = "model.pt"
# Inference on at most this long side: field of view needs the layout, not
# fine detail (0.3 s on an RTX 4060 Laptop).
MAX_SIDE = 1024
# Plausible 35 mm-equivalent focal lengths (as ingest accepts from EXIF).
FOCAL_RANGE = (8.0, 1200.0)


def installed() -> bool:
    try:
        import moge.model.v2  # noqa: F401
    except Exception:
        return False
    return True


def model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover
        return False
    return isinstance(try_to_load_from_cache(MOGE_MODEL, MOGE_FILE), str)


def download_model() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MOGE_MODEL, MOGE_FILE)


def focal_35mm_from(fx_normalized: float, width: int, height: int) -> float:
    """35 mm-equivalent focal length, in the engine's convention (the focal
    spans the long side of a 36 mm frame), from a focal length in units of
    the image width."""
    focal_px = fx_normalized * width
    return 36.0 * focal_px / max(width, height)


class MoGeFieldOfView:
    """MoGe-2, loaded from the local cache only. Kept on the CPU between
    photos and moved to the GPU for the one inference, so it never sits in
    GPU memory beside the generator."""

    name = "moge-2"

    def __init__(self, device: str = "auto") -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from moge.model.v2 import MoGeModel

        self._torch = torch
        self.device = "cuda" if device in ("auto", "", None) and torch.cuda.is_available() else (
            "cpu" if device in ("auto", "", None) else device
        )
        path = hf_hub_download(MOGE_MODEL, MOGE_FILE, local_files_only=True)
        model = MoGeModel.from_pretrained(path).eval()
        self._dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._model = model.to(self._dtype)
        self._lock = threading.Lock()

    def focal_35mm(self, rgb: np.ndarray) -> float | None:
        import cv2

        torch = self._torch
        height, width = rgb.shape[:2]
        scale = min(1.0, MAX_SIDE / max(height, width))
        small = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA) \
            if scale < 1.0 else rgb
        with self._lock, torch.no_grad():
            self._model.to(self.device)
            try:
                x = torch.tensor(small / 255.0, dtype=self._dtype, device=self.device).permute(2, 0, 1)
                fx = float(self._model.infer(x)["intrinsics"][0, 0].item())
            finally:
                self._model.to("cpu")
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()
        if not math.isfinite(fx) or fx <= 0:
            return None
        focal = focal_35mm_from(fx, width, height)
        return focal if FOCAL_RANGE[0] <= focal <= FOCAL_RANGE[1] else None


class WithFieldOfView:
    """A depth estimator that can also estimate the photo's focal length
    (``focal_35mm``), which build_world uses when EXIF has none."""

    def __init__(self, estimator: Any, fov: MoGeFieldOfView) -> None:
        self._estimator, self._fov = estimator, fov
        self.name = estimator.name

    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        return self._estimator.estimate(rgb)

    def focal_35mm(self, rgb: np.ndarray) -> float | None:
        return self._fov.focal_35mm(rgb)

    def describe(self) -> dict[str, str]:
        return {**self._estimator.describe(), "field_of_view": self._fov.name}


_cache: dict[str, MoGeFieldOfView] = {}
_cache_lock = threading.Lock()


def with_field_of_view(estimator: Any, device: str = "auto") -> Any:
    """``estimator`` with MoGe-2's focal length estimate when MoGe and its
    weights are installed; unchanged otherwise."""
    if not (installed() and model_cached()):
        return estimator
    try:
        with _cache_lock:
            if device not in _cache:
                _cache[device] = MoGeFieldOfView(device)
        return WithFieldOfView(estimator, _cache[device])
    except Exception as exc:  # a broken install falls back to the default lens
        logger.warning("Field of view estimation unavailable (%s); using the default lens", exc)
        return estimator
