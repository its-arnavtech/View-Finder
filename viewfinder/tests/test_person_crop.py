"""Tests for subject detection and the scenery crop.

As with screen detection, the gates exist to make automatic cropping safe, so
the negative tests carry most of the weight: a centred subject, a subject that
fills the frame, and a bystander in the distance must all come back untouched.

The detector itself is stubbed. Downloading 74 MB of COCO weights to assert
that a person-shaped blob is a person would test torchvision, not this module;
what belongs here is the gate arithmetic and the choice of cut, which the stub
drives directly. ``_load_detector`` is what gets replaced rather than
``_detect_people``, so the real label and confidence filtering still runs.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from viewfinder import person_crop
from viewfinder.person_crop import PersonCropResult, detect_and_crop


def _photo(width: int = 1200, height: int = 900) -> Image.Image:
    """A textured stand-in for a real photograph."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:height, 0:width]
    base = (np.sin(xx / 40.0) * 40 + np.cos(yy / 30.0) * 40 + 128).astype(np.float64)
    noisy = np.clip(base[..., None] + rng.normal(0, 18, (height, width, 3)), 0, 255)
    return Image.fromarray(noisy.astype(np.uint8))


def _stub_detector(monkeypatch, boxes, scores=None, labels=None):
    """Make the detector return fixed boxes, in *working-image* coordinates."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = [0.99] * len(boxes) if scores is None else scores
    labels = [person_crop.COCO_PERSON_CLASS] * len(boxes) if labels is None else labels

    class _Model:
        def __call__(self, _images):
            return [
                {
                    "boxes": torch.tensor(boxes),
                    "labels": torch.tensor(labels, dtype=torch.int64),
                    "scores": torch.tensor(scores, dtype=torch.float32),
                }
            ]

    monkeypatch.setattr(
        person_crop, "_load_detector", lambda: (_Model(), torch.device("cpu"))
    )


def _scaled(image: Image.Image, box: tuple[float, float, float, float]):
    """Convert a source-coordinate box to the working image's coordinates."""
    scale = min(1.0, person_crop.WORKING_LONG_SIDE / float(max(image.size)))
    return tuple(value * scale for value in box)


# --- negative cases: must not crop ---------------------------------------


def test_disabled_returns_immediately():
    image = _photo()
    result = detect_and_crop(image, enabled=False)
    assert result.cropped is False
    assert result.reason == "disabled"
    assert result.image is image


def test_tiny_image_is_skipped():
    result = detect_and_crop(_photo(120, 90))
    assert result.cropped is False
    assert result.reason == "image_too_small"


def test_no_person_detected_leaves_the_photo_alone(monkeypatch):
    _stub_detector(monkeypatch, boxes=np.zeros((0, 4)))
    image = _photo()
    result = detect_and_crop(image)
    assert result.cropped is False
    assert result.reason == "no_person_detected"
    assert result.image is image


def test_a_low_confidence_detection_is_ignored(monkeypatch):
    image = _photo()
    box = _scaled(image, (80, 100, 400, 800))
    _stub_detector(monkeypatch, boxes=[box], scores=[person_crop.MIN_DETECTION_SCORE - 0.1])
    result = detect_and_crop(image)
    assert result.cropped is False
    assert result.reason == "no_person_detected"


def test_a_non_person_class_is_ignored(monkeypatch):
    image = _photo()
    box = _scaled(image, (80, 100, 400, 800))
    # COCO class 3 is "car". A parked car is scenery, not a subject to remove.
    _stub_detector(monkeypatch, boxes=[box], labels=[3])
    result = detect_and_crop(image)
    assert result.cropped is False
    assert result.reason == "no_person_detected"


def test_a_distant_bystander_is_not_worth_cropping_for(monkeypatch):
    image = _photo()
    box = _scaled(image, (20, 20, 70, 130))  # ~0.5% of the frame
    _stub_detector(monkeypatch, boxes=[box])
    result = detect_and_crop(image)
    assert result.cropped is False
    assert result.reason.startswith("subject_too_small")
    assert result.subject_fraction < person_crop.MIN_SUBJECT_FRACTION


def test_a_portrait_filling_the_frame_is_not_cropped(monkeypatch):
    image = _photo()
    box = _scaled(image, (60, 40, 1140, 860))
    _stub_detector(monkeypatch, boxes=[box])
    result = detect_and_crop(image)
    assert result.cropped is False
    assert result.reason.startswith("subject_dominates_frame")


def test_a_centred_subject_is_not_cropped(monkeypatch):
    """The gate that matters most: no cut around a centred subject is a scene."""
    image = _photo()
    box = _scaled(image, (430, 120, 780, 800))
    _stub_detector(monkeypatch, boxes=[box])
    result = detect_and_crop(image)
    assert result.cropped is False
    assert result.reason.startswith("retained_too_small")


# --- positive cases -------------------------------------------------------


def test_a_subject_at_the_edge_is_cropped_away(monkeypatch):
    image = _photo()
    box = _scaled(image, (40, 150, 330, 870))
    _stub_detector(monkeypatch, boxes=[box])
    result = detect_and_crop(image)
    assert result.cropped is True
    assert result.reason == "ok"
    assert result.person_count == 1
    # The kept region is to the right of the subject and excludes it entirely.
    left, top, right, bottom = result.box
    assert left >= 330
    assert (right, bottom) == image.size
    assert result.image.size == (right - left, bottom - top)


def test_several_people_are_excluded_as_one_region(monkeypatch):
    """Cutting around one of several subjects would leave the rest in frame."""
    image = _photo()
    boxes = [_scaled(image, (40, 150, 200, 870)), _scaled(image, (260, 200, 400, 860))]
    _stub_detector(monkeypatch, boxes=boxes)
    result = detect_and_crop(image)
    assert result.cropped is True
    assert result.person_count == 2
    assert result.box[0] >= 400


def test_the_kept_region_is_the_largest_available_cut(monkeypatch):
    image = _photo(1200, 900)
    # A subject low in the frame: cutting above them keeps far more than
    # cutting to either side.
    box = _scaled(image, (300, 640, 900, 890))
    _stub_detector(monkeypatch, boxes=[box])
    result = detect_and_crop(image)
    assert result.cropped is True
    assert result.box[1] == 0
    assert result.box[3] <= 640
    assert result.box[0] == 0 and result.box[2] == 1200


def test_the_subject_box_is_dilated_before_cutting(monkeypatch):
    """A shoulder or its shadow must not survive at the seam."""
    image = _photo()
    _stub_detector(monkeypatch, boxes=[_scaled(image, (40, 150, 330, 870))])
    result = detect_and_crop(image)
    pad = person_crop.BOX_DILATION_RATIO * max(image.size)
    assert result.box[0] >= 330 + pad - 1


# --- plumbing -------------------------------------------------------------


def test_result_serializes_for_the_json_output():
    payload = PersonCropResult(image=_photo(), reason="no_person_detected").as_dict()
    assert set(payload) == {
        "cropped",
        "reason",
        "subject_fraction",
        "retained_fraction",
        "retained_aspect",
        "detection_score",
        "person_count",
        "box",
    }
    assert payload["cropped"] is False


def test_candidate_regions_are_ordered_largest_first():
    regions = person_crop._candidate_regions((100, 700, 400, 900), 1200, 900)
    areas = [area for area, _ in regions]
    assert areas == sorted(areas, reverse=True)


def test_a_detection_failure_is_reported_not_raised(monkeypatch):
    def _boom():
        raise RuntimeError("no weights")

    monkeypatch.setattr(person_crop, "_load_detector", _boom)
    image = _photo()
    result = detect_and_crop(image)
    assert result.cropped is False
    assert result.reason.startswith("detection_error")
    assert result.image is image


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gates_hold_across_textures(monkeypatch, seed):
    """Whatever the pixels, a centred subject never yields a crop."""
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, (900, 1200, 3), dtype=np.uint8))
    _stub_detector(monkeypatch, boxes=[_scaled(image, (430, 120, 780, 800))])
    assert detect_and_crop(image).cropped is False
