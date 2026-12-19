"""Detect a photographed person and crop to the scenery around them.

Motivation
----------
A travel photo of someone standing in front of a place is two subjects, and
CLIP embeds both. The person contributes clothing, pose and portrait semantics
that carry no geographic signal at all, and they dilute the scenery cues the
location encoder actually needs.

Measured 2026-09-01 on a photo of Castle Hill Light, Newport RI (ground truth
41.46205, -71.36283 from ``local-data/geonames``):

=======================================================  ================  ==========
crop                                                     ``geoclip`` says  error
=======================================================  ================  ==========
full frame, subject centre-left                          Onset, MA         65.9 km
subject + lighthouse, *lighthouse at identical scale*     Carver, MA        70.2 km
lighthouse + bay only, subject cropped away               **Newport, RI**   **4.8 km**
subject + tree + snow, lighthouse excluded                Stonington, ME    359.7 km
=======================================================  ================  ==========

Rows 2 and 3 are the controlled pair: the lighthouse occupies the same pixels
at the same scale in both, so the 65 km swing is the subject's presence and not
framing or zoom. Row 4 confirms the other half of that frame carries no usable
signal on its own.

Why this is opt-out rather than always-on
-----------------------------------------
Same contract as :mod:`viewfinder.screen_crop`: this throws away part of a real
photograph, so every gate below must pass, and when any of them fails the
original image is returned untouched with a ``reason`` recorded. A no-op is
always explainable rather than silent.

The gates
---------
``score``
    A detection must clear ``MIN_DETECTION_SCORE``. This is deliberately far
    above the usual 0.5 inference threshold -- a false person costs a real
    photograph most of its frame, while a missed one only leaves us where we
    already were.
``subject area``
    The union of accepted boxes must cover between ``MIN_SUBJECT_FRACTION`` and
    ``MAX_SUBJECT_FRACTION`` of the frame. Below the floor the person is a
    bystander a hundred pixels tall, contributing nothing worth removing and
    not worth losing scenery over. Above the ceiling the photograph *is* the
    portrait, there is no scene to recover, and cropping would answer a
    question nobody asked.
``retained area``
    Whatever is kept must still be ``MIN_RETAINED_FRACTION`` of the frame. This
    is the gate that does most of the work: it is what rejects a subject
    standing dead centre, where every possible cut leaves a sliver.
``retained aspect``
    The kept region must stay within ``MIN_RETAINED_ASPECT`` ..
    ``MAX_RETAINED_ASPECT``. A 200x1500 ribbon down one edge is not a scene,
    and CLIP's ``Resize(224) + CenterCrop(224)`` would discard most of it
    anyway.

Why an axis-aligned cut and not inpainting
------------------------------------------
Splicing the two sides of the frame together around the subject was measured
too, and it was *worse* than doing nothing: the composite scored Provincetown,
MA at 115.8 km against the full frame's 65.9 km. The seam is a hard vertical
discontinuity that CLIP reads as image content. Inpainting a
person-sized region has the same problem in softer form, and
:mod:`viewfinder.text_removal` already documents how badly a synthesis artifact
can mislead this pipeline. A plain rectangular cut leaves every retained pixel
exactly as the camera recorded it.

What this does *not* fix
------------------------
It fixes the input, not the model. The scene left behind still has to be
something GeoCLIP or the gallery knows: on the Castle Hill photograph the crop
takes the answer from 65.9 km to 4.8 km, but on the same repository's Penang
lock-screen case no preprocessing helps, because the gallery holds nothing
within 972 km of Penang.

It also only helps when the scenery and the subject are *separable* along an
axis. A subject centred against the landmark they are standing in front of
fails the retained-area gate, and correctly so.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# --- Gates ---------------------------------------------------------------
# Detection confidence. COCO detectors are normally read at 0.5; this sits far
# above it because the two error directions are not symmetric. A false positive
# discards most of a real photograph. A false negative merely leaves the
# pipeline exactly where it stood before this module existed.
MIN_DETECTION_SCORE = 0.85
# Below this the subject is a bystander, not the reason the shutter fired.
# Removing them cannot recover much signal, and the scenery given up to do it
# costs more than they do. The Castle Hill subject covers 0.11 of the frame.
MIN_SUBJECT_FRACTION = 0.04
# Above this the photograph is a portrait. There is no scene behind the subject
# left to crop to, and the honest answer is that the image is not locatable
# from scenery.
MAX_SUBJECT_FRACTION = 0.55
# The kept region must still be a substantial part of the photograph. This is
# what rejects a centred subject: with someone in the middle of the frame every
# candidate cut falls under this and the image is returned untouched.
MIN_RETAINED_FRACTION = 0.35
# A retained sliver is not a scene. Bounds are generous because a legitimate
# side-crop of a 4:3 frame lands near 0.6 and of a 16:9 frame near 2.4.
MIN_RETAINED_ASPECT = 0.45
MAX_RETAINED_ASPECT = 3.20
# Grow each box slightly before cutting, so a shoulder or a shadow edge does
# not survive at the seam. Fraction of the frame's long side.
BOX_DILATION_RATIO = 0.015

# Detection runs on a downscaled copy; the crop is taken from full-resolution
# source pixels.
WORKING_LONG_SIDE = 800
# torchvision's COCO class index for "person".
COCO_PERSON_CLASS = 1

_detector: Any = None
_detector_device: Any = None


@dataclass
class PersonCropResult:
    """Outcome of one subject-detection pass."""

    image: Image.Image = field(repr=False)
    """The cropped image, or the original object when nothing was cropped."""

    cropped: bool = False
    reason: str = "not_attempted"
    """Why the decision went the way it did. Always set, including on success."""

    subject_fraction: float = 0.0
    retained_fraction: float = 0.0
    retained_aspect: float = 0.0
    detection_score: float = 0.0
    person_count: int = 0
    box: list[int] | None = None
    """The retained region in source coordinates as ``[left, top, right, bottom]``."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "cropped": self.cropped,
            "reason": self.reason,
            "subject_fraction": round(self.subject_fraction, 4),
            "retained_fraction": round(self.retained_fraction, 4),
            "retained_aspect": round(self.retained_aspect, 3),
            "detection_score": round(self.detection_score, 4),
            "person_count": self.person_count,
            "box": self.box,
        }


def _load_detector() -> tuple[Any, Any]:
    """Load and cache the COCO detector.

    Weights download once through torchvision's hub cache and the module runs
    offline afterwards, matching how ``text_removal`` handles EAST and how
    ``geolocator`` handles CLIP.

    A detection model is the right tool rather than OpenCV's HOG pedestrian
    detector: HOG wants an unoccluded upright full-body figure at a predictable
    scale, and it misses a seated, partly-occluded or close-cropped subject --
    exactly the framings a posed travel photo produces.
    """
    global _detector, _detector_device
    if _detector is not None:
        return _detector, _detector_device

    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The mobilenet backbone is the deliberate choice over the ResNet-50 one:
    # this stage runs before every prediction, and a person occupying a tenth
    # of the frame is not a hard detection. ~74 MB against ~160 MB.
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, box_score_thresh=0.5)
    model.eval().to(device)
    logger.info("Loading person detector (Faster R-CNN MobileNetV3) on %s", device.type)
    _detector, _detector_device = model, device
    return model, device


def _detect_people(working: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Return ``(box, score)`` for every person above the confidence gate."""
    import torch

    model, device = _load_detector()
    tensor = torch.from_numpy(working).permute(2, 0, 1).float().div_(255.0).to(device)
    with torch.inference_mode():
        output = model([tensor])[0]

    boxes = output["boxes"].detach().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy()
    keep = (labels == COCO_PERSON_CLASS) & (scores >= MIN_DETECTION_SCORE)
    return [(boxes[i], float(scores[i])) for i in np.nonzero(keep)[0]]


def _candidate_regions(
    subject: tuple[float, float, float, float],
    width: int,
    height: int,
) -> list[tuple[float, tuple[int, int, int, int]]]:
    """The four axis-aligned cuts that exclude the subject, largest first.

    Each is a full-width or full-height band, so the kept region is always a
    contiguous piece of the original frame rather than a composite.
    """
    left, top, right, bottom = subject
    regions = {
        "right_of_subject": (int(right), 0, width, height),
        "left_of_subject": (0, 0, int(left), height),
        "below_subject": (0, int(bottom), width, height),
        "above_subject": (0, 0, width, int(top)),
    }
    scored = []
    for box in regions.values():
        box_width, box_height = box[2] - box[0], box[3] - box[1]
        if box_width <= 0 or box_height <= 0:
            continue
        scored.append((float(box_width * box_height), box))
    return sorted(scored, key=lambda item: item[0], reverse=True)


def detect_and_crop(image: Image.Image, enabled: bool = True) -> PersonCropResult:
    """Crop away a detected person, or return the image unchanged.

    Args:
        image: RGB PIL image.
        enabled: When False, returns immediately (keeps callers branch-free).

    Returns:
        A :class:`PersonCropResult`. ``cropped`` is False whenever any gate
        failed, and ``reason`` says which one.
    """
    if not enabled:
        return PersonCropResult(image=image, reason="disabled")

    rgb = np.array(image.convert("RGB"))
    height, width = rgb.shape[:2]
    if min(height, width) < 200:
        return PersonCropResult(image=image, reason="image_too_small")

    scale = min(1.0, WORKING_LONG_SIDE / float(max(height, width)))
    if scale < 1.0:
        import cv2

        working = cv2.resize(
            rgb, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )
    else:
        working = rgb

    try:
        detections = _detect_people(working)
    except Exception as exc:  # pragma: no cover - depends on weights/device
        logger.debug("person detection failed: %s", exc)
        return PersonCropResult(image=image, reason=f"detection_error:{exc}")

    if not detections:
        return PersonCropResult(image=image, reason="no_person_detected")

    # Map back to source coordinates and dilate, then take the union. The union
    # is what must be excluded: cutting around one of several people would
    # leave the others in frame and gain nothing.
    pad = BOX_DILATION_RATIO * max(height, width)
    corners = np.array([box for box, _ in detections], dtype=np.float64) / scale
    subject = (
        max(0.0, float(corners[:, 0].min()) - pad),
        max(0.0, float(corners[:, 1].min()) - pad),
        min(float(width), float(corners[:, 2].max()) + pad),
        min(float(height), float(corners[:, 3].max()) + pad),
    )
    best_score = max(score for _, score in detections)

    frame_area = float(width * height)
    subject_fraction = (
        (subject[2] - subject[0]) * (subject[3] - subject[1]) / frame_area
    )
    partial = PersonCropResult(
        image=image,
        subject_fraction=subject_fraction,
        detection_score=best_score,
        person_count=len(detections),
    )
    if subject_fraction < MIN_SUBJECT_FRACTION:
        partial.reason = f"subject_too_small({subject_fraction:.3f})"
        return partial
    if subject_fraction > MAX_SUBJECT_FRACTION:
        partial.reason = f"subject_dominates_frame({subject_fraction:.3f})"
        return partial

    for area, box in _candidate_regions(subject, width, height):
        retained_fraction = area / frame_area
        if retained_fraction < MIN_RETAINED_FRACTION:
            # Candidates are sorted largest-first, so the largest failing here
            # means none of the others can pass either.
            partial.reason = f"retained_too_small({retained_fraction:.3f})"
            partial.retained_fraction = retained_fraction
            return partial
        aspect = (box[2] - box[0]) / float(box[3] - box[1])
        if not MIN_RETAINED_ASPECT <= aspect <= MAX_RETAINED_ASPECT:
            continue
        cropped = image.crop(box)
        logger.info(
            "person crop: removed %d subject(s) covering %.0f%% of the frame; "
            "kept a %dx%d region (%.0f%% of the photo, aspect %.2f, score %.2f)",
            len(detections), subject_fraction * 100,
            box[2] - box[0], box[3] - box[1],
            retained_fraction * 100, aspect, best_score,
        )
        return PersonCropResult(
            image=cropped,
            cropped=True,
            reason="ok",
            subject_fraction=subject_fraction,
            retained_fraction=retained_fraction,
            retained_aspect=aspect,
            detection_score=best_score,
            person_count=len(detections),
            box=[int(v) for v in box],
        )

    partial.reason = "retained_aspect_extreme"
    return partial
