import pytest

from viewfinder.world import fov
from viewfinder.world.camera import intrinsics_for
from viewfinder.world.pipeline import build_world

from world_fixtures import SceneEstimator, scene_jpeg


class Focal(SceneEstimator):
    """The fixture estimator, able to estimate a focal length."""

    def __init__(self, focal):
        super().__init__()
        self.focal, self.asked = focal, 0

    def focal_35mm(self, rgb):
        self.asked += 1
        return self.focal


def test_focal_conversion_follows_the_engines_convention():
    # A focal length equal to the image width spans 2*atan(0.5) = 53 degrees across a
    # landscape photo; in the engine's convention that is 36 mm * width / long side.
    assert fov.focal_35mm_from(1.0, 1600, 1200) == pytest.approx(36.0)
    assert fov.focal_35mm_from(1.0, 1200, 1600) == pytest.approx(36.0 * 1200 / 1600)


def test_an_estimated_focal_is_named_as_such():
    estimated = intrinsics_for(1600, 1200, 50.0, "estimated")
    assert estimated.focal_source == "estimated" and estimated.fx == pytest.approx(1600 * 50 / 36)
    assert intrinsics_for(1600, 1200, 50.0).focal_source == "exif"
    assert intrinsics_for(1600, 1200).focal_source == "default"


def test_a_photo_without_exif_gets_the_estimated_field_of_view():
    estimator = Focal(52.0)
    world = build_world(scene_jpeg(), profile="mobile", estimator=estimator)
    camera = world.manifest["camera"]
    assert estimator.asked == 1
    assert camera["focal_source"] == "estimated"
    width = world.manifest["source"]["working"][0]
    height = world.manifest["source"]["working"][1]
    assert camera["fx"] == pytest.approx(max(width, height) * 52.0 / 36.0, rel=1e-3)


def test_no_estimate_keeps_the_default_lens():
    world = build_world(scene_jpeg(), profile="mobile", estimator=Focal(None))
    assert world.manifest["camera"]["focal_source"] == "default"


def test_without_moge_the_estimator_is_unchanged(monkeypatch):
    monkeypatch.setattr(fov, "model_cached", lambda: False)
    estimator = SceneEstimator()
    assert fov.with_field_of_view(estimator) is estimator
