from dataclasses import replace

import numpy as np
import pytest
from test_grasping_clouds import box_cloud, cylinder_cloud

from robust_manipulation.config import GraspConfig
from robust_manipulation.grasping.pca_grasps import (
    generate_candidates,
    principal_frame,
    spends_width_margin,
)

CONFIG = GraspConfig()


def _is_top_down(candidate):
    return candidate.approach[2] < -0.9


def _is_side(candidate):
    return abs(candidate.approach[2]) < 0.3


def test_principal_frame_finds_the_long_axis():
    frame = principal_frame(box_cloud((0.5, 0.0), (0.04, 0.20, 0.04), camera=None), 0.005)

    assert abs(frame.axes[1, 0]) > 0.99
    assert frame.extents[0] == pytest.approx(0.20, abs=0.01)
    assert np.linalg.det(frame.axes) == pytest.approx(1.0)


def test_downsampling_ignores_a_doubled_density_patch():
    cloud = box_cloud((0.5, 0.0), (0.05, 0.15, 0.04))
    patch = cloud[cloud[:, 1] > 0.04]
    doubled = np.vstack([cloud, patch, patch + 1e-5])

    plain = principal_frame(cloud, 0.005)
    skewed = principal_frame(doubled, 0.005)

    np.testing.assert_allclose(skewed.centroid, plain.centroid, atol=0.001)
    np.testing.assert_allclose(np.abs(skewed.axes.T @ plain.axes), np.eye(3), atol=0.02)


def test_box_is_grasped_across_its_narrow_side():
    candidates = generate_candidates(box_cloud((0.5, 0.0), (0.12, 0.06, 0.08)), CONFIG)

    assert any(map(_is_top_down, candidates)) and any(map(_is_side, candidates))
    for candidate in candidates:
        assert abs(candidate.rotation[1, 1]) > 0.95  # closes across y, the 6 cm side
        assert candidate.width < CONFIG.max_opening
        np.testing.assert_allclose(candidate.rotation.T @ candidate.rotation, np.eye(3), atol=1e-9)
        assert np.linalg.det(candidate.rotation) == pytest.approx(1.0)
        assert candidate.position[2] > 0.0


def test_soup_can_gets_top_down_grasps_of_its_diameter():
    candidates = generate_candidates(cylinder_cloud((0.5, 0.1), 0.033, 0.10), CONFIG)

    widths = [c.width for c in candidates if _is_top_down(c)]
    assert widths
    assert min(widths) == pytest.approx(0.066, abs=0.004)


def test_flat_object_gets_only_grasps_from_above():
    candidates = generate_candidates(box_cloud((0.5, 0.0), (0.10, 0.05, 0.02)), CONFIG)

    assert any(map(_is_top_down, candidates))
    assert not any(map(_is_side, candidates))


@pytest.mark.parametrize("height", [0.02, 0.12])
def test_object_wider_than_the_hand_has_no_candidates(height):
    assert generate_candidates(box_cloud((0.5, 0.0), (0.11, 0.11, height)), CONFIG) == []


def test_top_grasps_of_a_tall_object_reach_as_deep_as_the_palm_allows():
    height = 0.12
    candidates = generate_candidates(box_cloud((0.5, 0.0), (0.05, 0.05, height)), CONFIG)

    lowest = min(c.position[2] for c in candidates if c.approach[2] < -0.999)

    assert lowest == pytest.approx(height - CONFIG.finger_depth, abs=0.002)


def test_side_grasps_stop_at_the_middle_of_a_thin_object():
    center_x = 0.5
    candidates = generate_candidates(box_cloud((center_x, 0.0), (0.02, 0.06, 0.12), camera=None), CONFIG)

    along_x = [c for c in candidates if abs(c.approach[0]) > 0.99]

    assert along_x
    for candidate in along_x:
        passed_middle = (candidate.position[0] - center_x) * np.sign(candidate.approach[0])
        assert passed_middle < 0.006  # the hidden-side thickening shifts the middle by 5 mm


def test_tall_objects_get_side_grasps_at_two_heights():
    candidates = generate_candidates(box_cloud((0.5, 0.0), (0.05, 0.05, 0.20)), CONFIG)

    heights = {
        round(float(c.position[2]), 2)
        for c in candidates
        # Level hand only: a rolled closing axis shifts the height while centering.
        if abs(c.approach[2]) < 1e-6 and abs(c.rotation[2, 1]) < 1e-6
    }

    assert heights == {0.10, 0.13}


# Seen from a camera on the -x side, so the padding lands on the x extent.
CAMERA_ALONG_X = np.array([-1.0, 0.0, 0.8])
MARGIN_SPENDING = replace(CONFIG, padding_may_use_margin=True)


def _closing_along_x(seen_width, config):
    cloud = box_cloud((0.5, 0.0), (seen_width, 0.11, 0.05), camera=None)
    candidates = generate_candidates(cloud, config, CAMERA_ALONG_X)
    return [c for c in candidates if abs(c.rotation[0, 1]) > 0.99]


def test_padding_can_push_a_seen_width_that_fits_past_the_limit():
    assert not _closing_along_x(0.070, CONFIG)


def test_the_padding_may_use_the_fingers_spare_room():
    candidates = _closing_along_x(0.070, MARGIN_SPENDING)

    assert candidates
    for candidate in candidates:
        assert 0.075 < candidate.width <= CONFIG.max_opening
        assert spends_width_margin(candidate, CONFIG)


@pytest.mark.parametrize(
    "seen_width",
    [
        0.073,  # padded it is wider than the open fingers
        0.078,  # what was seen leaves less than the spare room
    ],
)
def test_the_spare_room_does_not_stretch_the_stroke(seen_width):
    assert not _closing_along_x(seen_width, MARGIN_SPENDING)
