import numpy as np
import pytest
from test_grasping_clouds import box_cloud

from robust_manipulation.config import GraspConfig
from robust_manipulation.data import GraspCandidate
from robust_manipulation.grasping.pca_grasps import generate_candidates
from robust_manipulation.grasping.scoring import (
    antipodal_score,
    depth_below_top,
    estimate_normals,
    footprint_fill,
    off_center_distance,
    rank_candidates,
    robust_score,
)

# Top-down, closing along world y.
TOP_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])


def _grasp(z=0.04):
    return GraspCandidate(position=np.array([0.5, 0.0, z]), rotation=TOP_DOWN, width=0.06)


def _full_box():
    cloud = box_cloud((0.5, 0.0), (0.06, 0.06, 0.06), camera=None)
    return cloud, estimate_normals(cloud)


def _wedge():
    """One face upright at y = -0.02, the other leaning 45 degrees."""
    xx, zz = np.meshgrid(np.arange(0.47, 0.53, 0.0025), np.arange(0.0, 0.06, 0.0025))
    upright = np.column_stack([xx.ravel(), np.full(xx.size, -0.02), zz.ravel()])
    leaning = np.column_stack([xx.ravel(), 0.04 - zz.ravel(), zz.ravel()])
    cloud = np.vstack([upright, leaning])
    return cloud, estimate_normals(cloud)


def test_parallel_faces_pass_and_a_wedge_fails():
    assert antipodal_score(_grasp(), *_full_box()) == 1.0
    assert antipodal_score(_grasp(), *_wedge(), friction=0.3) == 0.0


def test_an_unseen_side_is_not_a_pass():
    cloud = box_cloud((0.5, 0.0), (0.06, 0.06, 0.06))  # the camera sees top and front only
    assert antipodal_score(_grasp(), cloud, estimate_normals(cloud)) == 0.0


def test_robust_score_drops_as_noise_grows():
    cloud, normals = _full_box()

    def score(position_sigma, rotation_sigma_degrees):
        return robust_score(
            _grasp(), cloud, normals, np.random.default_rng(0), samples=100,
            position_sigma=position_sigma, rotation_sigma_degrees=rotation_sigma_degrees,
        )

    calm, shaky, wild = score(0.001, 1), score(0.01, 15), score(0.03, 40)
    assert calm > 0.95
    assert calm > shaky > wild


def test_ranking_orders_by_score_and_prefers_seen_contacts():
    cloud = box_cloud((0.5, 0.0), (0.06, 0.06, 0.06), camera=None)
    config = GraspConfig()
    candidates = generate_candidates(cloud, config)

    ranked = rank_candidates(candidates, cloud, np.random.default_rng(0), samples=10)

    scores = [c.score for c in ranked]
    assert len(ranked) == len(candidates)
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.8


def _bottle():
    """A wide box-shaped body with a narrow neck on top, like the mustard bottle."""
    body = box_cloud((0.5, 0.0), (0.06, 0.08, 0.12), camera=None)
    neck = box_cloud((0.5, 0.0), (0.03, 0.03, 0.06), camera=None) + [0.0, 0.0, 0.12]
    return np.vstack([body, neck])


def test_the_neck_of_a_bottle_fills_less_of_its_footprint_than_the_body():
    cloud = _bottle()

    assert footprint_fill(_grasp(z=0.17), cloud) < 0.3
    assert footprint_fill(_grasp(z=0.09), cloud) == pytest.approx(1.0, abs=0.05)


def test_off_center_distance_and_depth_are_measured_on_the_cloud():
    cloud = box_cloud((0.5, 0.0), (0.06, 0.06, 0.06), camera=None)
    grasp = GraspCandidate(position=np.array([0.53, 0.04, 0.05]), rotation=TOP_DOWN, width=0.06)

    assert off_center_distance(grasp, cloud) == pytest.approx(0.05, abs=0.002)
    assert depth_below_top(grasp, cloud) == pytest.approx(0.01, abs=0.001)
    assert depth_below_top(_grasp(z=0.01), cloud) == pytest.approx(0.02)


def test_with_one_view_ranking_prefers_the_deeper_centered_grasp():
    cloud = box_cloud((0.5, 0.0), (0.06, 0.06, 0.06))  # no grasp can pass: the far side is unseen
    shallow, deep = _grasp(z=0.055), _grasp(z=0.04)
    aside = GraspCandidate(position=np.array([0.52, 0.0, 0.04]), rotation=TOP_DOWN, width=0.06)

    ranked = rank_candidates([shallow, aside, deep], cloud, np.random.default_rng(0))

    assert ranked[0].position == pytest.approx(deep.position)
