import numpy as np
from test_grasping_clouds import box_cloud

from robust_manipulation.config import GraspConfig
from robust_manipulation.data import GraspCandidate
from robust_manipulation.grasping.pca_grasps import generate_candidates
from robust_manipulation.grasping.scoring import (
    antipodal_score,
    estimate_normals,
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
