import numpy as np
import pytest
from test_grasping_clouds import CAMERA, box_cloud

from robust_manipulation.config import GraspConfig, StackConfig
from robust_manipulation.evaluation.run import VARIANTS
from robust_manipulation.grasping.cloud import voxel_downsample
from robust_manipulation.grasping.pca_grasps import centroid_grasps, spends_width_margin
from robust_manipulation.grasping.proposal import propose_grasps

CONFIG = GraspConfig()


def _pose(candidate):
    return (*candidate.position, *candidate.rotation.ravel())


def test_centroid_grasp_of_a_box_comes_from_above_across_the_narrow_side():
    cloud = box_cloud((0.5, 0.1), (0.12, 0.05, 0.04))
    centroid = voxel_downsample(cloud, CONFIG.downsample_voxel).mean(axis=0)

    grasp, swapped = centroid_grasps(cloud, CONFIG)

    np.testing.assert_allclose(grasp.position, centroid, atol=1e-6)
    np.testing.assert_allclose(grasp.approach, [0.0, 0.0, -1.0], atol=1e-9)
    assert abs(grasp.rotation[1, 1]) > 0.99  # closes across y, the 5 cm side
    assert grasp.width == pytest.approx(0.05, abs=0.002)
    # The same grasp with the fingers swapped.
    np.testing.assert_allclose(swapped.position, grasp.position)
    np.testing.assert_allclose(swapped.rotation[:, 1], -grasp.rotation[:, 1])


def test_centroid_grasp_of_a_tall_object_stops_where_the_palm_meets_it():
    height = 0.12
    cloud = box_cloud((0.5, 0.0), (0.05, 0.05, height))

    grasp = centroid_grasps(cloud, CONFIG)[0]

    assert grasp.position[2] == pytest.approx(height - CONFIG.finger_depth, abs=0.002)


def test_centroid_grasp_takes_the_other_axis_when_the_narrow_one_does_not_fit():
    cloud = box_cloud((0.5, 0.0), (0.08, 0.07, 0.04), camera=None)
    narrow_hand = GraspConfig(max_opening=0.076)  # fits 7 cm plus its margin, not 8 cm

    assert abs(centroid_grasps(cloud, narrow_hand)[0].rotation[1, 1]) > 0.99


def test_an_object_wider_than_the_hand_both_ways_has_no_centroid_grasp():
    assert centroid_grasps(box_cloud((0.5, 0.0), (0.11, 0.10, 0.05)), CONFIG) == []


def test_unranked_is_the_ranked_candidates_in_another_order():
    cloud = box_cloud((0.5, 0.0), (0.12, 0.05, 0.08))

    def proposed(strategy):
        rng = np.random.default_rng(3)
        config = GraspConfig(strategy=strategy)
        return propose_grasps(cloud, config, CAMERA, rng), rng.random(4)

    ranked, draws_after_ranked = proposed("ranked")
    unranked, draws_after_unranked = proposed("unranked")

    assert list(map(_pose, unranked)) != list(map(_pose, ranked))
    assert sorted(map(_pose, unranked)) == sorted(map(_pose, ranked))
    # Planning goes on from the same point of the trial's stream.
    np.testing.assert_array_equal(draws_after_unranked, draws_after_ranked)


def test_the_grasp_variants_change_only_the_strategy():
    assert StackConfig().grasp.strategy == "ranked"
    for variant, strategy in (("grasp-centroid", "centroid"), ("grasp-unranked", "unranked")):
        config = VARIANTS[variant](StackConfig())
        assert config.grasp == GraspConfig(strategy=strategy)
        assert config.planner == StackConfig().planner and config.map == StackConfig().map


def test_grasps_that_spend_the_spare_room_come_after_the_others_which_do_not_change():
    # 7 cm across x, which the padding takes past the limit, and across y.
    cloud = box_cloud((0.5, 0.0), (0.070, 0.070, 0.05), camera=None)
    camera = np.array([-1.0, 0.0, 0.8])

    def proposed(**flags):
        rng = np.random.default_rng(3)
        return propose_grasps(cloud, GraspConfig(**flags), camera, rng), rng.random(4)

    without, draws_without = proposed()
    with_flag, draws_with_flag = proposed(padding_may_use_margin=True)

    assert without and len(with_flag) > len(without)
    assert list(map(_pose, with_flag[: len(without)])) == list(map(_pose, without))
    assert all(spends_width_margin(c, CONFIG) for c in with_flag[len(without) :])
    np.testing.assert_array_equal(draws_with_flag, draws_without)
