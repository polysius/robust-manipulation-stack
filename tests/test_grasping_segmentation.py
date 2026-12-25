import numpy as np
from test_grasping_clouds import box_cloud

from robust_manipulation.data import CameraIntrinsics, SensorFrame
from robust_manipulation.grasping.segmentation import (
    segment_target,
    segment_target_mask,
    target_points_from_labels,
)


def _scene():
    table_x, table_y = np.meshgrid(np.arange(0.3, 0.8, 0.005), np.arange(-0.3, 0.3, 0.005))
    table = np.column_stack([table_x.ravel(), table_y.ravel(), np.zeros(table_x.size)])
    big = box_cloud((0.5, 0.15), (0.08, 0.08, 0.10))
    small = box_cloud((0.5, -0.15), (0.04, 0.04, 0.05))
    return table, big, small


def test_removes_table_and_picks_cluster_by_hint_or_size():
    table, big, small = _scene()
    points = np.vstack([table, big, small])

    largest = segment_target(points)
    hinted = segment_target(points, hint=np.array([0.5, -0.15, 0.03]))

    assert largest[:, 2].min() > 0.004 and hinted[:, 2].min() > 0.004
    assert np.all(largest[:, 1] > 0.1) and len(largest) > 0.9 * np.sum(big[:, 2] > 0.005)
    assert np.all(hinted[:, 1] < -0.1) and len(hinted) > 0.9 * np.sum(small[:, 2] > 0.005)


def test_empty_table_gives_no_points():
    table, _, _ = _scene()
    assert segment_target(table).shape == (0, 3)


def test_the_mask_picks_the_same_points_and_spans_the_whole_cloud():
    table, big, small = _scene()
    points = np.vstack([table, big, small])
    hint = np.array([0.5, -0.15, 0.03])

    mask = segment_target_mask(points, hint=hint)

    assert mask.shape == (len(points),) and not mask[: len(table)].any()
    np.testing.assert_array_equal(points[mask], segment_target(points, hint=hint))


def test_label_segmenter_selects_the_body():
    points = np.arange(12.0).reshape(4, 3)
    frame = SensorFrame(
        depth=np.zeros((2, 2), np.float32),
        body_ids=np.zeros((2, 2), np.int32),
        robot_mask=np.zeros((2, 2), bool),
        intrinsics=CameraIntrinsics(2, 2, 1.0, 1.0, 1.0, 1.0),
        camera_position=np.zeros(3),
        camera_rotation=np.eye(3),
        points=points,
        point_body_ids=np.array([1, 2, 1, 3]),
        arm_qpos=np.zeros(7),
    )
    np.testing.assert_array_equal(target_points_from_labels(frame, 1), points[[0, 2]])
