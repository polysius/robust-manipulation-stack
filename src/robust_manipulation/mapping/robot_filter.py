"""D2's robot filter from the joint state: which points of a depth image are the robot's?

The robot's collision hulls are posed by forward kinematics at the angles the
encoders report, and a point within a margin of one of them counts as robot.
Unlike the simulator's segmentation image, this can be wrong both ways: the
camera's pose, the depth and the encoders all carry errors.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from robust_manipulation.mapping.self_calibration import posed_robot_hulls, within_hulls
from robust_manipulation.sim.scene import FINGER_JOINT_NAMES, Scene


def joint_state_robot_filter(scene: Scene, margin: float) -> Callable[[np.ndarray], np.ndarray]:
    """A test of world points (N, 3) against the robot where its joints say it is now.

    Only joint readings and the robot model go in. The finger joints are read
    as they are, since the encoder imperfection covers the arm only.
    """
    finger_qpos = np.array([scene.data.joint(name).qpos[0] for name in FINGER_JOINT_NAMES])
    meshes = posed_robot_hulls(
        scene.model, scene.robot_body_ids, scene.reported_arm_qpos, finger_qpos, scene.imperfections
    )
    return partial(within_hulls, meshes=meshes, margin=margin)
