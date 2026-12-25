"""Joint waypoints that carry the TCP along a straight line.

A single joint-space segment moves the TCP along a curve. Over the 10 cm approach
it leaves the straight line by about 3 mm in the median and up to 1 cm, which is
more than the room an open finger has beside a wide object.
"""

from __future__ import annotations

import numpy as np

from robust_manipulation.data import ConfigurationChecker, RobotModel

# Meters between IK waypoints. Between two this close the TCP stays within about 2 mm of the line.
WAYPOINT_SPACING = 0.02
# Radians. A larger change between neighboring waypoints means IK jumped to another
# posture, and the TCP would swing far off the line to get there.
MAX_JOINT_STEP = 0.3


def straight_line_path(
    robot: RobotModel, q_from: np.ndarray, position: np.ndarray, rotation: np.ndarray
) -> np.ndarray | None:
    """(K, 7) waypoints after q_from that end with the TCP at `position`, or None.

    `rotation` is held along the way. None means some point of the line has no
    solution close to the previous one.
    """
    start, _ = robot.tcp_pose(q_from)
    count = max(int(np.ceil(np.linalg.norm(position - start) / WAYPOINT_SPACING)), 1)
    q = q_from
    path = []
    for share in np.linspace(0.0, 1.0, count + 1)[1:]:
        next_q = robot.solve_ik(start + share * (position - start), rotation, q)
        if next_q is None or np.abs(next_q - q).max() > MAX_JOINT_STEP:
            return None
        path.append(next_q)
        q = next_q
    return np.array(path)


def is_path_valid(checker: ConfigurationChecker, path: np.ndarray) -> bool:
    """Whether every segment between neighboring waypoints is free."""
    return all(checker.is_edge_valid(a, b) for a, b in zip(path[:-1], path[1:]))
