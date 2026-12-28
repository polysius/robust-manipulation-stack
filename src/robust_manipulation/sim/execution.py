"""Run a planned joint path on the simulated Panda and report what it touched.

The objects are held by friction. The weld attach mode is for planner-only runs:
it makes every lift succeed, which would hide grasp quality, so it is off by default.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import mujoco
import numpy as np

from robust_manipulation.sim.scene import (
    FINGER_BODY_NAMES,
    FINGER_JOINT_NAMES,
    GRASP_WELD_NAME,
    Scene,
)

GRIPPER_OPEN = 255.0
GRIPPER_CLOSED = 0.0

_GOAL_TOLERANCE = 0.01  # radians
_SETTLE_LIMIT = 1.0  # seconds to wait at the end of a path for the servos to arrive
_GRIPPER_RAMP = 0.5  # seconds; closing gently avoids batting the object away
_GRIPPER_HOLD = 0.5  # seconds for the grip force to build up
# Tendon length, half the finger opening, down to which a set grip force is held in full.
# Below it the force fades to nothing, so that fingers closing on air do not drive
# through each other. The thinnest target is several times wider.
_FULL_FORCE_LENGTH = 0.005
# Radians per second for motions that stop on touch. The arm travels on a little after
# it is told to stop: at full speed far enough to shove the object it just touched.
_GUARDED_JOINT_SPEED = 0.2


@dataclass(frozen=True)
class Contact:
    """A robot body touching something that is not part of the robot."""

    robot_body: str
    other_body: str  # "world" is the table
    other_body_id: int
    time: float  # simulation time of the first touch during this motion


@dataclass
class ExecutionResult:
    collided: bool  # touched anything other than the target, the table included
    touched_target: bool
    contacts: list[Contact] = field(default_factory=list)  # one per body pair
    reached: bool = True  # the arm ended within tolerance of the commanded joints
    final_arm_qpos: np.ndarray = None  # (7,)
    finger_opening: float = 0.0  # distance between the fingers, meters
    duration: float = 0.0  # simulated seconds
    # Fingers whose contact force ended the motion early; empty if it ran to the end.
    stopped_by: frozenset[str] = frozenset()


class Executor:
    def __init__(self, scene: Scene, max_joint_speed: float = 0.8, weld_attach: bool = False):
        self.scene = scene
        self.max_joint_speed = max_joint_speed  # radians per second
        self.weld_attach = weld_attach
        model = scene.model
        self._arm_actuators = [model.actuator(f"actuator{i}").id for i in range(1, 8)]
        self._gripper_actuator = model.actuator("actuator8").id
        self._finger_body_ids = [model.body(n).id for n in FINGER_BODY_NAMES]
        self._weld_id = model.equality(GRASP_WELD_NAME).id
        self._spring_stiffness = model.actuator_biasprm[self._gripper_actuator, 1]
        self._spring_force_range = model.actuator_forcerange[self._gripper_actuator].copy()
        # A position servo lags a moving reference by kd / kp seconds; feeding the velocity
        # forward keeps the arm on the path the planner checked.
        gain = model.actuator_gainprm[self._arm_actuators, 0]
        damping = -model.actuator_biasprm[self._arm_actuators, 2]
        self._servo_lag = damping / gain
        mujoco.mj_forward(model, scene.data)
        self._rest_heights = scene.data.xipos[:, 2].copy()

    def follow(
        self,
        path: np.ndarray,
        finger_force_limit: float | None = None,
        slow: bool = False,
        limit_while_settling: bool = False,
    ) -> ExecutionResult:
        """Move through the (K, 7) joint waypoints at a bounded joint speed.

        Motion starts from the current command, so a path that does not begin
        there is joined by a straight joint-space segment.

        With `finger_force_limit` in newtons, the arm moves slowly and stops where
        it is as soon as a finger presses on anything harder than that. With
        `slow`, it moves at that same speed but does not stop. The limit covers
        the motion along the path; with `limit_while_settling` it also covers the
        wait at the end for the servos to arrive.
        """
        data, dt = self.scene.data, self.scene.model.opt.timestep
        start_time = data.time
        contacts: dict[tuple[int, int], Contact] = {}
        command = self._arm_command()
        guarded = finger_force_limit is not None
        speed = _GUARDED_JOINT_SPEED if guarded or slow else self.max_joint_speed
        for waypoint in np.atleast_2d(np.asarray(path, dtype=float)):
            delta = waypoint - command
            steps = max(int(np.ceil(np.abs(delta).max() / speed / dt)), 1)
            velocity = delta / (steps * dt)
            for i in range(1, steps + 1):
                reference = command + delta * i / steps
                self._set_arm_command(reference + self._servo_lag * velocity)
                self._step(contacts)
                if finger_force_limit is not None:
                    stopped_by = self._fingers_pressing(finger_force_limit)
                    if stopped_by:
                        return self._stop(contacts, start_time, stopped_by)
            command = waypoint

        self._set_arm_command(command)
        for _ in range(int(_SETTLE_LIMIT / dt)):
            if self._arm_error(command) < _GOAL_TOLERANCE:
                break
            self._step(contacts)
            if limit_while_settling:
                stopped_by = self._fingers_pressing(finger_force_limit)
                if stopped_by:
                    return self._stop(contacts, start_time, stopped_by)
        return self._result(contacts, start_time, self._arm_error(command) < _GOAL_TOLERANCE)

    def _stop(
        self, contacts: dict[tuple[int, int], Contact], start_time: float, stopped_by: frozenset[str]
    ) -> ExecutionResult:
        """Hold the arm where it is, cutting a motion short."""
        self._set_arm_command(self.scene.reported_arm_qpos)
        result = self._result(contacts, start_time, reached=False)
        result.stopped_by = stopped_by
        return result

    # A real arm's servos close their loop on the encoders, so a command is in the
    # joint angles they read, and the joints end up off from it by their error.
    def _arm_command(self) -> np.ndarray:
        return self.scene.data.ctrl[self._arm_actuators] + self.scene.imperfections.encoder_offset

    def _set_arm_command(self, q: np.ndarray) -> None:
        self.scene.data.ctrl[self._arm_actuators] = q - self.scene.imperfections.encoder_offset

    def _fingers_pressing(self, force_limit: float) -> frozenset[str]:
        """Names of the fingers pushing on something with more than `force_limit` newtons."""
        model, data = self.scene.model, self.scene.data
        forces = dict.fromkeys(self._finger_body_ids, 0.0)
        wrench = np.zeros(6)  # normal force first, then friction and torques
        for index, contact in enumerate(data.contact):
            bodies = {int(model.geom_bodyid[g]) for g in contact.geom}
            touching = bodies & forces.keys()
            # Two fingers on each other are the hand closing, not a touch.
            if len(touching) != 1:
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            forces[touching.pop()] += wrench[0]
        return frozenset(model.body(i).name for i, force in forces.items() if force > force_limit)

    def open_gripper(self) -> ExecutionResult:
        self.scene.data.eq_active[self._weld_id] = 0
        self._release_grip_force()
        return self._move_gripper(GRIPPER_OPEN)

    def close_gripper(self) -> ExecutionResult:
        start_time = self.scene.data.time
        contacts: dict[tuple[int, int], Contact] = {}
        self._drive_gripper(GRIPPER_CLOSED, contacts)
        grip_force = self.scene.config.gripper.grip_force
        if grip_force is not None:
            # The fingers meet the object gently first, then press with the set force.
            # One result covers both phases, so a touch during the first still counts.
            self._apply_grip_force(grip_force)
            self._drive_gripper(GRIPPER_CLOSED, contacts)
        result = self._result(contacts, start_time, reached=True)
        if self.weld_attach and self._fingers_on(self.scene.target_body_id):
            self._attach_target()
        return result

    def grasp_succeeded(self, target_body_id: int, min_lift: float) -> bool:
        """The target rose by at least `min_lift` and both fingers are touching it."""
        mujoco.mj_forward(self.scene.model, self.scene.data)
        lift = self.scene.data.xipos[target_body_id, 2] - self._rest_heights[target_body_id]
        return bool(lift >= min_lift) and len(self._fingers_on(target_body_id)) == 2

    def _apply_grip_force(self, force: float) -> None:
        """Press each finger inward with `force` newtons at any opening above 1 cm.

        The actuator pulls on a tendon that gives each finger half its force. A
        much stiffer spring toward closed, clipped to that whole force, stays
        constant where the scene's spring weakens as the fingers come together.
        """
        model, gripper = self.scene.model, self._gripper_actuator
        model.actuator_biasprm[gripper, 1] = -2 * force / _FULL_FORCE_LENGTH
        model.actuator_forcerange[gripper] = (-2 * force, 2 * force)

    def _release_grip_force(self) -> None:
        model, gripper = self.scene.model, self._gripper_actuator
        model.actuator_biasprm[gripper, 1] = self._spring_stiffness
        model.actuator_forcerange[gripper] = self._spring_force_range

    def _move_gripper(self, command: float) -> ExecutionResult:
        start_time = self.scene.data.time
        contacts: dict[tuple[int, int], Contact] = {}
        self._drive_gripper(command, contacts)
        return self._result(contacts, start_time, reached=True)

    def _drive_gripper(self, command: float, contacts: dict[tuple[int, int], Contact]) -> None:
        """Ramp the gripper to `command`, hold it there, and record what it touches."""
        data, dt = self.scene.data, self.scene.model.opt.timestep
        start = data.ctrl[self._gripper_actuator]
        ramp_steps = int(_GRIPPER_RAMP / dt)
        for i in range(1, ramp_steps + int(_GRIPPER_HOLD / dt) + 1):
            data.ctrl[self._gripper_actuator] = start + (command - start) * min(i / ramp_steps, 1.0)
            self._step(contacts)

    def _step(self, contacts: dict[tuple[int, int], Contact]) -> None:
        mujoco.mj_step(self.scene.model, self.scene.data)
        self._record_contacts(contacts)

    def _touching_pairs(self) -> Iterable[tuple[int, int]]:
        """(robot body, other body) for every current contact between the two."""
        model, robot = self.scene.model, self.scene.robot_body_ids
        for contact in self.scene.data.contact:
            if contact.dist > 0:
                continue
            first, second = (int(model.geom_bodyid[g]) for g in contact.geom)
            if (first in robot) != (second in robot):
                yield (first, second) if first in robot else (second, first)

    def _record_contacts(self, contacts: dict[tuple[int, int], Contact]) -> None:
        model = self.scene.model
        for pair in self._touching_pairs():
            if pair not in contacts:
                contacts[pair] = Contact(
                    robot_body=model.body(pair[0]).name,
                    other_body=model.body(pair[1]).name,
                    other_body_id=pair[1],
                    time=float(self.scene.data.time),
                )

    def _fingers_on(self, body_id: int) -> set[int]:
        return {
            robot
            for robot, other in self._touching_pairs()
            if other == body_id and robot in self._finger_body_ids
        }

    def _attach_target(self) -> None:
        """Weld the target to the hand at their current relative pose."""
        model, data = self.scene.model, self.scene.data
        hand, target = model.body("hand").id, self.scene.target_body_id
        hand_inverse, rel_position, rel_quat = np.zeros(4), np.zeros(3), np.zeros(4)
        mujoco.mju_negQuat(hand_inverse, data.xquat[hand])
        mujoco.mju_rotVecQuat(rel_position, data.xpos[target] - data.xpos[hand], hand_inverse)
        mujoco.mju_mulQuat(rel_quat, hand_inverse, data.xquat[target])
        # Weld layout: anchor on body2 (3), pose of body2 in body1 (3 + 4), torque scale.
        weld = np.concatenate([np.zeros(3), rel_position, rel_quat, [1.0]])
        model.eq_data[self._weld_id, : len(weld)] = weld
        data.eq_active[self._weld_id] = 1

    def _arm_error(self, command: np.ndarray) -> float:
        return float(np.abs(self.scene.reported_arm_qpos - command).max())

    def _result(
        self, contacts: dict[tuple[int, int], Contact], start_time: float, reached: bool
    ) -> ExecutionResult:
        target = self.scene.target_body_id
        found = sorted(contacts.values(), key=lambda c: c.time)
        fingers = [self.scene.model.joint(n).qposadr[0] for n in FINGER_JOINT_NAMES]
        return ExecutionResult(
            collided=any(c.other_body_id != target for c in found),
            touched_target=any(c.other_body_id == target for c in found),
            contacts=found,
            reached=reached,
            final_arm_qpos=self.scene.reported_arm_qpos,
            finger_opening=float(self.scene.data.qpos[fingers].sum()),
            duration=float(self.scene.data.time - start_time),
        )
