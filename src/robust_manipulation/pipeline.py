"""One pick-and-place trial: sense, map, grasp, plan, act, and score the result.

The steps follow docs/decisions.md:
- sense with a fixed camera (or, as a variant, several) for a fixed number of
  frames each and build the map (D1, D4);
- turn the map into collision grids under D2's rules: one for moving between
  places, one for the grasp, where the fingers may enter the target's voxels
  and occlusion shadow;
- propose PCA grasps, rank them by robust quality, keep the reachable ones;
- plan with one lazy PRM (D3): start to pre-grasp, then post-lift to a fixed
  drop-off configuration with the target attached; the approach, closing and
  lift are short straight motions, and the approach stops and shifts when a
  finger touches something early, or optionally gives the grasp up when a finger
  presses too hard;
- if the gripper reports that it holds nothing, get clear, look again and try
  another grasp, up to the configured number of attempts (one by default);
- execute in MuJoCo, holding the object by friction, and compare every planned
  path with the true scene to count false-free plans (D1).
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation

from robust_manipulation.config import CameraConfig, GraspConfig, StackConfig
from robust_manipulation.data import (
    CollisionGrid,
    ConfigurationChecker,
    GraspCandidate,
    SensorFrame,
    TableFloor,
    VoxelGrid,
    VoxelState,
)
from robust_manipulation.evaluation.oracle import GroundTruthChecker, path_collides
from robust_manipulation.evaluation.segment_score import SegmentScore, score_segment
from robust_manipulation.grasping.cloud import remove_statistical_outliers, voxel_downsample
from robust_manipulation.grasping.filtering import reachable_grasps
from robust_manipulation.grasping.proposal import propose_grasps
from robust_manipulation.grasping.segmentation import TABLE_CLEARANCE, segment_target_mask
from robust_manipulation.grasping.table_plane import fit_table_plane
from robust_manipulation.guarded_approach import guarded_approach
from robust_manipulation.mapping import (
    CameraFrustum,
    FrustumUnion,
    OccupancyMap,
    build_collision_grid,
    clamp_shares,
    count_freed_voxels,
    target_shadow_mask,
    transfer_free_mask,
)
from robust_manipulation.mapping.registration import register_frames
from robust_manipulation.mapping.robot_filter import joint_state_robot_filter
from robust_manipulation.mapping.self_calibration import calibrate_frames, over_table_footprint
from robust_manipulation.planning.collision import GridChecker
from robust_manipulation.planning.prm import LazyPRM
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.planning.samplers import make_sampler
from robust_manipulation.planning.straight_line import is_path_valid, straight_line_path
from robust_manipulation.regrasp import detect_failed_grasp, return_to_start, skip_near_failed
from robust_manipulation.sim.camera import DepthCamera, draw_extrinsic_error
from robust_manipulation.sim.execution import ExecutionResult, Executor
from robust_manipulation.sim.ground_truth import GroundTruth
from robust_manipulation.sim.imperfections import imperfection_stream
from robust_manipulation.sim.scene import Scene, SceneSpec, build_scene
from robust_manipulation.sim.target_hint import target_hint

# Meters the TCP rises straight up after closing: enough to lift the held object
# clear of its neighbors (the tallest, the cracker box, is 21 cm) before transfer.
LIFT_HEIGHT = 0.25
SUCCESS_LIFT = 0.10  # the target must end at least this much above where it rested
MAX_PLANNED_GRASPS = 5  # reachable grasps tried in planning before giving up
ATTACHED_SPHERE_SPACING = 0.03  # grid spacing of the spheres modeling the held object
# The transfer goal: the home pose turned toward the robot's right, clear of the table.
DROP_OFF = np.array([-0.8, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
ORACLE_BUDGET_FACTOR = 10  # D4: the false-blocked oracle gets ten times the budget


@dataclass
class TrialResult:
    outcome: str  # "success", "grasp_failed", "collision", "no_target", "no_grasp", "no_plan"
    collided: bool = False  # the robot touched something other than the target
    grasp_succeeded: bool = False
    false_free: bool = False  # a path the stack planned collides in the true scene
    false_blocked: bool | None = None  # None unless the oracle ran
    candidates: int = 0
    reachable: int = 0  # reachable grasps found, up to MAX_PLANNED_GRASPS
    # D1: shares of observed voxels at the clamping limits after sensing.
    clamp_min_share: float | None = None
    clamp_max_share: float | None = None
    # D2: voxels each rule freed, keyed as in count_freed_voxels.
    freed_voxels: dict[str, int] | None = None
    # D2: the planned grasp pose collides without the grasp exception.
    needed_grasp_exception: bool | None = None
    # D2: with unknown space free, a "no_grasp" trial finds a reachable grasp, or
    # a "no_plan" trial finds a plan. None for every other outcome.
    blocked_by_unknown: bool | None = None
    touched_target_before_close: bool | None = None  # None unless the plan was executed
    approach_corrections: int | None = None  # times the hand backed out and shifted
    plan_stats: list[dict] = field(default_factory=list)
    attempts: int = 0  # grasps executed
    success_attempt: int | None = None  # which attempt lifted the target, counting from 1
    grasp_attempts: list[dict] = field(default_factory=list)  # one per executed attempt
    retry_stopped_by: str | None = None  # why a failed grasp got no further attempt
    timings: dict[str, float] = field(default_factory=dict)
    # The first look's segment against the labels; None unless segmentation is geometric.
    segment_score: SegmentScore | None = None


@dataclass
class Perception:
    """What the cameras and the map produced."""

    frames: list[SensorFrame]  # every camera's frames, the primary camera's first
    voxels: VoxelGrid
    revision: int
    target_points: np.ndarray  # the target's surface, with flying pixels filtered out
    target_hits: np.ndarray  # every point segmented as the target, flying pixels included
    frustum: FrustumUnion  # one per camera, the primary camera's first
    view_target_points: list[np.ndarray]  # target_points split by the camera that saw them
    segment_score: SegmentScore | None = None  # None unless segmentation is geometric

    @property
    def camera_positions(self) -> np.ndarray:
        """(V, 3), where each camera is believed to be."""
        return np.array([frustum.position for frustum in self.frustum.frustums])


@dataclass
class Grids:
    transit: CollisionGrid  # moving between places: every link blocked by everything blocked
    grasp: CollisionGrid  # transfer: fingers and held object may enter the target's region
    # Approach, closing and lift. This is `grasp`, unless the fingers may enter unknown space.
    approach: CollisionGrid
    target_region: np.ndarray  # (nx, ny, nz) bool, the target's voxels plus its shadow


@dataclass
class PlanningSetup:
    """The collision checks one planning attempt uses: the stack's map, or ground truth."""

    transit: ConfigurationChecker  # start to pre-grasp
    approach: ConfigurationChecker  # pre-grasp to grasp, and the lift
    transfer_for: Callable[[int, np.ndarray], ConfigurationChecker]  # (grasp index, q_grasp)


@dataclass
class GraspPlan:
    grasp_index: int
    candidate: GraspCandidate
    transit_path: np.ndarray  # start to pre-grasp
    q_pregrasp: np.ndarray
    approach_path: np.ndarray  # pre-grasp to grasp, TCP on a straight line
    q_grasp: np.ndarray
    q_lift: np.ndarray
    transfer_path: np.ndarray  # post-lift to drop-off


def run_trial(
    spec: SceneSpec,
    config: StackConfig,
    robot: PandaModel,
    rng: np.random.Generator,
    run_oracle: bool = False,
) -> TrialResult:
    """Run one trial on a fresh scene. `robot` is reused across trials because
    fitting its collision spheres takes a few seconds."""
    timings: dict[str, float] = {}
    scene = build_scene(spec, config, imperfection_stream(rng))
    # Built while the objects rest, so the lift is measured from here.
    executor = Executor(scene)
    ground_truth = GroundTruth(scene)

    # The camera's calibration error is a property of the camera, so every look at
    # the scene has to draw the same one. Replaying this copy of the stream does that.
    sensing_rng = copy.deepcopy(rng)
    with _timed(timings, "sense_and_map"):
        perception = sense(scene, config, rng)
    at_min, at_max = clamp_shares(perception.voxels.probabilities, config.map)
    if len(perception.target_points) == 0:
        return TrialResult(
            "no_target", clamp_min_share=at_min, clamp_max_share=at_max, timings=timings,
            segment_score=perception.segment_score,
        )

    q_start = perception.frames[-1].arm_qpos
    result = TrialResult("no_grasp", timings=timings, segment_score=perception.segment_score)
    proposal = propose_plan(robot, config, perception, q_start, rng, timings, result.plan_stats)
    result.candidates, result.reachable = proposal.candidates, len(proposal.reachable)
    result.clamp_min_share, result.clamp_max_share = at_min, at_max
    result.freed_voxels = count_freed_voxels(
        perception.voxels, config.map, config.workspace, perception.frustum, _start_body(robot, config, q_start)
    )
    plan, grasps = proposal.plan, proposal.grasps
    if plan is None:
        if proposal.reachable:
            result.outcome = "no_plan"
        # With no candidates at all there is nothing for the map to have blocked,
        # so neither question applies and both stay None.
        if grasps:
            with _timed(timings, "blocked_by_unknown"):
                result.blocked_by_unknown = succeeds_with_unknown_free(
                    perception, config, robot, q_start, grasps, proposal.planner_rng
                )
        # D1 counts a trial as false-blocked whenever the map rules out a plan that
        # the true scene allows, including when it rules out every grasp pose.
        if run_oracle and grasps:
            with _timed(timings, "oracle"):
                result.false_blocked = oracle_finds_plan(
                    ground_truth, robot, config, rng, q_start, grasps, scene.target_body_id
                )
        return result

    result.needed_grasp_exception = needs_grasp_exception(
        proposal.transit_checker, proposal.approach_checker, plan.q_grasp
    )
    target = scene.target_body_id
    failed: list[GraspCandidate] = []
    for attempt in range(1, config.regrasp.max_attempts + 1):
        plan = proposal.plan
        result.false_free |= planned_paths_collide(ground_truth, plan, config.planner.edge_step, target)
        with _timed(timings, "execution"):
            execution = execute(
                executor, plan, robot, proposal.approach_checker, config.regrasp.empty_width,
                stop_on_failed_grasp=attempt < config.regrasp.max_attempts,
                give_up_when_pressing=config.approach.give_up_when_pressing,
            )
        _record_attempt(result, attempt, execution)
        # A collision has already decided the outcome, so nothing is left to retry for.
        if not execution.stopped or execution.collided:
            break

        failed.append(plan.candidate)
        with _timed(timings, "recovery"):
            # Moving between places, so the transit grid: the fingers keep out of the target.
            trip = return_to_start(executor, proposal.planner, proposal.transit_checker, q_start)
        if trip is None:
            result.retry_stopped_by = "no_way_home"
            break
        motions, home_path = trip
        # The way home is planned on a map the failed attempt may have made stale.
        result.false_free |= path_collides(ground_truth, home_path, config.planner.edge_step)
        result.collided |= any(motion.collided for motion in motions)
        result.grasp_attempts[-1] |= _target_disturbance(scene)
        if result.collided:
            break

        # Later attempts draw from child streams, so the first attempt's draws stay
        # what they are without regrasping.
        attempt_rng, noise_rng = rng.spawn(2)
        with _timed(timings, "sense_and_map"):
            perception = sense(scene, config, copy.deepcopy(sensing_rng), noise_rng)
        if len(perception.target_points) == 0:
            result.retry_stopped_by = "no_target"
            break
        proposal = propose_plan(
            robot, config, perception, perception.frames[-1].arm_qpos, attempt_rng,
            timings, result.plan_stats, failed,
        )
        if proposal.plan is None:
            result.retry_stopped_by = "no_plan" if proposal.reachable else "no_grasp"
            break

    if result.collided:
        result.outcome = "collision"
    elif not result.grasp_succeeded:
        result.outcome = "grasp_failed"
    else:
        result.outcome = "success"
    return result


def _record_attempt(result: TrialResult, attempt: int, execution: Execution) -> None:
    result.attempts = attempt
    result.collided |= execution.collided
    result.grasp_succeeded = execution.succeeded
    if execution.succeeded:
        result.success_attempt = attempt
    # The existing early-touch measurements stay those of the first attempt, so
    # that they compare with runs without regrasping.
    if attempt == 1:
        result.touched_target_before_close = execution.touched_target_before_close
        result.approach_corrections = execution.approach_corrections
    result.grasp_attempts.append(
        {
            "detected_failure": execution.detected_failure,
            "held_after_lift": execution.held_after_lift,
            "succeeded": execution.succeeded,
            "closed_width": execution.closed_width,
            "lifted_width": execution.lifted_width,
            "final_width": execution.final_width,
            "collided": execution.collided,
        }
    )


def _target_disturbance(scene) -> dict[str, float]:
    """For evaluation only: how far a failed attempt left the target from where it stood."""
    address = scene.model.joint(scene.model.body(scene.target_body_id).jntadr[0]).qposadr[0]
    now, before = scene.data.qpos[address : address + 7], scene.initial_qpos[address : address + 7]
    # The direction in the object's own frame that pointed up at the start, as it points now.
    body_up = Rotation.from_quat(before[3:], scalar_first=True).inv().apply([0.0, 0.0, 1.0])
    up_now = Rotation.from_quat(now[3:], scalar_first=True).apply(body_up)
    return {
        "target_moved": float(np.linalg.norm(now[:2] - before[:2])),
        "target_tilt_degrees": float(np.degrees(np.arccos(np.clip(up_now[2], -1.0, 1.0)))),
    }


@dataclass
class Proposal:
    """What one look at the scene leads to: the checks, the grasps and, if one works, a plan."""

    transit_checker: GridChecker
    approach_checker: GridChecker
    candidates: int
    grasps: list[GraspCandidate]  # in the order to try them
    reachable: list
    planner: LazyPRM | None  # None without a reachable grasp
    planner_rng: np.random.Generator | None  # the stream as planning found it
    plan: GraspPlan | None


def propose_plan(
    robot: PandaModel,
    config: StackConfig,
    perception: Perception,
    q_start: np.ndarray,
    rng: np.random.Generator,
    timings: dict[str, float],
    stats: list[dict],
    failed: list[GraspCandidate] = (),
) -> Proposal:
    """Grids, grasps without those close to a `failed` one, and the first plan that works."""
    with _timed(timings, "collision_grids"):
        grids = build_grids(perception, config, robot, q_start)
    transit_checker = _grid_checker(robot, grids.transit, config, "transit")
    approach_checker = _grid_checker(robot, grids.approach, config, "approach")

    with _timed(timings, "grasps"):
        grasp_config = grasp_config_for(robot, config)
        # In the order to try them: best first, or a baseline's own order.
        grasps = propose_grasps(
            perception.target_points, grasp_config, perception.camera_positions, rng, perception.frames
        )
        candidates = len(grasps)
        grasps = skip_near_failed(grasps, failed, config.regrasp)
        # Only the first few are planned, so the filter stops there instead of
        # solving IK for every candidate.
        reachable = reachable_grasps(
            grasps, robot, transit_checker, approach_checker, q_start, limit=MAX_PLANNED_GRASPS
        )

    planner = planner_rng = plan = None
    if reachable:
        # A copy of the stream as planning finds it, so that a replan can draw the
        # same samples without moving the trial's later draws.
        planner_rng = copy.deepcopy(rng)
        with _timed(timings, "planning"):
            planner = _build_planner(robot, config, transit_checker, rng)
            setup = _map_setup(robot, config, grids, perception, transit_checker, approach_checker)
            plan = plan_first_feasible_grasp(planner, reachable, robot, q_start, setup, stats)
    return Proposal(
        transit_checker, approach_checker, candidates, grasps, reachable, planner, planner_rng, plan
    )


def grasp_config_for(robot: PandaModel, config: StackConfig) -> GraspConfig:
    """The grasp settings with the palm where the collision check sees it.

    The collision spheres stand a little proud of the hand's mesh and carry D1's
    padding on top, so a grasp as deep as the real palm allows would never pass
    the check. Candidates that deep are not generated in the first place.
    """
    return replace(config.grasp, finger_depth=robot.palm_clearance - config.map.link_padding)


def sense(
    scene,
    config: StackConfig,
    rng: np.random.Generator,
    noise_rng: np.random.Generator | None = None,
) -> Perception:
    """Capture the configured number of frames from every camera and build the map.

    Each camera draws its calibration error from `rng`. Its pixel noise comes
    from `rng` too, unless `noise_rng` is given: a second look at the scene
    replays `rng` to keep the cameras' errors, and needs fresh noise.
    """
    occupancy = OccupancyMap(config.map, config.workspace)
    views = config.camera.views()
    # Extra cameras draw from child streams, which leave `rng` itself untouched.
    # Adding a camera therefore changes neither the primary camera's images nor
    # the trial's later draws, so variants compare like with like.
    view_rngs = [rng, *rng.spawn(len(views) - 1)]
    noise_rngs = view_rngs if noise_rng is None else noise_rng.spawn(len(views))
    view_frames = [
        _capture_view(scene, view_config, view, view_rng, view_noise_rng)
        for view, (view_config, view_rng, view_noise_rng) in enumerate(zip(views, view_rngs, noise_rngs))
    ]
    # The table and the robot's own body show each camera's error against the robot.
    if config.camera.self_calibrate:
        view_frames = [calibrate_frames(captured, scene, config.workspace) for captured in view_frames]
    # Each camera has its own calibration error, so the extra ones are aligned to
    # the primary camera before their frames reach the map.
    primary = view_frames[0]
    view_frames[1:] = [register_frames(extra, primary, config.workspace) for extra in view_frames[1:]]
    frames = [frame for captured in view_frames for frame in captured]
    for frame in frames:
        occupancy.insert(frame, max_range=config.camera.max_range)

    # Either way of segmenting includes flying pixels along the target's silhouette.
    # They are filtered out of the surface the grasps are built on, but the map
    # marked their voxels too, so the target's region must still cover them.
    view_hits, segment_score = _segment_views(scene, config, view_frames, rng)
    view_target_points = [remove_statistical_outliers(hits) for hits in view_hits]
    frustums = tuple(_frustum_of(captured[-1], config) for captured in view_frames)
    return Perception(
        frames,
        occupancy.to_voxel_grid(),
        occupancy.revision,
        np.vstack(view_target_points),
        np.vstack(view_hits),
        FrustumUnion(frustums),
        view_target_points,
        segment_score,
    )


def _segment_views(
    scene: Scene,
    config: StackConfig,
    view_frames: list[list[SensorFrame]],
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], SegmentScore | None]:
    """Each camera's points on the target, and how good they are if geometry chose them."""
    hint = None
    if config.segmentation.geometric:
        hint = target_hint(scene, rng, config.segmentation.hint_offset)

    view_points, view_labels, view_masks = [], [], []
    for captured in view_frames:
        points = np.vstack([frame.points for frame in captured])
        labels = np.concatenate([frame.point_body_ids for frame in captured])
        if config.segmentation.geometric:
            mask = segment_target_mask(
                points, config.workspace.table_top, hint, fit_plane=config.segmentation.fit_table_plane
            )
        else:
            # Ground-truth labels stand in for perception here (the sim-only segmenter).
            mask = labels == scene.target_body_id
        view_points.append(points)
        view_labels.append(labels)
        view_masks.append(mask)

    hits = [points[mask] for points, mask in zip(view_points, view_masks)]
    if not config.segmentation.geometric:
        return hits, None
    score = score_segment(
        np.concatenate(view_masks), np.concatenate(view_labels), scene.target_body_id, scene.body_ids.values()
    )
    return hits, score


def _capture_view(
    scene,
    view_config: CameraConfig,
    view: int,
    rng: np.random.Generator,
    noise_rng: np.random.Generator,
) -> list[SensorFrame]:
    """One camera's frames, all with the same calibration error from `rng`."""
    error = draw_extrinsic_error(rng, view_config, scene.config.imperfections.extrinsic_error_scale)
    # The arm holds still while the frames are taken, and it holds no object: a trial
    # senses before its first grasp, and again only after opening on a failed one.
    robot_filter = None
    if view_config.joint_state_filter:
        robot_filter = joint_state_robot_filter(scene, view_config.joint_state_filter_margin)
    with DepthCamera(scene, view_config, view) as camera:
        return [
            camera.capture(noise_rng, error, robot_filter=robot_filter)
            for _ in range(view_config.frames)
        ]


def _frustum_of(frame: SensorFrame, config: StackConfig) -> CameraFrustum:
    return CameraFrustum(
        frame.intrinsics, frame.camera_position, frame.camera_rotation, config.camera.max_range
    )


def build_grids(perception: Perception, config: StackConfig, robot: PandaModel, q_start: np.ndarray) -> Grids:
    """The two collision grids D2 calls for."""
    voxels = perception.voxels
    start_body = _start_body(robot, config, q_start)

    shadow = _target_shadow(perception, config)
    target_region = transfer_free_mask(voxels, perception.target_hits, shadow)

    def grid(finger_free_mask, finger_floor=None):
        return build_collision_grid(
            voxels,
            config.map,
            config.workspace,
            perception.frustum,
            robot_free_spheres=start_body,
            finger_free_mask=finger_free_mask,
            revision=perception.revision,
            finger_floor=finger_floor,
        )

    grasp = grid(target_region)
    approach = grasp
    if config.map.fingers_enter_unknown or config.map.fingers_to_table_plane:
        # The lift is included: it starts where the approach ends. Transfer keeps the
        # table's voxels, which the held object is checked against.
        approach_free = target_region
        if config.map.fingers_enter_unknown:
            approach_free = target_region | (voxels.states == VoxelState.UNKNOWN)
        floor = _table_floor(perception, config) if config.map.fingers_to_table_plane else None
        approach = grid(approach_free, floor)
    return Grids(transit=grid(None), grasp=grasp, approach=approach, target_region=target_region)


def _table_floor(perception: Perception, config: StackConfig) -> TableFloor:
    """The table as the cameras see it, to hold the fingers above."""
    points = np.vstack([frame.points for frame in perception.frames])
    points = points[over_table_footprint(points, config.workspace)]
    plane = fit_table_plane(points, config.workspace.table_top, TABLE_CLEARANCE)
    return TableFloor(
        config.workspace.table_top, plane.normal, plane.offset, config.map.finger_table_clearance
    )


def _target_shadow(perception: Perception, config: StackConfig) -> np.ndarray:
    """D2's "target's own shadow": unknown voxels that the target hides from every
    camera that could see them.

    A voxel behind the target for one camera but in view of another camera,
    and not behind the target from there, is hidden from that camera by
    something else, such as the neighbor it may belong to. It stays blocked.
    With one camera this is that camera's shadow, as before.
    """
    voxels = perception.voxels
    behind_target = [
        target_shadow_mask(voxels, points, frustum.position, config.grasp.max_opening)
        for frustum, points in zip(perception.frustum.frustums, perception.view_target_points)
    ]
    shadow = np.logical_or.reduce(behind_target)
    candidates = np.argwhere(shadow)
    centers = voxels.centers_of(candidates)
    for frustum, behind in zip(perception.frustum.frustums, behind_target):
        hidden_by_something_else = frustum.contains(centers) & ~behind[tuple(candidates.T)]
        shadow[tuple(candidates[hidden_by_something_else].T)] = False
    return shadow


def needs_grasp_exception(transit: GridChecker, grasp: GridChecker, q_grasp: np.ndarray) -> bool:
    """D2: is a finger sphere at q_grasp blocked without the exception and clear with it?"""
    without_exception = transit.colliding_finger_spheres(q_grasp)
    with_exception = grasp.colliding_finger_spheres(q_grasp)
    return bool(np.any(without_exception & ~with_exception))


def succeeds_with_unknown_free(
    perception: Perception,
    config: StackConfig,
    robot: PandaModel,
    q_start: np.ndarray,
    ranked: list[GraspCandidate],
    planner_rng: np.random.Generator | None,
) -> bool:
    """D2: did unknown space alone stop a failed trial? Retry on the same map with it free.

    Without `planner_rng` the trial found no reachable grasp, so finding one is
    enough. With it the trial found no path, so a whole plan has to come out.
    """
    free_config = replace(config, map=replace(config.map, unknown_policy="free"))
    grids = build_grids(perception, free_config, robot, q_start)
    transit_checker = _grid_checker(robot, grids.transit, free_config, "transit")
    approach_checker = _grid_checker(robot, grids.approach, free_config, "approach")
    reachable = reachable_grasps(
        ranked, robot, transit_checker, approach_checker, q_start, limit=MAX_PLANNED_GRASPS
    )
    if planner_rng is None or not reachable:
        return bool(reachable)

    planner = _build_planner(robot, free_config, transit_checker, planner_rng)
    setup = _map_setup(robot, free_config, grids, perception, transit_checker, approach_checker)
    plan = plan_first_feasible_grasp(planner, reachable, robot, q_start, setup, stats=[])
    return plan is not None


def plan_first_feasible_grasp(
    planner: LazyPRM,
    reachable: list,
    robot: PandaModel,
    q_start: np.ndarray,
    setup: PlanningSetup,
    stats: list[dict],
) -> GraspPlan | None:
    """Try the reachable grasps in rank order; return the first that plans end to end.

    Appends one entry to `stats` per step tried, so a grasp that drops out
    says where: the transit or transfer query, the straight approach, or the lift.
    """
    for index, (candidate, q_pregrasp, _) in enumerate(reachable):
        transit = planner.query(q_start, q_pregrasp, setup.transit)
        stats.append({"grasp": index, "query": "transit", **transit.stats})
        if not transit.solved:
            continue
        line = straight_line_path(robot, q_pregrasp, candidate.position, candidate.rotation)
        approach_path = None if line is None else np.vstack([q_pregrasp, line])
        if approach_path is None or not is_path_valid(setup.approach, approach_path):
            reason = "no_ik" if approach_path is None else "blocked"
            stats.append({"grasp": index, "query": "approach", "reason": reason})
            continue
        q_grasp = approach_path[-1]

        q_lift = robot.solve_ik(candidate.position + [0.0, 0.0, LIFT_HEIGHT], candidate.rotation, q_grasp)
        if q_lift is None or not setup.approach.is_edge_valid(q_grasp, q_lift):
            reason = "no_ik" if q_lift is None else "blocked"
            stats.append({"grasp": index, "query": "lift", "reason": reason})
            continue

        transfer = planner.query(q_lift, DROP_OFF, setup.transfer_for(index, q_grasp))
        stats.append({"grasp": index, "query": "transfer", **transfer.stats})
        if transfer.solved:
            return GraspPlan(
                index, candidate, transit.path, q_pregrasp, approach_path, q_grasp, q_lift, transfer.path
            )
    return None


def _build_planner(robot, config, transit_checker, rng) -> LazyPRM:
    """The roadmap on the stack's map."""
    sampler = make_sampler(config.planner.sampler, robot.joint_limits, rng, config.planner)
    planner = LazyPRM(robot.joint_limits, sampler, config.planner)
    planner.build(transit_checker)
    return planner


def _map_setup(robot, config, grids, perception, transit_checker, approach_checker) -> PlanningSetup:
    """The stack's own checks: D2's grids, with the held object attached for transfer."""
    held_object = _held_object_points(perception.voxels, grids.target_region, config.workspace.table_top)

    def transfer_for(index: int, q_grasp: np.ndarray) -> GridChecker:
        attached = _attached_spheres(held_object, robot, q_grasp)
        return _grid_checker(robot, grids.grasp, config, "transfer", grasp_id=index, attached_spheres=attached)

    return PlanningSetup(transit_checker, approach_checker, transfer_for)


@dataclass
class Execution:
    """What happened when the plan ran in simulation."""

    collided: bool  # the robot touched something other than the target
    touched_target_before_close: bool
    approach_corrections: int
    closed_width: float | None  # finger opening after closing, meters; None if it never closed
    lifted_width: float | None  # and after the lift
    final_width: float  # and where the motion ended
    # What the finger widths say (see detect_failed_grasp), or "gave_up" if the
    # approach gave the grasp up before closing.
    detected_failure: str | None
    held_after_lift: bool  # ground truth at the same moment, to score the detector
    stopped: bool  # the failure ended the run before the transfer, for another attempt
    succeeded: bool  # ground truth: the target is still up in the hand at the end


def execute(
    executor: Executor,
    plan: GraspPlan,
    robot: PandaModel,
    approach_checker: ConfigurationChecker,
    empty_width: float,
    stop_on_failed_grasp: bool = False,
    give_up_when_pressing: bool = False,
) -> Execution:
    """Run the plan in simulation.

    With `stop_on_failed_grasp`, a grasp the finger widths show as failed ends the
    run after the lift, so that another attempt can follow. With
    `give_up_when_pressing`, a grasp the approach gives up ends the run there.
    """
    target = executor.scene.target_body_id
    before_close = [executor.open_gripper(), executor.follow(plan.transit_path)]
    approach = guarded_approach(
        executor, robot, approach_checker, plan.candidate, plan.approach_path, plan.q_lift,
        give_up_when_pressing,
    )
    before_close += approach.motions
    if approach.gave_up:
        return _given_up(before_close, approach.corrections, stop_on_failed_grasp)
    close = executor.close_gripper()
    lift = executor.follow(approach.lift_path)
    from_close = [close, lift]

    detected_failure = detect_failed_grasp(close.finger_opening, lift.finger_opening, empty_width)
    held_after_lift = executor.grasp_succeeded(target, SUCCESS_LIFT)
    stopped = stop_on_failed_grasp and detected_failure is not None
    if not stopped:
        from_close.append(executor.follow(plan.transfer_path))
    return Execution(
        collided=any(step.collided for step in before_close + from_close),
        touched_target_before_close=any(step.touched_target for step in before_close),
        approach_corrections=approach.corrections,
        closed_width=close.finger_opening,
        lifted_width=lift.finger_opening,
        final_width=from_close[-1].finger_opening,
        detected_failure=detected_failure,
        held_after_lift=held_after_lift,
        stopped=stopped,
        succeeded=not stopped and executor.grasp_succeeded(target, SUCCESS_LIFT),
    )


def _given_up(motions: list[ExecutionResult], corrections: int, stopped: bool) -> Execution:
    """A grasp the approach gave up: the hand is back out, still open and empty."""
    return Execution(
        collided=any(motion.collided for motion in motions),
        touched_target_before_close=any(motion.touched_target for motion in motions),
        approach_corrections=corrections,
        closed_width=None,
        lifted_width=None,
        final_width=motions[-1].finger_opening,
        detected_failure="gave_up",
        held_after_lift=False,
        stopped=stopped,
        succeeded=False,
    )


def planned_paths_collide(ground_truth: GroundTruth, plan: GraspPlan, step: float, target: int) -> bool:
    """D1's false-free count: does any planned motion collide in the true scene?

    Contact with the target is allowed from the approach on. Ground truth does
    not move the held object with the hand, so the carried object itself is not
    checked during transfer. Corrections the guarded approach makes are not
    planned motions: the map checks them before they run, and any contact they
    make counts as a collision during execution.
    """
    approach_and_lift = np.vstack([plan.approach_path, plan.q_lift])
    return (
        path_collides(ground_truth, plan.transit_path, step)
        or path_collides(ground_truth, approach_and_lift, step, allowed_body_ids=[target])
        or path_collides(ground_truth, plan.transfer_path, step, allowed_body_ids=[target])
    )


def oracle_finds_plan(
    ground_truth: GroundTruth,
    robot: PandaModel,
    config: StackConfig,
    rng: np.random.Generator,
    q_start: np.ndarray,
    ranked: list[GraspCandidate],
    target_body_id: int,
) -> bool:
    """D4's oracle: the stack's chain from the reachability filter on, for the same
    ranked candidates, on true geometry with ten times the planning budget.

    Reachability is judged on true geometry too, so a grasp pose the map wrongly
    blocked still gets its chance. From the approach on, touching the target is
    allowed. Ground truth does not carry the object with the hand, so the oracle's
    transfer is more permissive than the stack's, which counts the held object.
    """
    oracle_config = _scaled_budget(config.planner, ORACLE_BUDGET_FACTOR)
    step = oracle_config.edge_step
    transit = GroundTruthChecker(ground_truth, robot, step, "oracle_transit")
    near_target = GroundTruthChecker(ground_truth, robot, step, "oracle_grasp", [target_body_id])
    setup = PlanningSetup(transit, near_target, lambda index, q_grasp: near_target)
    reachable = reachable_grasps(ranked, robot, transit, near_target, q_start, limit=MAX_PLANNED_GRASPS)
    if not reachable:
        return False

    sampler = make_sampler(oracle_config.sampler, robot.joint_limits, rng, oracle_config)
    planner = LazyPRM(robot.joint_limits, sampler, oracle_config)
    planner.build(transit)
    return plan_first_feasible_grasp(planner, reachable, robot, q_start, setup, stats=[]) is not None


def _scaled_budget(planner_config, factor: int):
    return replace(
        planner_config,
        max_collision_checks=planner_config.max_collision_checks * factor,
        time_budget=planner_config.time_budget * factor,
    )


def _grid_checker(robot, grid, config: StackConfig, setup: str, grasp_id=None, attached_spheres=None) -> GridChecker:
    return GridChecker(
        robot,
        grid,
        padding=config.map.link_padding,
        edge_step=config.planner.edge_step,
        setup_name=setup,
        grasp_id=grasp_id,
        attached_spheres=attached_spheres,
    )


def _start_body(robot: PandaModel, config: StackConfig, q_start: np.ndarray):
    """The padded robot at the start state, which D2's robot filter frees."""
    centers, radii = robot.collision_spheres(q_start)
    return centers, radii + config.map.link_padding


def _held_object_points(
    voxels: VoxelGrid, target_region: np.ndarray, table_top: float
) -> np.ndarray:
    """D2: the held object is the target's voxels plus its shadow, thinned to a coarse grid.

    The shadow runs on below the table top, where the object cannot be, so that
    part is cut off.
    """
    centers = voxels.centers_of(np.argwhere(target_region))
    return voxel_downsample(centers[centers[:, 2] > table_top], ATTACHED_SPHERE_SPACING)


def _attached_spheres(held_points: np.ndarray, robot: PandaModel, q_grasp: np.ndarray):
    """Spheres in the TCP frame that cover the held object, which then moves with the hand."""
    position, rotation = robot.tcp_pose(q_grasp)
    centers_in_tcp = (held_points - position) @ rotation
    # A sphere through the corners of a grid cell covers the whole cell.
    radius = ATTACHED_SPHERE_SPACING * np.sqrt(3) / 2
    return centers_in_tcp, np.full(len(centers_in_tcp), radius)


@contextmanager
def _timed(timings: dict[str, float], name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - start
