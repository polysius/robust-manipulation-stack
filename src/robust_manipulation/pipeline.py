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
  finger touches something early;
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

from robust_manipulation.config import CameraConfig, GraspConfig, StackConfig
from robust_manipulation.data import (
    CollisionGrid,
    ConfigurationChecker,
    GraspCandidate,
    SensorFrame,
    VoxelGrid,
    VoxelState,
)
from robust_manipulation.evaluation.oracle import GroundTruthChecker, path_collides
from robust_manipulation.grasping.cloud import remove_statistical_outliers, voxel_downsample
from robust_manipulation.grasping.filtering import reachable_grasps
from robust_manipulation.grasping.pca_grasps import generate_candidates
from robust_manipulation.grasping.scoring import rank_candidates
from robust_manipulation.grasping.segmentation import target_points_from_labels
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
from robust_manipulation.planning.collision import GridChecker
from robust_manipulation.planning.prm import LazyPRM
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.planning.samplers import make_sampler
from robust_manipulation.planning.straight_line import is_path_valid, straight_line_path
from robust_manipulation.sim.camera import DepthCamera, draw_extrinsic_error
from robust_manipulation.sim.execution import Executor
from robust_manipulation.sim.ground_truth import GroundTruth
from robust_manipulation.sim.scene import SceneSpec, build_scene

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
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Perception:
    """What the cameras and the map produced."""

    frames: list[SensorFrame]  # every camera's frames, the primary camera's first
    voxels: VoxelGrid
    revision: int
    target_points: np.ndarray  # the target's surface, with flying pixels filtered out
    target_hits: np.ndarray  # every point labeled as the target, flying pixels included
    frustum: FrustumUnion  # one per camera, the primary camera's first
    view_target_points: list[np.ndarray]  # target_points split by the camera that saw them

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
    scene = build_scene(spec, config)
    # Built while the objects rest, so the lift is measured from here.
    executor = Executor(scene)
    ground_truth = GroundTruth(scene)

    with _timed(timings, "sense_and_map"):
        perception = sense(scene, config, rng)
    at_min, at_max = clamp_shares(perception.voxels.probabilities, config.map)
    if len(perception.target_points) == 0:
        return TrialResult("no_target", clamp_min_share=at_min, clamp_max_share=at_max, timings=timings)

    q_start = perception.frames[-1].arm_qpos
    with _timed(timings, "collision_grids"):
        grids = build_grids(perception, config, robot, q_start)
    transit_checker = _grid_checker(robot, grids.transit, config, "transit")
    approach_checker = _grid_checker(robot, grids.approach, config, "approach")

    with _timed(timings, "grasps"):
        grasp_config = grasp_config_for(robot, config)
        candidates = generate_candidates(
            perception.target_points, grasp_config, perception.camera_positions
        )
        ranked = rank_candidates(candidates, perception.target_points, rng, config=grasp_config)
        # Only the first few are planned, so the filter stops there instead of
        # solving IK for every candidate.
        reachable = reachable_grasps(
            ranked, robot, transit_checker, approach_checker, q_start, limit=MAX_PLANNED_GRASPS
        )
    result = TrialResult("no_grasp", candidates=len(candidates), reachable=len(reachable), timings=timings)
    result.clamp_min_share, result.clamp_max_share = at_min, at_max
    result.freed_voxels = count_freed_voxels(
        perception.voxels, config.map, config.workspace, perception.frustum, _start_body(robot, config, q_start)
    )
    plan = None
    planner_rng = None
    if reachable:
        # A copy of the stream as planning finds it, so that a replan can draw the
        # same samples without moving the trial's later draws.
        planner_rng = copy.deepcopy(rng)
        with _timed(timings, "planning"):
            plan = _plan_on_map(
                robot, config, grids, perception, transit_checker, approach_checker,
                reachable, q_start, rng, result.plan_stats,
            )
    if plan is None:
        if reachable:
            result.outcome = "no_plan"
        # With no candidates at all there is nothing for the map to have blocked,
        # so neither question applies and both stay None.
        if ranked:
            with _timed(timings, "blocked_by_unknown"):
                result.blocked_by_unknown = succeeds_with_unknown_free(
                    perception, config, robot, q_start, ranked, planner_rng
                )
        # D1 counts a trial as false-blocked whenever the map rules out a plan that
        # the true scene allows, including when it rules out every grasp pose.
        if run_oracle and ranked:
            with _timed(timings, "oracle"):
                result.false_blocked = oracle_finds_plan(
                    ground_truth, robot, config, rng, q_start, ranked, scene.target_body_id
                )
        return result

    result.needed_grasp_exception = needs_grasp_exception(transit_checker, approach_checker, plan.q_grasp)
    target = scene.target_body_id
    result.false_free = planned_paths_collide(ground_truth, plan, config.planner.edge_step, target)
    with _timed(timings, "execution"):
        execution = execute(executor, plan, robot, approach_checker)
        result.collided = execution.collided
        result.touched_target_before_close = execution.touched_target_before_close
        result.approach_corrections = execution.approach_corrections
        result.grasp_succeeded = executor.grasp_succeeded(target, SUCCESS_LIFT)
    if result.collided:
        result.outcome = "collision"
    elif not result.grasp_succeeded:
        result.outcome = "grasp_failed"
    else:
        result.outcome = "success"
    return result


def grasp_config_for(robot: PandaModel, config: StackConfig) -> GraspConfig:
    """The grasp settings with the palm where the collision check sees it.

    The collision spheres stand a little proud of the hand's mesh and carry D1's
    padding on top, so a grasp as deep as the real palm allows would never pass
    the check. Candidates that deep are not generated in the first place.
    """
    return replace(config.grasp, finger_depth=robot.palm_clearance - config.map.link_padding)


def sense(scene, config: StackConfig, rng: np.random.Generator) -> Perception:
    """Capture the configured number of frames from every camera and build the map."""
    occupancy = OccupancyMap(config.map, config.workspace)
    views = config.camera.views()
    # Extra cameras draw from child streams, which leave `rng` itself untouched.
    # Adding a camera therefore changes neither the primary camera's images nor
    # the trial's later draws, so variants compare like with like.
    view_rngs = [rng, *rng.spawn(len(views) - 1)]
    view_frames = [
        _capture_view(scene, view_config, view, view_rng)
        for view, (view_config, view_rng) in enumerate(zip(views, view_rngs))
    ]
    # Each camera has its own calibration error, so the extra ones are aligned to
    # the primary camera before their frames reach the map.
    primary = view_frames[0]
    view_frames[1:] = [register_frames(extra, primary, config.workspace) for extra in view_frames[1:]]
    frames = [frame for captured in view_frames for frame in captured]
    for frame in frames:
        occupancy.insert(frame, max_range=config.camera.max_range)

    # Ground-truth labels stand in for perception here (the sim-only segmenter).
    # The labels include the flying pixels along the target's silhouette, as a real
    # segmenter's cluster would. They are filtered out of the surface the grasps
    # are built on, but the map marked their voxels too, so the target's region
    # must still cover them.
    view_hits = [
        np.vstack([target_points_from_labels(f, scene.target_body_id) for f in captured])
        for captured in view_frames
    ]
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
    )


def _capture_view(
    scene, view_config: CameraConfig, view: int, rng: np.random.Generator
) -> list[SensorFrame]:
    """One camera's frames, all with the same calibration error."""
    error = draw_extrinsic_error(rng, view_config)
    with DepthCamera(scene, view_config, view) as camera:
        return [camera.capture(rng, error) for _ in range(view_config.frames)]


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

    def grid(finger_free_mask):
        return build_collision_grid(
            voxels,
            config.map,
            config.workspace,
            perception.frustum,
            robot_free_spheres=start_body,
            finger_free_mask=finger_free_mask,
            revision=perception.revision,
        )

    grasp = grid(target_region)
    approach = grasp
    if config.map.fingers_enter_unknown:
        # The lift is included: it starts where the approach ends, fingers in unknown space.
        approach = grid(target_region | (voxels.states == VoxelState.UNKNOWN))
    return Grids(transit=grid(None), grasp=grasp, approach=approach, target_region=target_region)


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

    plan = _plan_on_map(
        robot, free_config, grids, perception, transit_checker, approach_checker,
        reachable, q_start, planner_rng, stats=[],
    )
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


def _plan_on_map(
    robot, config, grids, perception, transit_checker, approach_checker, reachable, q_start, rng, stats
) -> GraspPlan | None:
    """Build the roadmap on the stack's map and plan the first grasp that works."""
    sampler = make_sampler(config.planner.sampler, robot.joint_limits, rng, config.planner)
    planner = LazyPRM(robot.joint_limits, sampler, config.planner)
    planner.build(transit_checker)
    setup = _map_setup(robot, config, grids, perception, transit_checker, approach_checker)
    return plan_first_feasible_grasp(planner, reachable, robot, q_start, setup, stats)


def _map_setup(robot, config, grids, perception, transit_checker, approach_checker) -> PlanningSetup:
    """The stack's own checks: D2's grids, with the held object attached for transfer."""
    table_top = config.workspace.table_center[2] + config.workspace.table_half_size[2]
    held_object = _held_object_points(perception.voxels, grids.target_region, table_top)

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


def execute(
    executor: Executor, plan: GraspPlan, robot: PandaModel, approach_checker: ConfigurationChecker
) -> Execution:
    """Run the plan in simulation."""
    before_close = [executor.open_gripper(), executor.follow(plan.transit_path)]
    approach = guarded_approach(
        executor, robot, approach_checker, plan.candidate, plan.approach_path, plan.q_lift
    )
    before_close += approach.motions
    from_close = [
        executor.close_gripper(),
        executor.follow(approach.lift_path),
        executor.follow(plan.transfer_path),
    ]
    return Execution(
        collided=any(step.collided for step in before_close + from_close),
        touched_target_before_close=any(step.touched_target for step in before_close),
        approach_corrections=approach.corrections,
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
