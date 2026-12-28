import numpy as np
import pytest

from robust_manipulation import pipeline
from robust_manipulation.grasping import proposal
from robust_manipulation.config import RegraspConfig, StackConfig
from robust_manipulation.data import GraspCandidate
from robust_manipulation.evaluation.run import VARIANTS
from robust_manipulation.guarded_approach import ApproachResult
from robust_manipulation.pipeline import run_trial
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.regrasp import detect_failed_grasp, skip_near_failed
from robust_manipulation.sim.execution import Executor
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec, build_scene

TOP_DOWN = np.diag([1.0, -1.0, -1.0])
BRICK_ALONE = SceneSpec([ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.0))], target="061_foam_brick")


@pytest.fixture(scope="module")
def robot():
    return PandaModel()


def _grasp(position, turn_degrees=0.0):
    cos, sin = np.cos(np.radians(turn_degrees)), np.sin(np.radians(turn_degrees))
    about_z = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    return GraspCandidate(np.array(position, dtype=float), about_z @ TOP_DOWN, width=0.05)


@pytest.mark.parametrize(
    ("closed", "lifted", "verdict"),
    [(0.0003, 0.0003, "empty"), (0.05, 0.0004, "slipped"), (0.05, 0.048, None)],
)
def test_the_finger_widths_tell_a_miss_from_a_slip_from_a_hold(closed, lifted, verdict):
    assert detect_failed_grasp(closed, lifted, RegraspConfig().empty_width) == verdict


def test_only_candidates_close_to_a_failed_one_are_skipped():
    failed = _grasp([0.5, 0.0, 0.05])
    nearby = _grasp([0.51, 0.0, 0.05], turn_degrees=15)
    fingers_swapped = _grasp([0.5, 0.0, 0.05], turn_degrees=180)
    elsewhere = _grasp([0.53, 0.0, 0.05])
    turned = _grasp([0.5, 0.0, 0.05], turn_degrees=90)

    kept = skip_near_failed([nearby, elsewhere, fingers_swapped, turned], [failed], RegraspConfig())

    assert kept == [elsewhere, turned]


@pytest.mark.sim
@pytest.mark.parametrize(("height", "verdict"), [(0.02, None), (0.12, "empty")])
def test_the_detector_reads_a_held_brick_and_an_empty_close(robot, height, verdict):
    scene = build_scene(BRICK_ALONE, StackConfig())
    executor = Executor(scene)
    grasp = scene.data.xipos[scene.target_body_id][:2].copy()
    q = scene.arm_qpos
    path = []
    for z in (0.20, height, 0.25):
        q = robot.solve_ik(np.array([*grasp, z]), TOP_DOWN, q)
        path.append(q)

    executor.follow(np.array(path[:2]))
    closed = executor.close_gripper()
    lifted = executor.follow(path[2][None])

    detected = detect_failed_grasp(closed.finger_opening, lifted.finger_opening, RegraspConfig().empty_width)
    assert detected == verdict
    assert executor.grasp_succeeded(scene.target_body_id, 0.1) == (verdict is None)


def _run(robot, max_attempts):
    config = StackConfig(regrasp=RegraspConfig(max_attempts=max_attempts))
    return run_trial(BRICK_ALONE, config, robot, np.random.default_rng(3))


def _make_the_first_grasp_miss(monkeypatch):
    """Put a grasp that closes on air above the object first on the first look."""
    rank = proposal.rank_candidates
    looks = []

    def rank_with_a_miss_first(candidates, points, rng, **kwargs):
        ranked = rank(candidates, points, rng, **kwargs)
        looks.append(ranked)
        if len(looks) > 1:
            return ranked
        middle = points.mean(axis=0)
        return [_grasp([middle[0], middle[1], points[:, 2].max() + 0.08]), *ranked]

    monkeypatch.setattr(proposal, "rank_candidates", rank_with_a_miss_first)


@pytest.mark.sim
def test_a_failed_first_grasp_is_followed_by_one_that_succeeds(robot, monkeypatch):
    _make_the_first_grasp_miss(monkeypatch)

    result = _run(robot, max_attempts=3)

    assert result.outcome == "success" and not result.collided
    assert (result.attempts, result.success_attempt) == (2, 2)
    first, second = result.grasp_attempts
    assert first["detected_failure"] == "empty" and not first["held_after_lift"]
    assert second["detected_failure"] is None and second["held_after_lift"]


@pytest.mark.sim
def test_one_attempt_by_default_ends_at_the_failed_grasp(robot, monkeypatch):
    _make_the_first_grasp_miss(monkeypatch)

    result = _run(robot, max_attempts=StackConfig().regrasp.max_attempts)

    assert result.outcome == "grasp_failed"
    assert (result.attempts, result.success_attempt) == (1, None)
    assert result.grasp_attempts[0]["detected_failure"] == "empty"


@pytest.mark.sim
def test_a_grasp_that_holds_the_first_time_runs_the_same_with_more_attempts_allowed(robot):
    one, three = _run(robot, max_attempts=1), _run(robot, max_attempts=3)

    assert one.outcome == three.outcome == "success"
    assert one.grasp_attempts == three.grasp_attempts
    checks = lambda result: [(s["query"], s.get("collision_checks")) for s in result.plan_stats]
    assert checks(one) == checks(three)


def _make_the_first_approach_give_up(monkeypatch):
    """Report the first approach as given up, with the arm backed out to its pre-grasp."""
    approach = pipeline.guarded_approach
    calls = []

    def give_up_first(executor, robot, checker, candidate, path, q_lift, give_up_when_pressing):
        calls.append(candidate)
        if len(calls) > 1:
            return approach(executor, robot, checker, candidate, path, q_lift, give_up_when_pressing)
        stayed = executor.follow(path[:1])
        return ApproachResult([stayed], corrections=3, lift_path=None, gave_up=True)

    monkeypatch.setattr(pipeline, "guarded_approach", give_up_first)


@pytest.mark.sim
def test_a_given_up_grasp_is_followed_by_the_next_one(robot, monkeypatch):
    _make_the_first_approach_give_up(monkeypatch)

    result = _run(robot, max_attempts=3)

    assert result.outcome == "success"
    assert (result.attempts, result.success_attempt) == (2, 2)
    assert result.grasp_attempts[0]["detected_failure"] == "gave_up"
    assert result.grasp_attempts[0]["closed_width"] is None


@pytest.mark.sim
def test_without_regrasping_a_given_up_grasp_ends_the_trial(robot, monkeypatch):
    _make_the_first_approach_give_up(monkeypatch)

    result = _run(robot, max_attempts=1)

    assert result.outcome == "grasp_failed"
    assert result.attempts == 1 and result.retry_stopped_by is None
    assert result.grasp_attempts[0]["detected_failure"] == "gave_up"


def test_the_regrasp_variant_only_allows_more_attempts():
    config = VARIANTS["regrasp"](StackConfig())

    assert config.regrasp == RegraspConfig(max_attempts=3)
    assert config.map == StackConfig().map and config.planner == StackConfig().planner
