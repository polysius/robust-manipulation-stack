"""Run randomized pick trials and summarize them.

    python -m robust_manipulation.evaluation.run --trials 40 --workers 3
    python -m robust_manipulation.evaluation.run --summarize results/eval.jsonl

Each trial samples a scene from its seed, so a (variant, scene type, seed)
triple always replays the same scene, noise and roadmap. Records are appended
to a JSON-lines file as trials finish, so an interrupted run keeps its data.
"""

from __future__ import annotations

import os

# MuJoCo picks its OpenGL backend when it is first imported, and the camera
# renders offscreen, so this has to come before the imports below.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import hashlib
import json
import multiprocessing
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from robust_manipulation.config import StackConfig, decided_stack
from robust_manipulation.evaluation.segment_score import SegmentScore
from robust_manipulation.evaluation.stats import wilson_interval
from robust_manipulation.pipeline import run_trial
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.sim.scene import TARGET_SETS, sample_scene_spec


def _with_map(**changes):
    return lambda config: replace(config, map=replace(config.map, **changes))


def _with_planner(**changes):
    return lambda config: replace(config, planner=replace(config.planner, **changes))


def _with_grasp(**changes):
    return lambda config: replace(config, grasp=replace(config.grasp, **changes))


def _with_approach(**changes):
    return lambda config: replace(config, approach=replace(config.approach, **changes))


def _with_camera(**changes):
    return lambda config: replace(config, camera=replace(config.camera, **changes))


# How far a real cell may be from the simulated one (ImperfectionConfig). All four
# sizes are judgment calls. Encoders half to one milliradian off are about a
# millimeter at the hand, which assumes a calibrated arm. A depth scale off by a few
# tenths of a percent is 2 to 5 mm at 1 m; a real D400 may be worse.
ENCODER_ERROR = {"encoder_offset": (0.0005, 0.001)}
MODEL_MISMATCH = {"hull_scale_error": (0.01, 0.02), "hull_offset": (0.001, 0.002)}
TABLE_ERROR = {"table_height_error": (0.002, 0.003), "table_tilt_degrees": 0.2}
DEPTH_BIAS = {"depth_scale_error": (0.002, 0.005)}
REALISTIC = ENCODER_ERROR | MODEL_MISMATCH | TABLE_ERROR | DEPTH_BIAS


def _with_imperfections(imperfections: dict, self_calibrate: bool):
    def change(config):
        config = replace(config, imperfections=replace(config.imperfections, **imperfections))
        return replace(config, camera=replace(config.camera, self_calibrate=self_calibrate))

    return change


# A second camera on a post at the robot's right, looking across the table at
# what the first camera looks at. It sees into the shadows behind objects, and it
# is out of the arm's way: 1.1 m to the side, past the table's edge at 0.6 m.
SECOND_VIEW = ((0.55, -1.10, 0.80), (0.50, 0.0, 0.0))

# Named changes to the default configuration: D2's policy, D1's threshold sweep,
# D3's samplers, the second view D2 asks for, camera self-calibration, the grasp
# module's baselines, regrasping and the robot filter from the joint state.
VARIANTS = {
    "default": lambda config: config,
    "unknown-free": _with_map(unknown_policy="free"),
    "unknown-occupied-no-rules": _with_map(robot_filter=False, cell_model=False, grasp_exception=False),
    "threshold-0.3": _with_map(occupancy_threshold=0.3),
    "threshold-0.7": _with_map(occupancy_threshold=0.7),
    "sampler-cell": _with_planner(sampler="cell"),
    "sampler-halton": _with_planner(sampler="halton"),
    "two-views": _with_camera(extra_views=(SECOND_VIEW,)),
    "self-calibrated": _with_camera(self_calibrate=True),
    "two-views-self-calibrated": _with_camera(extra_views=(SECOND_VIEW,), self_calibrate=True),
    "fingers-in-unknown": _with_map(fingers_enter_unknown=True),
    "grasp-centroid": _with_grasp(strategy="centroid"),
    "grasp-unranked": _with_grasp(strategy="unranked"),
    "regrasp": lambda config: replace(config, regrasp=replace(config.regrasp, max_attempts=3)),
    "default-realistic": _with_imperfections(REALISTIC, self_calibrate=False),
    "self-calibrated-realistic": _with_imperfections(REALISTIC, self_calibrate=True),
    "default-encoder-error": _with_imperfections(ENCODER_ERROR, self_calibrate=False),
    "default-table-error": _with_imperfections(TABLE_ERROR, self_calibrate=False),
    "default-depth-bias": _with_imperfections(DEPTH_BIAS, self_calibrate=False),
    "self-calibrated-encoder-error": _with_imperfections(ENCODER_ERROR, self_calibrate=True),
    "self-calibrated-model-mismatch": _with_imperfections(MODEL_MISMATCH, self_calibrate=True),
    "self-calibrated-table-error": _with_imperfections(TABLE_ERROR, self_calibrate=True),
    "self-calibrated-depth-bias": _with_imperfections(DEPTH_BIAS, self_calibrate=True),
    # D2's robot filter from the joint state, in place of the segmentation image.
    "joint-state-filter": _with_camera(joint_state_filter=True),
    "joint-state-filter-realistic": lambda config: _with_camera(joint_state_filter=True)(
        _with_imperfections(REALISTIC, self_calibrate=False)(config)
    ),
}

# Self-calibration weighed against the expected calibration error, without and
# with the imperfections.
_robust_calibration = _with_camera(self_calibrate=True, self_calibration_prior=True)
VARIANTS |= {
    "self-calibrated-robust": _robust_calibration,
    "self-calibrated-robust-realistic": lambda config: _robust_calibration(
        _with_imperfections(REALISTIC, self_calibrate=True)(config)
    ),
}


# The target found from geometry and a rough hint, in place of the simulator's labels.
def _geometric_segmentation(config):
    return replace(config, segmentation=replace(config.segmentation, geometric=True))


VARIANTS |= {
    "geometric-segmentation": _geometric_segmentation,
    "geometric-segmentation-realistic": lambda config: _geometric_segmentation(
        _with_imperfections(REALISTIC, self_calibrate=False)(config)
    ),
}

# The joint-state filter and the weighted fit together, so that no step reads the
# segmentation image to find the robot:
# the fit is to the pixels the joint-state filter removed at the believed pose.
_filtered_calibration = _with_camera(
    self_calibrate=True, self_calibration_prior=True, joint_state_filter=True
)
VARIANTS |= {
    "joint-state-filter-self-calibrated-robust": _filtered_calibration,
    "joint-state-filter-self-calibrated-robust-realistic": lambda config: _filtered_calibration(
        _with_imperfections(REALISTIC, self_calibrate=True)(config)
    ),
}


# Geometric segmentation with the table's plane fitted to the cloud, and with the
# camera self-calibrated first.
def _plane_segmentation(config):
    config = _geometric_segmentation(config)
    return replace(config, segmentation=replace(config.segmentation, fit_table_plane=True))


VARIANTS |= {
    "geometric-segmentation-plane": _plane_segmentation,
    "geometric-segmentation-plane-realistic": lambda config: _plane_segmentation(
        VARIANTS["default-realistic"](config)
    ),
    "geometric-segmentation-self-calibrated": lambda config: VARIANTS["self-calibrated"](
        _geometric_segmentation(config)
    ),
    # The closest to a real cell: its imperfections, the weighted self-calibration and the
    # target found from geometry. Self-calibration still finds the robot from labels.
    "geometric-segmentation-plane-robust-realistic": lambda config: _plane_segmentation(
        VARIANTS["self-calibrated-robust-realistic"](config)
    ),
}

# The hand pressing with a force the real Franka Hand is rated for, instead of the
# actuator spring's. 35 N per finger lies in the manual's 30 to 70 N and is half of
# 70 N, so it is in range whether that figure counts one finger or both.
def _grip_force_35(config):
    return replace(config, gripper=replace(config.gripper, grip_force=35.0))


VARIANTS |= {"grip-force-35": _grip_force_35}


# No step of the stack reads the simulator's segmentation image: the robot's pixels come
# from the joint-state filter, the table's and the target's points from planes fitted to
# the cloud. Labels only score the target's segment afterwards. Still taken from the
# simulator in place of a person or a sensor: the target hint (the target's true center of
# mass moved 2 cm, for a click or a detector's box), finger contact forces (for the
# arm's torque sensing), and the encoder and finger width readings.
def _no_labels_realistic(config):
    config = VARIANTS["joint-state-filter-self-calibrated-robust-realistic"](config)
    return _with_camera(table_from_geometry=True)(_plane_segmentation(config))


VARIANTS |= {
    "no-labels-realistic": _no_labels_realistic,
    "no-labels-grip-force-35-realistic": lambda config: _grip_force_35(_no_labels_realistic(config)),
}

# Grasps proposed on the target's points completed by mirror symmetry, alone and
# with the held grip force.
_symmetry_completion = _with_grasp(symmetry_completion=True)
VARIANTS |= {
    "symmetry-completion": _symmetry_completion,
    "symmetry-completion-grip-force-35": lambda config: _symmetry_completion(_grip_force_35(config)),
}

# The decided stack (config.decided_stack), in a perfect cell and in one with the
# imperfections. Its fingers-in-unknown loosening was chosen on seeds 200 to 239, where
# these names held the stack before the loosening (now no-labels-grip-force-35-realistic)
# and the stack with it (now decided-realistic, kept under its old name too).
_realistic = _with_imperfections(REALISTIC, self_calibrate=True)
VARIANTS |= {
    "decided": decided_stack,
    "decided-realistic": lambda config: decided_stack(_realistic(config)),
    "decided-fingers-in-unknown": decided_stack,
    "decided-fingers-in-unknown-realistic": lambda config: decided_stack(_realistic(config)),
}

# The decided stack with up to three grasp attempts, to weigh regrasping inside it.
_regrasp = VARIANTS["regrasp"]
VARIANTS |= {
    "decided-regrasp": lambda config: _regrasp(decided_stack(config)),
    "decided-regrasp-realistic": lambda config: _regrasp(VARIANTS["decided-realistic"](config)),
}


# The decided stack with the fingers checked against the table's plane, so that grasps
# low enough for thin objects pass.
VARIANTS |= {
    "decided-low-grasps-realistic": lambda config: _with_map(fingers_to_table_plane=True)(
        VARIANTS["decided-realistic"](config)
    ),
}


# The decided stack that still tries, as a last resort, a grasp whose padded width
# leaves the open fingers less than their spare room.
VARIANTS |= {
    "decided-stroke-padding-realistic": lambda config: _with_grasp(padding_may_use_margin=True)(
        VARIANTS["decided-realistic"](config)
    ),
}


# The decided stack that gives up a grasp it cannot finish without pressing on the object.
VARIANTS |= {
    "decided-approach-stop-realistic": lambda config: _with_approach(give_up_when_pressing=True)(
        VARIANTS["decided-realistic"](config)
    ),
}


def _with_grip_force(force: float | None):
    """A held force per finger in newtons, or None for the hand's own spring."""
    return lambda config: replace(config, gripper=replace(config.gripper, grip_force=force))


# The decided stack with each grip force of the grip study, because the 35 N chosen on
# the development targets lost light, round targets it had not seen. The study chose
# 15 N, which the decided stack now holds.
VARIANTS |= {
    "decided-spring-realistic": lambda config: _with_grip_force(None)(VARIANTS["decided-realistic"](config)),
    "decided-grip-force-15-realistic": lambda config: _with_grip_force(15.0)(
        VARIANTS["decided-realistic"](config)
    ),
}


def _scaled_imperfections(imperfections: dict, factor: float) -> dict:
    """The cell made `factor` times worse, while what the stack believes about it stays put.

    Every size is multiplied, and so is the true camera pose error.
    """

    def scaled(size):
        if isinstance(size, tuple):
            return tuple(factor * bound for bound in size)
        return factor * size

    worse = {name: scaled(size) for name, size in imperfections.items()}
    return worse | {"extrinsic_error_scale": factor}


def _decided_in_cell(imperfections: dict):
    realistic = _with_imperfections(imperfections, self_calibrate=True)
    return lambda config: decided_stack(realistic(config))


# The two "-realistic" stacks in a cell two and three times worse, for the robustness curve.
for factor in (2, 3):
    worse_cell = _scaled_imperfections(REALISTIC, factor)
    VARIANTS |= {
        f"default-realistic-{factor}x": _with_imperfections(worse_cell, self_calibrate=False),
        f"decided-realistic-{factor}x": _decided_in_cell(worse_cell),
    }

# The low grasps let the fingers within 5 mm of the table, which a cell twice as bad can
# exceed in table height alone, so they are also run there. And with each grip force,
# since a lower grasp may need a different one.
_low_grasps = _with_map(fingers_to_table_plane=True)
VARIANTS |= {
    "decided-low-grasps-realistic-2x": lambda config: _low_grasps(VARIANTS["decided-realistic-2x"](config)),
    "decided-low-grasps-spring-realistic": lambda config: _with_grip_force(None)(
        VARIANTS["decided-low-grasps-realistic"](config)
    ),
    "decided-low-grasps-grip-force-15-realistic": lambda config: _with_grip_force(15.0)(
        VARIANTS["decided-low-grasps-realistic"](config)
    ),
}

# The decided stack that accepts larger camera corrections, in the realistic cell and in
# the worse ones, where the default limits drop corrections.
_wide_limits = _with_camera(self_calibration_wide_limits=True)
VARIANTS |= {
    f"decided-wide-calibration-realistic{cell}": lambda config, cell=cell: _wide_limits(
        VARIANTS[f"decided-realistic{cell}"](config)
    )
    for cell in ("", "-2x", "-3x")
}

# Until the grip study (commit 681a4db) the decided stack held 35 N per finger, so these
# names meant 35 N in every record taken at a commit before it. Each has a twin ending
# in "-grip-force-35" that still does, so that those records replay.
_DECIDED_BEFORE_THE_GRIP_STUDY = (
    "decided",
    "decided-realistic",
    "decided-fingers-in-unknown",
    "decided-fingers-in-unknown-realistic",
    "decided-regrasp",
    "decided-regrasp-realistic",
    "decided-low-grasps-realistic",
    "decided-realistic-2x",
    "decided-realistic-3x",
    "decided-low-grasps-realistic-2x",
    "decided-stroke-padding-realistic",
)


def _at_35_newtons(build):
    return lambda config: _grip_force_35(build(config))


VARIANTS |= {f"{name}-grip-force-35": _at_35_newtons(VARIANTS[name]) for name in _DECIDED_BEFORE_THE_GRIP_STUDY}

# The default and the decided stacks in a simulator whose loaded contacts do not creep
# (PhysicsConfig.noslip_iterations), to weigh drops that the soft friction causes, and
# the decided stack there with each force of the grip study.
NOSLIP_ITERATIONS = 10


def _without_creep(variant: str):
    def change(config):
        config = VARIANTS[variant](config)
        return replace(config, physics=replace(config.physics, noslip_iterations=NOSLIP_ITERATIONS))

    return change


VARIANTS |= {
    f"{name}-noslip-realistic": _without_creep(f"{name}-realistic")
    for name in ("default", "decided", "decided-spring", "decided-grip-force-15", "decided-low-grasps")
}
VARIANTS["decided-grip-force-35-noslip-realistic"] = lambda config: _grip_force_35(
    VARIANTS["decided-noslip-realistic"](config)
)


# Keyword arguments to sample_scene_spec. Hidden scenes put an object behind a
# taller one; beside scenes also stand the target next to it, where D2 matters.
SCENE_TYPES = {
    "open": {"hidden_obstacle": False},
    "hidden": {"hidden_obstacle": True},
    "beside": {"hidden_obstacle": True, "target_beside_hidden": True},
}


@dataclass(frozen=True)
class Job:
    variant: str
    scene_type: str
    seed: int
    run_oracle: bool
    object_set: str = "development"  # a key of scene.TARGET_SETS


_robot: PandaModel | None = None


def _robot_model() -> PandaModel:
    """One robot model per process: fitting its spheres takes a couple of seconds."""
    global _robot
    if _robot is None:
        _robot = PandaModel()
    return _robot


def run_job(job: Job) -> dict:
    """One trial as a JSON-ready record. Errors are recorded, not raised, so one
    bad scene does not end an overnight run."""
    record = {
        "variant": job.variant,
        "scene_type": job.scene_type,
        "seed": job.seed,
        "object_set": job.object_set,
    }
    started = time.perf_counter()
    try:
        config = VARIANTS[job.variant](StackConfig())
        record["config_digest"] = config_digest(config)
        spec = sample_scene_spec(
            np.random.default_rng(job.seed),
            config,
            object_set=job.object_set,
            **SCENE_TYPES[job.scene_type],
        )
        record["target"] = spec.target
        # A separate stream for noise and sampling, so variants share each scene exactly.
        trial_rng = np.random.default_rng([job.seed, 1])
        result = run_trial(spec, config, _robot_model(), trial_rng, run_oracle=job.run_oracle)
        record |= {
            "outcome": result.outcome,
            "collided": result.collided,
            "grasp_succeeded": result.grasp_succeeded,
            "false_free": result.false_free,
            "false_blocked": result.false_blocked,
            "candidates": result.candidates,
            "reachable": result.reachable,
            "clamp_min_share": result.clamp_min_share,
            "clamp_max_share": result.clamp_max_share,
            "freed_voxels": result.freed_voxels,
            "needed_grasp_exception": result.needed_grasp_exception,
            "blocked_by_unknown": result.blocked_by_unknown,
            "touched_target_before_close": result.touched_target_before_close,
            "approach_corrections": result.approach_corrections,
            "attempts": result.attempts,
            "success_attempt": result.success_attempt,
            "grasp_attempts": result.grasp_attempts,
            "retry_stopped_by": result.retry_stopped_by,
            "collision_checks": sum(s.get("collision_checks", 0) for s in result.plan_stats),
            "plan_stats": result.plan_stats,
            "timings": result.timings,
        } | _segment_fields(result.segment_score)
    except Exception:
        record |= {"outcome": "error", "error": traceback.format_exc()}
    record["seconds"] = time.perf_counter() - started
    return record


def _segment_fields(score: SegmentScore | None) -> dict:
    """The record's segmentation columns, all None when the labels segmented the target."""
    if score is None:
        return {f"segment_{field.name}": None for field in fields(SegmentScore)}
    return {f"segment_{name}": value for name, value in asdict(score).items()}


def run_jobs(jobs: list[Job], out_path: Path, workers: int) -> list[dict]:
    """Run the jobs, appending each record to out_path as it finishes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with out_path.open("a") as out:
        for done, record in enumerate(_results(jobs, workers), start=1):
            out.write(json.dumps(record, default=_json_default) + "\n")
            out.flush()
            records.append(record)
            print(
                f"[{done}/{len(jobs)}] {record['variant']} {record['scene_type']} "
                f"seed {record['seed']}: {record['outcome']} ({record['seconds']:.1f} s)",
                flush=True,
            )
    return records


def _results(jobs: list[Job], workers: int):
    if workers <= 1:
        yield from map(run_job, jobs)
        return
    # Spawned workers start clean, without a copy of the parent's MuJoCo or GL state.
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        yield from pool.imap_unordered(run_job, jobs)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def summarize(records: list[dict]) -> list[dict]:
    """One row per (variant, scene type) with D1's and D2's rates."""
    groups = defaultdict(list)
    for record in records:
        groups[(record["variant"], record["scene_type"])].append(record)

    rows = []
    for (variant, scene_type), group in sorted(groups.items()):
        trials = len(group)
        successes = sum(r["outcome"] == "success" for r in group)
        oracle_runs = _measured(group, "false_blocked")
        unknown_checks = _measured(group, "blocked_by_unknown")
        executed = _measured(group, "touched_target_before_close")
        rows.append(
            {
                "variant": variant,
                "scene_type": scene_type,
                "trials": trials,
                "success": successes,
                "success_interval": wilson_interval(successes, trials),
                "collisions": sum(bool(r.get("collided")) for r in group),
                "false_free": sum(bool(r.get("false_free")) for r in group),
                "false_blocked": sum(r["false_blocked"] for r in oracle_runs),
                "oracle_runs": len(oracle_runs),
                "median_clamp_min_share": _median_of(group, "clamp_min_share"),
                "median_clamp_max_share": _median_of(group, "clamp_max_share"),
                "blocked_by_unknown": sum(r["blocked_by_unknown"] for r in unknown_checks),
                "unknown_checks": len(unknown_checks),
                "early_touches": sum(r["touched_target_before_close"] for r in executed),
                "executed": len(executed),
                "outcomes": dict(Counter(r["outcome"] for r in group)),
                "median_seconds": float(np.median([r["seconds"] for r in group])),
            }
        )
    return rows


def _measured(records: list[dict], key: str) -> list[dict]:
    """The records that have a value for key: not every trial gets every measurement."""
    return [r for r in records if r.get(key) is not None]


def _median_of(records: list[dict], key: str) -> float | None:
    values = [r[key] for r in _measured(records, key)]
    return float(np.median(values)) if values else None


def _percent(share: float | None) -> str:
    return "-" if share is None else f"{share:.0%}"


def format_summary(rows: list[dict]) -> str:
    columns = [
        "variant", "scenes", "n", "success", "95% interval",
        "collided", "false-free", "false-blocked", "unknown-blocked", "early touch",
        "at min", "at max", "median s", "outcomes",
    ]
    table = [columns]
    for row in rows:
        low, high = row["success_interval"]
        table.append(
            [
                row["variant"],
                row["scene_type"],
                str(row["trials"]),
                f"{row['success'] / row['trials']:.0%}",
                f"{low:.0%} to {high:.0%}",
                str(row["collisions"]),
                str(row["false_free"]),
                f"{row['false_blocked']} of {row['oracle_runs']}",
                f"{row['blocked_by_unknown']} of {row['unknown_checks']}",
                f"{row['early_touches']} of {row['executed']}",
                _percent(row["median_clamp_min_share"]),
                _percent(row["median_clamp_max_share"]),
                f"{row['median_seconds']:.1f}",
                ", ".join(f"{name} {count}" for name, count in sorted(row["outcomes"].items())),
            ]
        )
    widths = [max(len(line[column]) for line in table) for column in range(len(columns))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=["default"], choices=sorted(VARIANTS))
    parser.add_argument("--scene-types", nargs="+", default=["open", "hidden", "beside"], choices=sorted(SCENE_TYPES))
    parser.add_argument(
        "--object-set",
        default="development",
        choices=sorted(TARGET_SETS),
        help="the objects targets are drawn from",
    )
    parser.add_argument("--trials", type=int, default=20, help="seeds per variant and scene type")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    parser.add_argument("--no-oracle", action="store_true", help="skip the false-blocked oracle")
    parser.add_argument("--out", type=Path, help="JSON-lines output (default: results/eval-<time>.jsonl)")
    parser.add_argument("--summarize", type=Path, help="only summarize an existing JSON-lines file")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip the trials --out already holds, to finish a run that was cut off",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.summarize:
        print(format_summary(summarize(_read_records(args.summarize))))
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_path = args.out or Path("results") / f"eval-{stamp}.jsonl"
    jobs = [
        Job(variant, scene_type, seed, run_oracle=not args.no_oracle, object_set=args.object_set)
        for variant in args.variants
        for scene_type in args.scene_types
        for seed in range(args.first_seed, args.first_seed + args.trials)
    ]
    if args.resume:
        jobs = _jobs_still_to_run(jobs, out_path)
    print(f"{len(jobs)} trials, writing {out_path}", flush=True)
    records = run_jobs(jobs, out_path, args.workers)
    if args.resume:
        records = _read_records(out_path)  # the summary covers the earlier trials too
    print()
    print(format_summary(summarize(records)))


def config_digest(config: StackConfig) -> str:
    """A short fingerprint of a configuration. A variant's name can change meaning
    between commits, as the decided stack's did, and the digest tells the two apart."""
    return hashlib.sha256(repr(config).encode()).hexdigest()[:16]


def _trial_key(job: Job) -> tuple:
    return (job.variant, job.scene_type, job.seed, job.object_set)


def _read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _recorded_trials(path: Path) -> dict[tuple, str | None]:
    """The trials a results file already holds, each with the digest of the
    configuration it ran (None in records written before digests were). Records
    written before object sets existed were all drawn from the development set."""
    if not path.exists():
        return {}
    return {
        (r["variant"], r["scene_type"], r["seed"], r.get("object_set", "development")): r.get("config_digest")
        for r in _read_records(path)
    }


def _jobs_still_to_run(jobs: list[Job], path: Path) -> list[Job]:
    """The jobs the results file does not hold yet.

    Stops instead if the file holds one of these trials under a configuration other
    than the one its variant names now, or under an unknown one, because finishing
    the run would then mix two stacks under one name.
    """
    recorded = _recorded_trials(path)
    current = {variant: config_digest(VARIANTS[variant](StackConfig())) for variant in {job.variant for job in jobs}}
    mismatched = [
        key for job in jobs if (key := _trial_key(job)) in recorded and recorded[key] != current[job.variant]
    ]
    if mismatched:
        raise SystemExit(
            f"{path} holds {len(mismatched)} of these trials under another or an unrecorded "
            f"configuration, for example {mismatched[0]}. Resume from the commit that started "
            "the run, or write to a new file."
        )
    return [job for job in jobs if _trial_key(job) not in recorded]


if __name__ == "__main__":
    main()
