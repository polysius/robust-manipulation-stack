"""The sampler study that D3's decision rule calls for.

    python -m robust_manipulation.evaluation.sampler_study --seeds 50 --workers 2
    python -m robust_manipulation.evaluation.sampler_study --summarize results/samplers.jsonl

Each (scene type, seed) is sensed and mapped once. Every sampler, with and without
the end-biased samples, then builds its own roadmap and answers the same two
queries: start to pre-grasp ("transit") and post-lift to drop-off ("transfer").
The grasp is chosen before any planning, so all comparisons are between runs of
the same problem.

A run is one seed's two queries. Its collision checks are those spent from an empty
roadmap until both queries have a first solution: the roadmap build plus each
query, where a failed query counts at the budget. Shortcutting is switched off,
because it spends checks after the first solution. The tables and the rule are
also printed for the query checks alone, without the build.
"""

from __future__ import annotations

import os

# MuJoCo picks its OpenGL backend when it is first imported, and the camera
# renders offscreen, so this has to come before the imports below.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import multiprocessing
import traceback
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from robust_manipulation.config import StackConfig
from robust_manipulation.evaluation.stats import (
    bootstrap_interval,
    iqr_ratio,
    median_difference,
    wilson_interval,
)
from robust_manipulation.grasping.filtering import reachable_grasps
from robust_manipulation.grasping.pca_grasps import generate_candidates
from robust_manipulation.grasping.scoring import rank_candidates

# The study plans against the same map checks as a trial, so it builds them with
# the pipeline's own helpers.
from robust_manipulation.pipeline import (
    DROP_OFF,
    LIFT_HEIGHT,
    MAX_PLANNED_GRASPS,
    _grid_checker,
    _map_setup,
    build_grids,
    grasp_config_for,
    sense,
)
from robust_manipulation.planning.prm import CountingChecker, LazyPRM
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.planning.samplers import make_sampler, scale_to_limits
from robust_manipulation.sim.scene import build_scene, sample_scene_spec

BASELINE_SAMPLER = "uniform"
SAMPLERS = (BASELINE_SAMPLER, "cell", "halton")
DEFAULT_END_BIAS = 0.25
END_BIAS_SHARES = (DEFAULT_END_BIAS, 0.0)
SCENE_TYPES = {
    "open": {"hidden_obstacle": False},
    "hidden": {"hidden_obstacle": True},
    "narrow": {"hidden_obstacle": False, "narrow_reach": True},
    "post": {"hidden_obstacle": False, "blocking_post": True},
}
QUERIES = ("transit", "transfer")
# Collision-free points used to look for the largest empty gap between roadmap nodes.
GAP_PROBES = 5000
# The rule: an improvement on this many scene types replaces uniform. D3 set the
# rule before any data over its three scene types, so only those count. The post
# scene came later, once the straight edge turned out to solve almost every query
# in the others; it is reported beside them but cannot decide the verdict.
SCENE_TYPES_NEEDED = 2
RULE_SCENE_TYPES = ("open", "hidden", "narrow")
# Budgets count collision checks (D3). The time limit is moved out of the way, so a
# loaded machine cannot change which queries fail.
UNREACHED_TIME_BUDGET = 3600.0


class FirstSolutionPRM(LazyPRM):
    """A LazyPRM that returns its first solution as found, so checks stop counting there."""

    def _shortcut(self, path, checker, budget):
        return path


# Running


@dataclass(frozen=True)
class Job:
    scene_type: str
    seed: int


@dataclass
class Problem:
    """The two planning queries of one sensed scene, the same for every sampler."""

    queries: dict[str, tuple[np.ndarray, np.ndarray, CountingChecker]]  # (start, goal, checker)
    probes: np.ndarray  # (GAP_PROBES, 7) collision-free under the transit checker


@lru_cache(maxsize=1)
def _robot_model() -> PandaModel:
    """One robot model per process: fitting its spheres takes a couple of seconds."""
    return PandaModel()


def prepare_problem(job: Job, config: StackConfig, robot: PandaModel) -> Problem | str:
    """Sense, map and pick the grasp as a trial does. Returns why if there is nothing to plan."""
    spec = sample_scene_spec(
        np.random.default_rng(job.seed), config, **SCENE_TYPES[job.scene_type]
    )
    rng = np.random.default_rng([job.seed, 1])
    scene = build_scene(spec, config)
    perception = sense(scene, config, rng)
    if len(perception.target_points) == 0:
        return "no_target"

    q_start = perception.frames[-1].arm_qpos
    grids = build_grids(perception, config, robot, q_start)
    transit = _grid_checker(robot, grids.transit, config, "transit")
    approach = _grid_checker(robot, grids.approach, config, "approach")

    grasp_config = grasp_config_for(robot, config)
    candidates = generate_candidates(
        perception.target_points, grasp_config, perception.camera_positions
    )
    ranked = rank_candidates(candidates, perception.target_points, rng, config=grasp_config)
    reachable = reachable_grasps(
        ranked, robot, transit, approach, q_start, limit=MAX_PLANNED_GRASPS
    )
    if not reachable:
        return "no_reachable_grasp"

    setup = _map_setup(robot, config, grids, perception, transit, approach)
    for index, (candidate, q_pregrasp, q_grasp) in enumerate(reachable):
        if not approach.is_edge_valid(q_pregrasp, q_grasp):
            continue
        lift_position = candidate.position + [0.0, 0.0, LIFT_HEIGHT]
        q_lift = robot.solve_ik(lift_position, candidate.rotation, q_grasp)
        if q_lift is None or not approach.is_edge_valid(q_grasp, q_lift):
            continue
        queries = {
            "transit": (q_start, q_pregrasp, transit),
            "transfer": (q_lift, DROP_OFF, setup.transfer_for(index, q_grasp)),
        }
        probe_rng = np.random.default_rng([job.seed, 3])
        probes = collision_free_points(transit, robot.joint_limits, probe_rng, GAP_PROBES)
        return Problem(queries, probes)
    return "no_clear_approach_and_lift"


def collision_free_points(
    checker: CountingChecker, limits: np.ndarray, rng: np.random.Generator, count: int
) -> np.ndarray:
    """Uniform random configurations that pass the check."""
    points = []
    while len(points) < count:
        q = scale_to_limits(rng.random(len(limits)), limits)
        if checker.is_valid(q):
            points.append(q)
    return np.array(points)


def empty_gap(planner: LazyPRM, probes: np.ndarray) -> float:
    """The largest distance from a collision-free probe to its nearest roadmap node.

    This estimates the dispersion of the samples (reframe term 8), in joint space
    scaled by the limits. Probes inside obstacles are left out, since no sampler
    can put a node there.
    """
    distances, _ = cKDTree(planner.scale(planner.nodes)).query(planner.scale(probes))
    return float(distances.max())


def run_variant(
    job: Job, problem: Problem, config: StackConfig, robot: PandaModel, sampler: str, share: float
) -> list[dict]:
    """Build a fresh roadmap for one sampler and answer both queries: one record per query."""
    planner_config = replace(
        config.planner,
        sampler=sampler,
        end_bias_share=share,
        time_budget=UNREACHED_TIME_BUDGET,
        seed=job.seed,  # the end-biased samples, which are then the same for every sampler
    )
    rng = np.random.default_rng([job.seed, 2])
    planner = FirstSolutionPRM(
        robot.joint_limits,
        make_sampler(sampler, robot.joint_limits, rng, planner_config),
        planner_config,
    )
    build = planner.build(problem.queries["transit"][2])
    gap = empty_gap(planner, problem.probes)

    records = []
    for query, (start, goal, checker) in problem.queries.items():
        result = planner.query(start, goal, checker)
        stats = result.stats
        records.append(
            {
                "scene_type": job.scene_type,
                "seed": job.seed,
                "sampler": sampler,
                "end_bias_share": share,
                "query": query,
                "solved": result.solved,
                "reason": stats["reason"],
                "collision_checks": stats["collision_checks"],
                "budget": planner_config.max_collision_checks,
                "seconds": stats["time"],
                "build_checks": build["collision_checks"],
                "build_seconds": build["time"],
                "roadmap_nodes": stats["valid_nodes"] + stats["end_bias_nodes"],
                "straight_line": result.solved and len(result.path) == 2,
                "empty_gap": gap,
            }
        )
    return records


def run_job(job: Job) -> list[dict]:
    """All samplers on one scene. Errors are recorded, not raised, so one bad scene
    does not end the study."""
    try:
        config = StackConfig()
        robot = _robot_model()
        problem = prepare_problem(job, config, robot)
        if isinstance(problem, str):
            return [{"scene_type": job.scene_type, "seed": job.seed, "setup_failure": problem}]
        return [
            record
            for sampler in SAMPLERS
            for share in END_BIAS_SHARES
            for record in run_variant(job, problem, config, robot, sampler, share)
        ]
    except Exception:
        return [
            {
                "scene_type": job.scene_type,
                "seed": job.seed,
                "setup_failure": "error",
                "error": traceback.format_exc(),
            }
        ]


def run_jobs(jobs: list[Job], out_path: Path, workers: int) -> list[dict]:
    """Run the jobs, appending each job's records to out_path as it finishes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with out_path.open("a") as out:
        for done, job_records in enumerate(_results(jobs, workers), start=1):
            for record in job_records:
                out.write(json.dumps(record) + "\n")
            out.flush()
            records += job_records
            first = job_records[0]
            status = first.get("setup_failure") or (
                f"{sum(r['solved'] for r in job_records)}/{len(job_records)} queries solved"
            )
            print(
                f"[{done}/{len(jobs)}] {first['scene_type']} seed {first['seed']}: {status}",
                flush=True,
            )
    return records


def _results(jobs: list[Job], workers: int) -> Iterator[list[dict]]:
    if workers <= 1:
        yield from map(run_job, jobs)
        return
    # Spawned workers start clean, without a copy of the parent's MuJoCo or GL state.
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        yield from pool.imap_unordered(run_job, jobs)


# The decision rule


@dataclass
class Run:
    """One seed of one sampler: both queries."""

    solved: bool
    checks: int  # to the first solution of both queries, failed queries at the budget
    seconds: float


def pick_runs(records: list[dict], include_build: bool = True) -> dict[tuple, list[Run]]:
    """Runs per (scene type, sampler, end-bias share), one for each seed."""
    queries = defaultdict(list)
    for record in records:
        if "setup_failure" not in record:
            key = (record["scene_type"], record["sampler"], record["end_bias_share"])
            queries[key, record["seed"]].append(record)

    runs = defaultdict(list)
    for (key, _seed), group in sorted(queries.items()):
        checks = sum(r["collision_checks"] if r["solved"] else r["budget"] for r in group)
        seconds = sum(r["seconds"] for r in group)
        if include_build:
            # Both queries share the one roadmap, so its build counts once.
            checks += group[0]["build_checks"]
            seconds += group[0]["build_seconds"]
        runs[key].append(Run(all(r["solved"] for r in group), checks, seconds))
    return dict(runs)


@dataclass
class Comparison:
    """One side against a baseline on one scene type."""

    median_difference: tuple[float, float]  # interval of median(other) - median(baseline)
    iqr_ratio: tuple[float, float]  # interval of IQR(other) / IQR(baseline)
    success_only: bool  # too many failures for the checks to mean anything
    improves: bool
    success_worse: bool


def compare(baseline: list[Run], other: list[Run], rng: np.random.Generator) -> Comparison:
    """D3's rule on one scene type: does `other` improve on `baseline`?"""
    baseline_checks = np.array([run.checks for run in baseline])
    other_checks = np.array([run.checks for run in other])
    median_interval = bootstrap_interval(other_checks, baseline_checks, median_difference, rng)
    ratio_interval = bootstrap_interval(other_checks, baseline_checks, iqr_ratio, rng)

    baseline_successes = sum(run.solved for run in baseline)
    other_successes = sum(run.solved for run in other)
    success_only = _mostly_failed(baseline) or _mostly_failed(other)
    if success_only:
        baseline_high = wilson_interval(baseline_successes, len(baseline))[1]
        improves = wilson_interval(other_successes, len(other))[0] > baseline_high
    else:
        # Negative differences and ratios below one mean fewer checks and less spread.
        improves = median_interval[1] < 0 or ratio_interval[1] < 1

    success_worse = other_successes / len(other) < baseline_successes / len(baseline)
    return Comparison(median_interval, ratio_interval, success_only, improves, success_worse)


def _mostly_failed(runs: list[Run]) -> bool:
    return sum(not run.solved for run in runs) > len(runs) / 2


def replaces_baseline(comparisons: list[Comparison]) -> bool:
    """An improvement on enough scene types, and a worse success rate on none."""
    improved = sum(c.improves for c in comparisons)
    return improved >= SCENE_TYPES_NEEDED and not any(c.success_worse for c in comparisons)


# Reporting


def format_report(records: list[dict]) -> str:
    sections = [_format_setup(records)]
    for include_build, title in (
        (True, "Collision checks from an empty roadmap (build and queries)"),
        (False, "Sensitivity: query collision checks only, without the roadmap build"),
    ):
        runs = pick_runs(records, include_build)
        sections.append(f"=== {title} ===")
        for share in END_BIAS_SHARES:
            sections.append(_format_samplers(records, runs, share))
        sections.append(_format_end_bias(runs))
    sections.append(_format_empty_gaps(records))
    return "\n\n".join(sections)


def _scene_types_in(records: list[dict]) -> list[str]:
    planned = {r["scene_type"] for r in records if "setup_failure" not in r}
    return [name for name in SCENE_TYPES if name in planned]


def _format_setup(records: list[dict]) -> str:
    lines = ["Seeds per scene type:"]
    for scene_type in SCENE_TYPES:
        planned = {r["seed"] for r in records if r["scene_type"] == scene_type and "query" in r}
        failures = Counter(
            r["setup_failure"]
            for r in records
            if r["scene_type"] == scene_type and "setup_failure" in r
        )
        lines.append(f"  {scene_type}: {len(planned)} planned, setup failures {dict(failures)}")
    return "\n".join(lines)


def _format_samplers(records: list[dict], runs: dict, share: float) -> str:
    """One table per scene type, each sampler against uniform, then the verdict."""
    parts = []
    comparisons = defaultdict(list)  # per sampler, over the scene types
    for scene_type in _scene_types_in(records):
        baseline = runs[scene_type, BASELINE_SAMPLER, share]
        rows = [
            [
                "sampler", "n", "success", "95% interval", "median checks", "IQR", "median s",
                "transit", "transfer", "straight", "nodes", "median diff 95%", "IQR ratio 95%",
                "rule",
            ]
        ]  # fmt: skip
        for sampler in SAMPLERS:
            sampler_runs = runs[scene_type, sampler, share]
            group = _query_records(records, scene_type, sampler, share)
            if sampler == BASELINE_SAMPLER:
                against_uniform = ["", "", "baseline"]
            else:
                comparison = compare(baseline, sampler_runs, np.random.default_rng(0))
                if scene_type in RULE_SCENE_TYPES:
                    comparisons[sampler].append(comparison)
                against_uniform = [*_describe_intervals(comparison), _rule_text(comparison)]
            rows.append(
                [
                    sampler,
                    *_describe_runs(sampler_runs),
                    *_describe_queries(group),
                    *against_uniform,
                ]
            )
        note = "" if scene_type in RULE_SCENE_TYPES else " (exploratory, outside the rule)"
        parts.append(f"{scene_type}, end-bias share {share}{note}\n{_format_table(rows)}")

    if comparisons:
        winners = [name for name, found in comparisons.items() if replaces_baseline(found)]
        verdict = f"{', '.join(winners)} qualifies to replace uniform" if winners else "uniform stays"
    else:
        verdict = f"none, since no scene type the rule counts ({', '.join(RULE_SCENE_TYPES)}) is here"
    parts.append(f"Verdict at end-bias share {share}: {verdict}")
    return "\n\n".join(parts)


def _format_end_bias(runs: dict) -> str:
    """The ablation: the end-biased share against none, judged by the same rule."""
    rows = [
        [
            "scenes", "sampler", "success 0.25", "success 0.0", "median 0.25", "median 0.0",
            "median diff 95%", "IQR ratio 95%", "rule",
        ]
    ]  # fmt: skip
    comparisons = defaultdict(list)
    for scene_type, sampler, share in sorted(runs):
        if share != DEFAULT_END_BIAS:
            continue
        with_bias, without = runs[scene_type, sampler, share], runs[scene_type, sampler, 0.0]
        comparison = compare(without, with_bias, np.random.default_rng(0))
        if scene_type in RULE_SCENE_TYPES:
            comparisons[sampler].append(comparison)
        rows.append(
            [
                scene_type,
                sampler,
                f"{sum(r.solved for r in with_bias)}/{len(with_bias)}",
                f"{sum(r.solved for r in without)}/{len(without)}",
                f"{np.median([r.checks for r in with_bias]):.0f}",
                f"{np.median([r.checks for r in without]):.0f}",
                *_describe_intervals(comparison),
                _rule_text(comparison),
            ]
        )
    verdicts = ", ".join(
        f"{sampler}: {'yes' if replaces_baseline(found) else 'no'}"
        for sampler, found in comparisons.items()
    ) or "no scene type the rule counts is here"
    return (
        f"End-bias ablation, share {DEFAULT_END_BIAS} against 0.0\n{_format_table(rows)}\n"
        f"Does the share {DEFAULT_END_BIAS} beat 0.0 under the rule? {verdicts}"
    )


def _format_empty_gaps(records: list[dict]) -> str:
    rows = [["scenes", "sampler", "median largest gap", "IQR"]]
    for scene_type in _scene_types_in(records):
        for sampler in SAMPLERS:
            # The roadmap is the same whatever the share and the query: one value per seed.
            group = _query_records(records, scene_type, sampler, DEFAULT_END_BIAS)
            gaps = [r["empty_gap"] for r in group if r["query"] == QUERIES[0]]
            low, median, high = np.percentile(gaps, [25, 50, 75])
            rows.append([scene_type, sampler, f"{median:.3f}", f"{high - low:.3f}"])
    return f"Largest empty gap between collision-free samples\n{_format_table(rows)}"


def _describe_runs(runs: list[Run]) -> list[str]:
    """Count, success and its interval, median checks, their IQR and median seconds."""
    successes = sum(run.solved for run in runs)
    low, high = wilson_interval(successes, len(runs))
    quartile_low, median, quartile_high = np.percentile([r.checks for r in runs], [25, 50, 75])
    return [
        str(len(runs)),
        f"{successes / len(runs):.0%}",
        f"{low:.0%} to {high:.0%}",
        f"{median:.0f}",
        f"{quartile_high - quartile_low:.0f}",
        f"{np.median([run.seconds for run in runs]):.2f}",
    ]


def _query_records(records: list[dict], scene_type: str, sampler: str, share: float) -> list[dict]:
    return [
        r
        for r in records
        if r.get("sampler") == sampler
        and r["scene_type"] == scene_type
        and r["end_bias_share"] == share
    ]


def _describe_queries(group: list[dict]) -> list[str]:
    """Success per query, the share solved by the straight line, and nodes when solved."""
    by_query = [[r for r in group if r["query"] == query] for query in QUERIES]
    successes = [f"{sum(r['solved'] for r in part)}/{len(part)}" for part in by_query]
    straight = f"{sum(r['straight_line'] for r in group) / len(group):.0%}"
    nodes = [r["roadmap_nodes"] for r in group if r["solved"]]
    return [*successes, straight, f"{np.median(nodes):.0f}" if nodes else "-"]


def _describe_intervals(comparison: Comparison) -> list[str]:
    median_low, median_high = comparison.median_difference
    ratio_low, ratio_high = comparison.iqr_ratio
    return [f"{median_low:.0f} to {median_high:.0f}", f"{ratio_low:.2f} to {ratio_high:.2f}"]


def _rule_text(comparison: Comparison) -> str:
    text = "improves" if comparison.improves else "no improvement"
    if comparison.success_only:
        text += " (success only)"
    if comparison.success_worse:
        text += ", success worse"
    return text


def _format_table(rows: list[list[str]]) -> str:
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-types", nargs="+", default=list(SCENE_TYPES), choices=list(SCENE_TYPES))
    parser.add_argument("--seeds", type=int, default=50, help="seeds per scene type")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    parser.add_argument("--out", type=Path, help="JSON-lines output (default: results/samplers-<time>.jsonl)")
    parser.add_argument("--summarize", type=Path, help="only summarize an existing JSON-lines file")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.summarize:
        records = [json.loads(line) for line in args.summarize.read_text().splitlines() if line]
        print(format_report(records))
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_path = args.out or Path("results") / f"samplers-{stamp}.jsonl"
    jobs = [
        Job(scene_type, seed)
        for scene_type in args.scene_types
        for seed in range(args.first_seed, args.first_seed + args.seeds)
    ]
    print(f"{len(jobs)} scenes, writing {out_path}", flush=True)
    records = run_jobs(jobs, out_path, args.workers)
    print()
    print(format_report(records))


if __name__ == "__main__":
    main()
