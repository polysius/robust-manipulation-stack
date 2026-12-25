import numpy as np
import pytest

from robust_manipulation.config import PlannerConfig
from robust_manipulation.evaluation.sampler_study import (
    END_BIAS_SHARES,
    QUERIES,
    SAMPLERS,
    Comparison,
    Job,
    Run,
    compare,
    empty_gap,
    format_report,
    pick_runs,
    replaces_baseline,
    run_job,
)
from robust_manipulation.planning.prm import LazyPRM


def _runs(checks, solved=None):
    solved = solved or [True] * len(checks)
    return [Run(ok, int(value), 0.0) for ok, value in zip(solved, checks)]


def _noisy_checks(median, spread, seed, count=50):
    return np.random.default_rng(seed).normal(median, spread, count)


def test_fewer_checks_is_an_improvement():
    comparison = compare(
        _runs(_noisy_checks(5000, 300, seed=1)),
        _runs(_noisy_checks(4000, 300, seed=2)),
        np.random.default_rng(0),
    )

    assert comparison.improves and not comparison.success_worse
    assert comparison.median_difference[1] < 0


def test_a_tighter_spread_is_an_improvement():
    comparison = compare(
        _runs(_noisy_checks(5000, 1000, seed=1)),
        _runs(_noisy_checks(5000, 100, seed=2)),
        np.random.default_rng(0),
    )

    assert comparison.improves
    assert comparison.iqr_ratio[1] < 1


def test_the_same_distribution_is_no_improvement():
    comparison = compare(
        _runs(_noisy_checks(5000, 300, seed=1)),
        _runs(_noisy_checks(5000, 300, seed=2)),
        np.random.default_rng(0),
    )

    assert not comparison.improves


def test_mostly_failed_runs_are_compared_by_success_alone():
    # The other side needs far fewer checks, but only succeeds as rarely as the baseline.
    solved = [index < 20 for index in range(50)]
    comparison = compare(
        _runs([9000] * 50, solved), _runs([100] * 50, solved), np.random.default_rng(0)
    )
    assert comparison.success_only and not comparison.improves

    better = compare(
        _runs([9000] * 50, solved), _runs([9000] * 50), np.random.default_rng(0)
    )
    assert better.success_only and better.improves


def test_any_lower_success_rate_is_worse():
    comparison = compare(
        _runs([5000] * 50),
        _runs([4000] * 50, [index > 0 for index in range(50)]),
        np.random.default_rng(0),
    )

    assert comparison.improves and comparison.success_worse


def _comparison(improves, success_worse=False):
    return Comparison((0, 0), (1, 1), False, improves, success_worse)


def test_replacing_uniform_takes_two_scene_types_and_no_worse_success():
    yes, no = _comparison(True), _comparison(False)

    assert replaces_baseline([yes, yes, no])
    assert not replaces_baseline([yes, no, no])
    assert not replaces_baseline([yes, yes, _comparison(False, success_worse=True)])


def _query_record(seed, query, solved, checks, sampler="uniform", share=0.25):
    return {
        "scene_type": "open", "seed": seed, "sampler": sampler, "end_bias_share": share,
        "query": query, "solved": solved, "collision_checks": checks, "budget": 1000,
        "seconds": 1.0, "build_checks": 300, "build_seconds": 2.0,
        "roadmap_nodes": 100, "straight_line": False, "empty_gap": 0.5,
    }  # fmt: skip


def test_a_run_counts_the_build_once_and_failed_queries_at_the_budget():
    records = [
        _query_record(0, "transit", True, 40),
        _query_record(0, "transfer", False, 7),
        {"scene_type": "open", "seed": 1, "setup_failure": "no_reachable_grasp"},
    ]
    key = ("open", "uniform", 0.25)

    (run,) = pick_runs(records)[key]
    assert (run.solved, run.checks, run.seconds) == (False, 40 + 1000 + 300, 4.0)
    (run,) = pick_runs(records, include_build=False)[key]
    assert run.checks == 40 + 1000


def test_the_report_has_a_verdict_and_the_ablation():
    records = [
        _query_record(seed, query, True, 40 + seed, sampler, share)
        for seed in range(5)
        for query in QUERIES
        for sampler in SAMPLERS
        for share in END_BIAS_SHARES
    ]

    report = format_report(records)

    assert "Verdict at end-bias share 0.25: uniform stays" in report
    assert "End-bias ablation" in report


def test_the_post_scene_is_reported_but_cannot_decide_the_verdict():
    # Halton needs far fewer checks in open and post scenes: two scene types, but
    # only open is one of the three D3 set the rule over.
    def record(scene_type, seed, query, sampler, share):
        checks = 40 + seed if sampler == "halton" else 400 + seed
        return _query_record(seed, query, True, checks, sampler, share) | {"scene_type": scene_type}

    records = [
        record(scene_type, seed, query, sampler, share)
        for scene_type in ("open", "post")
        for seed in range(20)
        for query in QUERIES
        for sampler in SAMPLERS
        for share in END_BIAS_SHARES
    ]

    report = format_report(records)

    assert "post, end-bias share 0.25 (exploratory, outside the rule)" in report
    assert "Verdict at end-bias share 0.25: uniform stays" in report


def test_no_verdict_without_a_scene_type_the_rule_counts():
    records = [
        _query_record(seed, query, True, 40 + seed, sampler, share) | {"scene_type": "post"}
        for seed in range(5)
        for query in QUERIES
        for sampler in SAMPLERS
        for share in END_BIAS_SHARES
    ]

    report = format_report(records)

    assert "uniform stays" not in report
    assert "Verdict at end-bias share 0.25: none" in report
    assert "beat 0.0 under the rule? no scene type the rule counts is here" in report


def test_empty_gap_is_the_farthest_a_probe_gets_from_every_node():
    limits = np.array([[0.0, 2.0], [0.0, 2.0]])
    planner = LazyPRM(limits, sampler=None, config=PlannerConfig())
    planner.nodes = np.array([[0.0, 0.0], [2.0, 2.0]])
    probes = np.array([[0.0, 0.0], [2.0, 0.0], [1.8, 2.0]])

    assert empty_gap(planner, probes) == pytest.approx(1.0)  # scaled by the limits


@pytest.mark.sim
def test_every_sampler_answers_both_queries_of_one_scene():
    records = run_job(Job("open", 100))

    assert len(records) == len(SAMPLERS) * len(END_BIAS_SHARES) * len(QUERIES)
    assert all(record["solved"] for record in records)
    assert all(record["empty_gap"] > 0 for record in records)
