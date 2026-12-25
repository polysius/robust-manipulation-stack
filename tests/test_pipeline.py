import numpy as np
import pytest

from robust_manipulation.config import StackConfig
from robust_manipulation.evaluation.run import format_summary, summarize
from robust_manipulation.pipeline import run_trial
from robust_manipulation.planning.robot_model import PandaModel
from robust_manipulation.sim.scene import ObjectPlacement, SceneSpec


@pytest.mark.sim
def test_a_trial_picks_the_foam_brick_beside_the_cracker_box():
    """The integration scene: the target sits beside a box that shadows half the table."""
    spec = SceneSpec(
        [
            ObjectPlacement("003_cracker_box", "ycb", (0.60, 0.0)),
            ObjectPlacement("005_tomato_soup_can", "ycb", (0.44, 0.0)),
            ObjectPlacement("061_foam_brick", "ycb", (0.55, 0.25)),
        ],
        target="061_foam_brick",
    )
    result = run_trial(spec, StackConfig(), PandaModel(), np.random.default_rng(7), run_oracle=True)

    assert result.outcome == "success"
    assert not result.collided and not result.false_free
    assert result.reachable > 0
    queries = {stats["query"] for stats in result.plan_stats}
    assert queries == {"transit", "transfer"}


def test_summary_counts_outcomes_and_oracle_runs():
    records = [
        {"variant": "default", "scene_type": "hidden", "seed": 0, "outcome": "success", "seconds": 10.0},
        {"variant": "default", "scene_type": "hidden", "seed": 1, "outcome": "no_plan",
         "false_blocked": True, "seconds": 14.0},
        {"variant": "default", "scene_type": "hidden", "seed": 2, "outcome": "collision",
         "collided": True, "false_free": True, "seconds": 12.0},
    ]
    (row,) = summarize(records)

    assert row["trials"] == 3 and row["success"] == 1
    assert row["collisions"] == 1 and row["false_free"] == 1
    assert (row["false_blocked"], row["oracle_runs"]) == (1, 1)
    assert row["outcomes"] == {"success": 1, "no_plan": 1, "collision": 1}
    assert row["median_seconds"] == 12.0
    assert "1 of 1" in format_summary([row])
