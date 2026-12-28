import json

import pytest

from robust_manipulation.config import StackConfig
from robust_manipulation.evaluation.run import VARIANTS, Job, _jobs_still_to_run, config_digest


def _write(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _digest(variant):
    return config_digest(VARIANTS[variant](StackConfig()))


def test_resuming_skips_exactly_the_trials_the_file_holds(tmp_path):
    out = tmp_path / "run.jsonl"
    _write(out, [
        {"variant": "default", "scene_type": "open", "seed": 3, "object_set": "held-out", "config_digest": _digest("default")},
    ])
    jobs = [
        Job("default", "open", 3, False, "held-out"),
        Job("default", "open", 3, False),  # same seed, other set
        Job("default", "hidden", 3, False, "held-out"),
    ]

    assert _jobs_still_to_run(jobs, out) == jobs[1:]


def test_resuming_stops_when_a_name_now_means_another_configuration(tmp_path):
    out = tmp_path / "run.jsonl"
    # Recorded when decided-realistic still held 35 N per finger.
    _write(out, [
        {"variant": "decided-realistic", "scene_type": "open", "seed": 3, "object_set": "development",
         "config_digest": _digest("decided-realistic-grip-force-35")},
    ])

    with pytest.raises(SystemExit, match="another or an unrecorded configuration"):
        _jobs_still_to_run([Job("decided-realistic", "open", 3, False)], out)


def test_resuming_stops_on_records_without_a_digest(tmp_path):
    out = tmp_path / "run.jsonl"
    # Written before digests and object sets existed: drawn from the development set.
    _write(out, [{"variant": "default", "scene_type": "open", "seed": 4}])

    assert _jobs_still_to_run([Job("default", "open", 5, False)], out) == [Job("default", "open", 5, False)]
    with pytest.raises(SystemExit):
        _jobs_still_to_run([Job("default", "open", 4, False)], out)


def test_resuming_a_run_that_never_started_skips_nothing(tmp_path):
    jobs = [Job("default", "open", 0, False)]

    assert _jobs_still_to_run(jobs, tmp_path / "absent.jsonl") == jobs


def test_the_digest_tells_the_grip_forces_apart_and_ignores_rebuilding():
    assert _digest("decided-realistic") == _digest("decided-realistic")
    assert _digest("decided-realistic") == _digest("decided-grip-force-15-realistic")
    assert _digest("decided-realistic") != _digest("decided-realistic-grip-force-35")
