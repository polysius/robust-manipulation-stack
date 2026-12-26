import json

from robust_manipulation.evaluation.run import Job, _recorded_trials, _trial_key


def test_resuming_skips_exactly_the_trials_the_file_holds(tmp_path):
    out = tmp_path / "run.jsonl"
    held = [
        {"variant": "default", "scene_type": "open", "seed": 3, "object_set": "held-out"},
        # Written before object sets existed: it was drawn from the development set.
        {"variant": "default", "scene_type": "open", "seed": 4},
    ]
    out.write_text("".join(json.dumps(record) + "\n" for record in held))

    done = _recorded_trials(out)

    assert _trial_key(Job("default", "open", 3, False, "held-out")) in done
    assert _trial_key(Job("default", "open", 4, False)) in done
    assert _trial_key(Job("default", "open", 3, False)) not in done  # same seed, other set
    assert _trial_key(Job("default", "hidden", 3, False, "held-out")) not in done


def test_resuming_a_run_that_never_started_skips_nothing(tmp_path):
    assert _recorded_trials(tmp_path / "absent.jsonl") == set()
