import json

import pytest

from robust_manipulation.evaluation.compare import main


def _record(variant, scene_type, seed, outcome, collided=False, seconds=1.0):
    return {
        "variant": variant,
        "scene_type": scene_type,
        "seed": seed,
        "outcome": outcome,
        "collided": collided,
        "seconds": seconds,
    }


def _write(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return str(path)


def _compare_as_json(capsys, *files):
    main([*files, "--baseline", "default", "--variant", "new", "--json"])
    return json.loads(capsys.readouterr().out)


def test_counts_per_scene_and_overall_from_pooled_files(tmp_path, capsys):
    baseline = _write(
        tmp_path / "baseline.jsonl",
        [
            _record("default", "open", 0, "success"),
            _record("default", "open", 1, "grasp_failed"),
            _record("default", "hidden", 0, "success", collided=True),
            _record("default", "hidden", 1, "no_grasp"),
        ],
    )
    variant = _write(
        tmp_path / "new.jsonl",
        [
            _record("new", "open", 0, "success"),
            _record("new", "open", 1, "success"),
            _record("new", "hidden", 0, "grasp_failed"),
            _record("new", "hidden", 1, "success"),
            _record("another", "open", 0, "no_grasp"),
        ],
    )

    report = _compare_as_json(capsys, baseline, variant)

    rows = {row["scene_type"]: row for row in report["rows"]}
    assert list(rows) == ["hidden", "open", "all"]
    assert (rows["open"]["gained"], rows["open"]["lost"]) == (1, 0)
    assert (rows["hidden"]["gained"], rows["hidden"]["lost"]) == (1, 1)
    overall = rows["all"]
    assert overall["pairs"] == 4
    assert (overall["baseline_successes"], overall["variant_successes"]) == (2, 3)
    assert (overall["baseline_collisions"], overall["variant_collisions"]) == (1, 0)
    assert overall["gained_seeds"] == [["hidden", 1], ["open", 1]]
    assert overall["lost_seeds"] == [["hidden", 0]]
    assert overall["p"] == 1.0


def test_unpaired_trials_are_reported_and_left_out(tmp_path, capsys):
    results = _write(
        tmp_path / "results.jsonl",
        [
            _record("default", "open", 0, "no_grasp"),
            _record("default", "open", 1, "success"),
            _record("default", "open", 2, "success"),
            _record("new", "open", 0, "success"),
            _record("new", "beside", 1, "success"),
        ],
    )

    report = _compare_as_json(capsys, results)

    assert (report["baseline_unpaired"], report["variant_unpaired"]) == (2, 1)
    assert [row["scene_type"] for row in report["rows"]] == ["open", "all"]
    assert report["rows"][-1]["pairs"] == 1
    assert report["rows"][-1]["baseline_successes"] == 0


def test_repeats_that_agree_are_dropped_with_a_note(tmp_path, capsys):
    records = [_record("default", "open", 0, "success"), _record("new", "open", 0, "success")]
    first = _write(tmp_path / "first.jsonl", records)
    rerun = _write(tmp_path / "rerun.jsonl", [_record("new", "open", 0, "success", seconds=9.0)])

    main([first, rerun, "--baseline", "default", "--variant", "new"])

    output = capsys.readouterr().out
    assert "dropped 1 repeated records" in output
    assert "gained seeds: none" in output


@pytest.mark.parametrize(
    "changed",
    [{"outcome": "grasp_failed"}, {"collided": True}],
)
def test_repeats_that_disagree_stop_the_comparison(tmp_path, changed):
    records = [_record("default", "open", 7, "success"), _record("new", "open", 7, "success")]
    first = _write(tmp_path / "first.jsonl", records)
    rerun = _write(tmp_path / "rerun.jsonl", [records[1] | changed])

    with pytest.raises(SystemExit) as stopped:
        main([first, rerun, "--baseline", "default", "--variant", "new"])

    message = str(stopped.value)
    for part in ["variant new", "scene type open", "seed 7", "first.jsonl", "rerun.jsonl"]:
        assert part in message


def test_a_variant_with_no_records_is_an_error(tmp_path):
    results = _write(tmp_path / "results.jsonl", [_record("default", "open", 0, "success")])

    with pytest.raises(SystemExit, match="no records of variant new"):
        main([results, "--baseline", "default", "--variant", "new"])


@pytest.mark.parametrize(
    "line, message",
    [
        ('{"variant": "new", "scene_type": "open", "outcome": "success"}', "has no seed"),
        ('{"variant": "new", "scene_type": "open", "seed": 0}', "has no outcome"),
        ("null", "not a trial record"),
        ("{not json", "not JSON"),
    ],
)
def test_a_malformed_line_is_an_error_that_names_the_file_and_line(tmp_path, line, message):
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps(_record("default", "open", 0, "success")) + "\n" + line + "\n")
    with pytest.raises(SystemExit) as stopped:
        main([str(path), "--baseline", "default", "--variant", "new"])
    assert f"{path}:2" in str(stopped.value) and message in str(stopped.value)


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(SystemExit) as stopped:
        main([str(tmp_path / "absent.jsonl"), "--baseline", "default", "--variant", "new"])
    assert "absent.jsonl" in str(stopped.value)


def test_comparing_a_variant_with_itself_is_refused(tmp_path):
    path = _write(tmp_path / "a.jsonl", [_record("default", "open", 0, "success")])
    with pytest.raises(SystemExit):
        main([path, "--baseline", "default", "--variant", "default"])

