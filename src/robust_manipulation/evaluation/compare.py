"""Compare two variants trial by trial on the same scenes.

    python -m robust_manipulation.evaluation.compare results/eval.jsonl \\
        --baseline default --variant self-calibrated

A (scene type, seed) pair replays the same scene in every variant, so the two
variants are paired on it. The records of all files are pooled, and only pairs
that both variants ran are counted. A trial is gained when the baseline failed
and the variant succeeded, and lost the other way round.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from robust_manipulation.evaluation.stats import exact_mcnemar_p

Key = tuple[str, int]  # (scene type, seed)
REQUIRED_FIELDS = ("scene_type", "seed", "outcome")
Trials = dict[Key, dict]  # one variant's records


def read_trials(paths: list[Path], variants: list[str]) -> tuple[dict[str, Trials], int]:
    """Each variant's records by (scene type, seed), and how many repeats were dropped.

    A trial may appear twice when the files overlap. Repeats that agree are
    dropped. Repeats that disagree raise ValueError, because keeping either one
    would make the numbers depend on the order of the files. So does a line that
    is not a trial record, naming the file and line.
    """
    trials: dict[str, Trials] = {variant: {} for variant in variants}
    sources: dict[tuple[str, Key], Path] = {}
    dropped = 0
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            record = _parse_record(line, f"{path}:{number}")
            variant = record.get("variant")
            if variant not in trials:
                continue
            missing = [field for field in REQUIRED_FIELDS if field not in record]
            if missing:
                raise ValueError(f"{path}:{number}: record of variant {variant} has no {', '.join(missing)}")
            key = (record["scene_type"], record["seed"])
            earlier = trials[variant].get(key)
            if earlier is None:
                trials[variant][key] = record
                sources[variant, key] = path
            elif _result(earlier) == _result(record):
                dropped += 1
            else:
                raise ValueError(
                    f"conflicting records for variant {variant}, scene type {key[0]}, seed {key[1]}: "
                    f"{_describe(earlier)} in {sources[variant, key]}, {_describe(record)} in {path}"
                )
    for variant, found in trials.items():
        if not found:
            raise ValueError(f"no records of variant {variant} in {', '.join(map(str, paths))}")
    return trials, dropped


def _parse_record(line: str, where: str) -> dict:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{where}: not JSON ({error.msg})") from error
    if not isinstance(record, dict):
        raise ValueError(f"{where}: not a trial record")
    return record


def _result(record: dict) -> tuple[str, bool]:
    """What two records of one trial must agree on. Timings differ between reruns."""
    return record["outcome"], bool(record.get("collided"))


def _describe(record: dict) -> str:
    outcome, collided = _result(record)
    return f"{outcome} with a collision" if collided else outcome


def compare(baseline: Trials, variant: Trials) -> dict:
    """One row per scene type and one over all of them, from the trials both ran."""
    paired = sorted(baseline.keys() & variant.keys())
    rows = [
        _row(scene_type, [key for key in paired if key[0] == scene_type], baseline, variant)
        for scene_type in sorted({scene_type for scene_type, _ in paired})
    ]
    rows.append(_row("all", paired, baseline, variant))
    return {
        "baseline_unpaired": len(baseline) - len(paired),
        "variant_unpaired": len(variant) - len(paired),
        "rows": rows,
    }


def _row(scene_type: str, keys: list[Key], baseline: Trials, variant: Trials) -> dict:
    gained = [key for key in keys if not _succeeded(baseline[key]) and _succeeded(variant[key])]
    lost = [key for key in keys if _succeeded(baseline[key]) and not _succeeded(variant[key])]
    return {
        "scene_type": scene_type,
        "pairs": len(keys),
        "baseline_successes": sum(_succeeded(baseline[key]) for key in keys),
        "variant_successes": sum(_succeeded(variant[key]) for key in keys),
        "gained": len(gained),
        "lost": len(lost),
        "p": exact_mcnemar_p(len(gained), len(lost)),
        "baseline_collisions": sum(bool(baseline[key].get("collided")) for key in keys),
        "variant_collisions": sum(bool(variant[key].get("collided")) for key in keys),
        "gained_seeds": gained,
        "lost_seeds": lost,
    }


def _succeeded(record: dict) -> bool:
    return record["outcome"] == "success"


def format_report(report: dict) -> str:
    baseline, variant = report["baseline"], report["variant"]
    table = [
        ["scenes", "pairs", "success", "success", "gained", "lost", "McNemar p", "collided", "collided"],
        ["", "", baseline, variant, "", "", "", baseline, variant],
    ]
    for row in report["rows"]:
        table.append(
            [
                row["scene_type"],
                str(row["pairs"]),
                str(row["baseline_successes"]),
                str(row["variant_successes"]),
                str(row["gained"]),
                str(row["lost"]),
                f"{row['p']:.3g}",
                str(row["baseline_collisions"]),
                str(row["variant_collisions"]),
            ]
        )
    widths = [max(len(line[column]) for line in table) for column in range(len(table[0]))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table
    ]

    overall = report["rows"][-1]
    lines += [
        "",
        f"gained seeds: {_format_seeds(overall['gained_seeds'])}",
        f"lost seeds: {_format_seeds(overall['lost_seeds'])}",
        f"trials without a partner: {baseline} {report['baseline_unpaired']}, "
        f"{variant} {report['variant_unpaired']}",
    ]
    if report["duplicates_dropped"]:
        lines.append(f"note: dropped {report['duplicates_dropped']} repeated records that agreed")
    return "\n".join(lines)


def _format_seeds(keys: list[Key]) -> str:
    """As "beside 0 5; open 16", or "none"."""
    seeds_by_scene: dict[str, list[str]] = {}
    for scene_type, seed in keys:
        seeds_by_scene.setdefault(scene_type, []).append(str(seed))
    groups = [f"{scene_type} {' '.join(seeds)}" for scene_type, seeds in seeds_by_scene.items()]
    return "; ".join(groups) or "none"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help="JSON-lines files written by evaluation.run")
    parser.add_argument("--baseline", required=True, help="variant to compare against")
    parser.add_argument("--variant", required=True, help="variant being judged")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    if args.baseline == args.variant:
        parser.error("--baseline and --variant name the same variant")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        trials, dropped = read_trials(args.files, [args.baseline, args.variant])
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")
    report = {
        "baseline": args.baseline,
        "variant": args.variant,
        "duplicates_dropped": dropped,
        **compare(trials[args.baseline], trials[args.variant]),
    }
    print(json.dumps(report, indent=2) if args.json else format_report(report))


if __name__ == "__main__":
    main()
