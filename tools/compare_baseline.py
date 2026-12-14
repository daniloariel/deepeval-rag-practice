"""Compare a test run with the saved baseline, case by case.

An average can hide a regression: one case dropping from 1.0 to 0.0 barely
moves the mean of twenty. This script lists every (case, metric) score that
went down, and exits with code 1 if any did.

Usage:
    python tools/compare_baseline.py                       # newest run vs the baseline
    python tools/compare_baseline.py results/my_run.json   # a specific run
    python tools/compare_baseline.py --tolerance 0.1       # ignore drops up to 0.1
    python tools/compare_baseline.py --update              # save the newest run as the baseline
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from show_results import RESULTS_DIR, case_metrics, newest_run

BASELINE_PATH = RESULTS_DIR / "baseline_full_run.json"
# Judge scores move a little between runs; smaller drops are treated as noise.
DEFAULT_TOLERANCE = 0.05

Scores = dict[tuple[str, str], float | None]


def load_scores(path: Path) -> tuple[Scores, set[str]]:
    """Return {(case name, metric name): score} and the judge models used."""
    try:
        cases = json.loads(path.read_text(encoding="utf-8"))["testCases"]
    except FileNotFoundError:
        sys.exit(f"File not found: {path}")
    except (json.JSONDecodeError, KeyError) as error:
        sys.exit(f"{path} is not a DeepEval test run file ({error!r})")
    scores: Scores = {}
    judges = set()
    for case in cases:
        for label, metric in case_metrics(case):
            # A metric that errored has no score: the run file leaves the key out.
            scores[(case["name"], label)] = metric.get("score")
            judges.add(metric.get("evaluationModel", "unknown"))
    return scores, judges


def average(values: list[float]) -> float:
    return sum(values) / len(values)


def compare(baseline: Scores, current: Scores, tolerance: float) -> int:
    """Print the comparison and return the number of scores that went down.

    Exits when the two runs share no (case, metric) pair: nothing was compared,
    so reporting "no score dropped" would be a false pass.
    """
    shared = [key for key in baseline if key in current]
    if not shared:
        sys.exit(
            "Nothing to compare: the run and the baseline share no (case, metric) pair. "
            "Was the baseline made by another version of the suite? Save a new one with --update."
        )
    drops, gains = [], []
    for key in shared:
        # A metric that errored has no score; count it as 0 so it shows up as a drop.
        before, now = baseline[key] or 0.0, current[key] or 0.0
        if now < before - tolerance:
            drops.append((key, before, now))
        elif now > before + tolerance:
            gains.append((key, before, now))

    print("Average per metric (baseline -> current)")
    for metric in sorted({metric for _, metric in shared}):
        keys = [key for key in shared if key[1] == metric]
        before = average([baseline[key] or 0.0 for key in keys])
        now = average([current[key] or 0.0 for key in keys])
        print(f"  {metric:<28} {before:.2f} -> {now:.2f}   ({len(keys)} cases)")

    for title, rows in (("Scores that went DOWN", drops), ("Scores that went up", gains)):
        print(f"\n{title}: {len(rows)}")
        for (case, metric), before, now in sorted(rows):
            print(f"  {case:<28} {metric:<28} {before:.2f} -> {now:.2f}")

    only_baseline = sorted(key for key in baseline if key not in current)
    only_current = sorted(key for key in current if key not in baseline)
    if only_baseline:
        print(f"\nIn the baseline but not in this run: {len(only_baseline)} (not compared)")
        for case, metric in only_baseline:
            print(f"  {case:<28} {metric}")
    if only_current:
        print(f"\nNew in this run, not in the baseline: {len(only_current)} (not compared)")
        for case, metric in only_current:
            print(f"  {case:<28} {metric}")
    return len(drops)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", nargs="?", type=Path, help="run file (default: the newest)")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--update", action="store_true", help="save the run as the new baseline")
    args = parser.parse_args()
    run_path = args.run or newest_run(RESULTS_DIR)

    if args.update:
        load_scores(run_path)  # refuse to save a file that is not a test run
        shutil.copyfile(run_path, BASELINE_PATH)
        print(f"Baseline updated from {run_path.name}")
        return

    baseline, baseline_judges = load_scores(BASELINE_PATH)
    current, current_judges = load_scores(run_path)
    print(f"Baseline: {BASELINE_PATH.name}   judge: {', '.join(sorted(baseline_judges))}")
    print(f"Current:  {run_path.name}   judge: {', '.join(sorted(current_judges))}\n")
    if baseline_judges != current_judges:
        print(
            "WARNING: the two runs used different judges. Their scores are not "
            "comparable: a difference may come from the judge, not from the app.\n"
        )

    dropped = compare(baseline, current, args.tolerance)
    if dropped:
        sys.exit(f"\nREGRESSION: {dropped} score(s) dropped by more than {args.tolerance}.")
    print("\nNo score dropped below the baseline.")


if __name__ == "__main__":
    main()
