"""Check the judge against human labels: how often does it agree with a person?

tests/evals/judge_labels.json holds frozen cases (question, answer, context) with a
metric and a human verdict, "pass" or "fail". This script asks the judge to
score each labelled case again and counts the agreements. The cases are frozen
on purpose: the labels stay valid when the app changes, and the same sample
can be used to compare two judges.

Cases whose human_label is null are skipped: label them by hand first.

Usage:
    python tools/validate_judge.py
    JUDGE_MODEL=claude-haiku-5-5 python tools/validate_judge.py   # try another judge
"""

import json
import sys
from pathlib import Path

from deepeval.test_case import LLMTestCase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# The judge and the metrics are defined once, next to the evals; reuse them
# here so this script validates exactly the judge the suite uses.
sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "tests" / "evals")]

from eval_config import JUDGE_LABELS_PATH, load_eval_settings  # noqa: E402
from judge import build_judge  # noqa: E402
from metrics import MetricFactory  # noqa: E402

VERDICTS = ("pass", "fail")


def agreement(rows: list[tuple[str, str]]) -> dict[str, int]:
    """Count (human, judge) verdict pairs."""
    return {
        "agree": sum(1 for human, judge in rows if human == judge),
        "judge_too_strict": sum(1 for human, judge in rows if (human, judge) == ("pass", "fail")),
        "judge_too_lenient": sum(1 for human, judge in rows if (human, judge) == ("fail", "pass")),
    }


def main() -> None:
    labels = json.loads(JUDGE_LABELS_PATH.read_text(encoding="utf-8"))
    labelled = [label for label in labels if label["human_label"] is not None]
    for label in labelled:
        if label["human_label"] not in VERDICTS:
            sys.exit(f"{label['name']}: human_label must be one of {VERDICTS} or null")
    if not labelled:
        sys.exit(f"No labelled cases in {JUDGE_LABELS_PATH}. Set human_label to pass or fail.")

    settings = load_eval_settings()
    factory = MetricFactory(build_judge(settings), settings.thresholds)
    print(f"Judge: {settings.judge_model} ({settings.judge_provider})\n")
    print(f"{'case':<26} {'metric':<22} {'human':<6} {'judge':<6} score")

    rows = []
    for label in labelled:
        metric = getattr(factory, label["metric"])()
        metric.measure(
            LLMTestCase(
                input=label["input"],
                actual_output=label["actual_output"],
                expected_output=label["expected_output"],
                retrieval_context=label["retrieval_context"],
            ),
            _show_indicator=False,
        )
        judge_verdict = "pass" if metric.is_successful() else "fail"
        rows.append((label["human_label"], judge_verdict))
        flag = "" if judge_verdict == label["human_label"] else "   <-- disagree"
        print(
            f"{label['name']:<26} {label['metric']:<22} {label['human_label']:<6} "
            f"{judge_verdict:<6} {metric.score:.2f}{flag}"
        )

    counts = agreement(rows)
    print(f"\nAgreement: {counts['agree']}/{len(rows)} ({counts['agree'] / len(rows):.0%})")
    print(f"  judge failed a case the human passed (too strict):  {counts['judge_too_strict']}")
    print(f"  judge passed a case the human failed (too lenient): {counts['judge_too_lenient']}")
    skipped = len(labels) - len(labelled)
    if skipped:
        print(f"\n{skipped} case(s) have no human label yet and were skipped.")


if __name__ == "__main__":
    main()
