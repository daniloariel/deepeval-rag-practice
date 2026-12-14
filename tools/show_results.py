"""Print a readable summary of a DeepEval test run file.

Usage:
    python tools/show_results.py                      # newest run in the results folder
    python tools/show_results.py results/my_run.json  # a specific file
"""

import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Same variable DeepEval uses to decide where runs are saved.
RESULTS_DIR = Path(os.getenv("DEEPEVAL_RESULTS_FOLDER", PROJECT_ROOT / "results"))

# Where a traced test case keeps its spans in the run file, and the label
# shown next to a metric computed on that kind of span.
SPAN_KINDS = {
    "retrieverSpans": "retriever",
    "llmSpans": "llm",
    "agentSpans": "agent",
    "toolSpans": "tool",
    "baseSpans": "span",
}


def newest_run(results_dir: Path) -> Path:
    runs = sorted(results_dir.glob("test_run_*.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit(f"No test_run_*.json files in {results_dir}. Run the suite first.")
    return runs[-1]


def case_metrics(case: dict) -> list[tuple[str, dict]]:
    """Every metric of a test case as (label, metric data).

    End-to-end metrics are stored on the case itself; metrics attached to a
    span (traced evals) are stored on that span, inside the case's trace.
    """
    metrics = [(metric["name"], metric) for metric in case.get("metricsData") or []]
    trace = case.get("trace") or {}
    for key, kind in SPAN_KINDS.items():
        for span in trace.get(key) or []:
            for metric in span.get("metricsData") or []:
                metrics.append((f"{metric['name']} [{kind}]", metric))
    return metrics


def request_cost(case: dict) -> tuple[float, int, int] | None:
    """(latency in seconds, input tokens, output tokens) of the app request, if recorded."""
    if case.get("completionTime") is not None:
        return case["completionTime"], case["inputTokenCount"], case["outputTokenCount"]
    llm_spans = (case.get("trace") or {}).get("llmSpans") or []
    if not llm_spans:
        return None
    span = llm_spans[0]
    # Span times are ISO 8601 strings in the run file, for example "2026-12-13T20:29:01.123Z".
    elapsed = datetime.fromisoformat(span["endTime"]) - datetime.fromisoformat(span["startTime"])
    return (
        elapsed.total_seconds(),
        int(span.get("inputTokenCount") or 0),
        int(span.get("outputTokenCount") or 0),
    )


def print_case(case: dict) -> None:
    tags = case.get("tags") or (case.get("trace") or {}).get("tags") or []
    print(f"{'PASS' if case['success'] else 'FAIL'}  {case['name']}  [{', '.join(tags)}]")
    for label, metric in case_metrics(case):
        # A metric that errored has no score: the run file leaves the key out.
        mark = "ok  " if metric.get("success") else "FAIL"
        score = "error" if metric.get("score") is None else f"{metric['score']:.2f}"
        print(f"      {mark} {label:<40} {score} (min {metric['threshold']})")
    cost = request_cost(case)
    if cost:
        print(f"      app request: {cost[0]:.1f} s, {cost[1]} input tokens, {cost[2]} output tokens")
    if not case["success"]:
        # For a failure, show what is needed to decide: app defect or judge error?
        print(f"      question: {case['input']}")
        if case.get("actualOutput"):
            print(f"      answer:   {case['actualOutput']}")
        for label, metric in case_metrics(case):
            if not metric.get("success"):
                print(f"      judge on {label}: {metric.get('reason') or metric.get('error')}")
    print()


def print_summary(cases: list[dict]) -> None:
    scores = defaultdict(list)
    passes = defaultdict(int)
    for case in cases:
        for label, metric in case_metrics(case):
            if metric.get("score") is not None:
                scores[label].append(metric["score"])
            passes[label] += bool(metric.get("success"))
    print("Metric averages")
    for name, values in scores.items():
        average = sum(values) / len(values)
        print(f"  {name:<40} {average:.2f}   passed {passes[name]}/{len(values)}")

    costs = [cost for cost in map(request_cost, cases) if cost]
    if costs:
        latencies = sorted(cost[0] for cost in costs)
        print("\nApp requests (one per test case that calls the model)")
        print(f"  requests       {len(costs)}")
        print(
            f"  latency        average {sum(latencies) / len(latencies):.1f} s, "
            f"median {latencies[len(latencies) // 2]:.1f} s, max {latencies[-1]:.1f} s"
        )
        print(
            f"  tokens         {sum(cost[1] for cost in costs)} input, "
            f"{sum(cost[2] for cost in costs)} output"
        )


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_run(RESULTS_DIR)
    cases = json.loads(path.read_text(encoding="utf-8"))["testCases"]
    passed = sum(1 for case in cases if case["success"])
    print(f"{path.name}: {passed} passed, {len(cases) - passed} failed\n")
    for case in cases:
        print_case(case)
    print_summary(cases)


if __name__ == "__main__":
    main()
