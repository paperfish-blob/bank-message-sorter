"""All scoring logic. The app imports it; CI runs it directly:

    python evaluate.py                                    Rules
    python evaluate.py llm                                LLM, default model
    python evaluate.py llm --model openai/gpt-oss-120b    LLM, larger model
    python evaluate.py llm --golden golden_hard.csv       LLM, harder test set
    python evaluate.py llm --prompt v2                    LLM, another prompt version

Exits 0 on PASS, 1 on FAIL.
"""
import argparse
import csv
import sys
from datetime import date
from pathlib import Path

import llm
import prompts
import rules
from rules import LABELS

GOLDEN_PATH = Path(__file__).with_name("golden.csv")
RESULTS_PATH = Path(__file__).with_name("prompt_results.csv")
MIN_ACCURACY = 0.85
MIN_FRAUD_RECALL = 1.0


def load_golden(path=GOLDEN_PATH):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = [r for r in rows if r["label"] not in LABELS]
    if not rows or bad:
        raise ValueError(f"{path} is empty or has invalid labels: {bad}")
    return rows


def run(classify, golden, on_progress=None):
    """Classify every golden message. on_progress(done, total) is optional."""
    results = []
    for i, row in enumerate(golden, start=1):
        results.append({"message": row["message"], "expected": row["label"], **classify(row["message"])})
        if on_progress:
            on_progress(i, len(golden))
    return results


def score(results):
    """Turn results into metrics.

    "unsure" counts as a wrong answer. An errored call is not a prediction, so it
    is left out of every metric, but a run with any error can never PASS.
    """
    errors = [r for r in results if r["error"]]
    scored = [r for r in results if not r["error"]]

    def average(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    def sorted_as_fraud(rows):
        """[how many were sorted as fraud, how many there were]"""
        return [sum(r["label"] == "fraud" for r in rows), len(rows)]

    accuracy = average(r["label"] == r["expected"] for r in scored)
    recall = {
        label: average(r["label"] == label for r in scored if r["expected"] == label)
        for label in LABELS
    }
    reasons = []
    if errors:
        reasons.append(f"{len(errors)} of {len(results)} calls failed, so the run is incomplete")
    if accuracy is None or accuracy < MIN_ACCURACY:
        reasons.append(f"accuracy {percent(accuracy)} is below {percent(MIN_ACCURACY)}")
    if recall["fraud"] is None or recall["fraud"] < MIN_FRAUD_RECALL:
        reasons.append(f"fraud recall {percent(recall['fraud'])} is below {percent(MIN_FRAUD_RECALL)}")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "total": len(results),
        "scored": len(scored),
        "cached": sum(r.get("cached", False) for r in results),
        "accuracy": accuracy,
        "recall": recall,
        "fraud_caught": sorted_as_fraud([r for r in scored if r["expected"] == "fraud"]),
        "false_alarms": sorted_as_fraud([r for r in scored if r["expected"] != "fraud"]),
        "avg_latency_s": average(r["latency_s"] for r in scored),
        "avg_cost_usd": average(r["cost_usd"] for r in scored),
        "misses": [
            {"message": r["message"], "expected": r["expected"], "predicted": r["label"]}
            for r in scored if r["label"] != r["expected"]
        ],
        "errors": [{"message": r["message"], "error": r["error"]} for r in errors],
    }


def load_prompt_results():
    """Return {(prompt, model, test_set): row} from prompt_results.csv."""
    if not RESULTS_PATH.exists():
        return {}
    with open(RESULTS_PATH, newline="", encoding="utf-8") as f:
        return {(r["prompt"], r["model"], r["test_set"]): r for r in csv.DictReader(f)}


def save_prompt_result(report, prompt_version, model, test_set, run_on=None):
    """Note down the latest score for this prompt, model and test set.

    A run with failed calls is incomplete, so it is not saved.
    """
    if report["errors"]:
        return
    key = (prompt_version, model, test_set)
    row = {
        "prompt": prompt_version,
        "model": model,
        "test_set": test_set,
        "run_on": run_on or date.today().isoformat(),
        "result": "PASS" if report["passed"] else "FAIL",
        "accuracy": percent(report["accuracy"]),
        "fraud_caught": "{} of {}".format(*report["fraud_caught"]),
        "false_alarms": "{} of {}".format(*report["false_alarms"]),
        "latency": milliseconds(report["avg_latency_s"]),
        "cost_per_message": dollars(report["avg_cost_usd"]),
    }
    results = load_prompt_results()
    if key in results and report["cached"] == report["total"]:
        row["run_on"] = results[key]["run_on"]  # nothing new was sent, so keep the real date
    results[key] = row
    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results.values())


def percent(value):
    return "n/a" if value is None else f"{value:.1%}"


def milliseconds(seconds):
    return "n/a" if seconds is None else f"{seconds * 1000:,.2f} ms"


def dollars(value):
    return "n/a" if value is None else f"${value:.6f}"


def main():
    parser = argparse.ArgumentParser(description="Score a version against a test set.")
    parser.add_argument("version", nargs="?", choices=["rules", "llm"], default="rules")
    parser.add_argument("--model", choices=llm.MODELS, default=llm.DEFAULT_MODEL)
    parser.add_argument("--prompt", choices=list(prompts.PROMPTS), default=prompts.DEFAULT_VERSION)
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH, help="test set to score against")
    parser.add_argument("--ignore-cache", action="store_true")
    args = parser.parse_args()

    def classify(message):
        if args.version == "rules":
            return rules.classify(message)
        return llm.classify(message, args.model, args.ignore_cache, args.prompt)

    report = score(run(classify, load_golden(args.golden)))
    if args.version == "llm":
        save_prompt_result(report, args.prompt, args.model, args.golden.name)
    print(f"Accuracy: {percent(report['accuracy'])} ({report['scored']} of {report['total']} messages scored)")
    for label, value in report["recall"].items():
        print(f"Recall {label}: {percent(value)}")
    print("False alarms: {} of {} billing or account messages".format(*report["false_alarms"]))
    print(f"Average latency: {milliseconds(report['avg_latency_s'])}")
    print(f"Average cost: {dollars(report['avg_cost_usd'])} per message")
    print(f"\nMisses ({len(report['misses'])}):")
    for m in report["misses"]:
        print(f"  {m['expected']:>7} -> {m['predicted']:<7}  {m['message']}")
    if report["errors"]:
        print(f"\nFailed calls ({len(report['errors'])}):")
        for e in report["errors"]:
            print(f"  {e['message']}: {e['error']}")
    print("\nPASS" if report["passed"] else "\nFAIL: " + "; ".join(report["reasons"]))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
