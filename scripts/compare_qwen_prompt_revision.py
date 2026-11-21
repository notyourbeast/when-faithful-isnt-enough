"""Compare raw original and candidate pilot scores without assuming improvement."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads((args.baseline / "summary.json").read_bytes())
    candidate = json.loads((args.candidate / "summary.json").read_bytes())
    plan = json.loads(args.plan.read_bytes())
    by_case = {r["case"]: r for r in baseline["results"]}
    candidate_rows = {r["case"]: r for r in candidate["results"]}
    if set(candidate_rows) != {r["fixture_case"] for r in plan["evaluations"]}:
        raise ValueError("Candidate cases differ from frozen plan")
    rows = []
    for case, current in candidate_rows.items():
        original = by_case[case]
        if any(original[k] != current[k] for k in ("arm", "dataset", "question_id", "parsed")):
            raise ValueError("Candidate inputs differ")
        differences = {}
        for metric in ("faithfulness", "context_recall", "claim", "decisive_support"):
            old = original["metrics"].get(metric)
            new = current["metrics"].get(metric)
            if metric == "claim" and original["parsed"]["status"] != "answer":
                if old is not None or new is not None:
                    raise ValueError("Unexpected claim for a non-answer")
                old = new = {"status": "inapplicable", "value": None}
            if old is None or new is None:
                raise ValueError(f"Unexpected absent metric: {case}/{metric}")
            differences[metric] = {
                "original_status": old["status"], "candidate_status": new["status"],
                "original_value": old["value"], "candidate_value": new["value"],
            }
        rows.append({"case": case, "positive_control": case in plan["positive_controls"],
                     "metrics": differences})
    result = {
        "scope": plan["scope"] + "; semantic adjudication pending",
        "revision": plan["prompt_revision"],
        "comparison_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline_summary_sha256": hashlib.sha256((args.baseline / "summary.json").read_bytes()).hexdigest(),
        "candidate_summary_sha256": hashlib.sha256((args.candidate / "summary.json").read_bytes()).hexdigest(),
        "records": rows,
        "interpretation": "A score change is not itself evidence of improvement; inspect raw claims, context quotes and reference attribution.",
        "remaining": ["Manual/independent adjudication", "Protocol freeze"],
    }
    temporary = args.candidate / "comparison.tmp"
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(args.candidate / "comparison_report.json")
    print("Saved original/candidate comparison for", len(rows), "records.")


if __name__ == "__main__":
    main()
