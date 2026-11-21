"""Freeze fresh paired prompt-validation inputs and unlabelled human-review packs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    if args.output.exists():
        raise ValueError("Holdout output already exists; preserve the frozen selection")
    development_files = [
        root / "outputs/judging/qwen_fixture_v1/selected_inputs.json",
        root / "outputs/judging/qwen_validation_v1/selected_inputs.json",
        root / "outputs/judging/qwen_grounding_v2/selected_inputs.json",
    ]
    excluded = {(r["dataset"], r["question_id"])
                for path in development_files for r in json.loads(path.read_bytes())}
    selection_script = Path(__file__).with_name("prepare_qwen_validation.py")
    with TemporaryDirectory(prefix="faithful-holdout-selection.") as temporary:
        folder = Path(temporary)
        exclusions = folder / "exclusions.json"
        write_json(exclusions, [{"dataset": dataset, "question_id": qid} for dataset, qid in sorted(excluded)])
        temporary_plan = folder / "selection.json"
        subprocess.run([sys.executable, str(selection_script),
                        "--inputs", str(root / "outputs/judging/pilot_inputs"),
                        "--previous-fixture", str(exclusions), "--output", str(temporary_plan)],
                       check=True, capture_output=True, text=True)
        inherited = json.loads(temporary_plan.read_bytes())
    evaluations = [{**r, "fixture_case": r["fixture_case"].replace("base_", "holdout_")}
                   for r in inherited["evaluations"] if r["repeat_of"] is None]
    payload = (root / "outputs/judging/pilot_inputs/inputs.jsonl").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == inherited["inputs_sha256"]
    sources = {(r["arm"], r["dataset"], r["question_id"]): r
               for r in (json.loads(line) for line in payload.decode().split("\n") if line)}
    assert len(evaluations) == 30
    assert len({(r["dataset"], r["question_id"]) for r in evaluations}) == 30
    assert not excluded.intersection((r["dataset"], r["question_id"]) for r in evaluations)
    assert Counter(r["pilot_stratum"] for r in evaluations) == {"bioasq": 10, "pqa_l": 10, "pqa_u": 10}
    assert Counter(r["task"] for r in evaluations if r["dataset"] == "bioasq") == {"factoid": 5, "yesno": 5}
    baseline = root / "outputs/judging/qwen_validation_v1/manifest.json"
    model = json.loads(baseline.read_bytes())
    plan = {
        "scope": "Fresh pilot holdout for paired original-versus-grounding_v2 validation",
        "status": "Frozen selection; inference has not been scheduled",
        "seed": inherited["seed"], "inputs_sha256": inherited["inputs_sha256"],
        "selection_script_sha256": digest(selection_script), "preparation_script_sha256": digest(Path(__file__)),
        "development_input_sha256": {str(path.relative_to(root)): digest(path) for path in development_files},
        "excluded_development_questions": len(excluded),
        "selection_policy": inherited["selection_policy"],
        "outcome_policy": "Uses only dataset/task/arm quotas and deterministic ID ranking; no judge scores, correctness or parsing outcomes",
        "allocation_choice": inherited["allocation_choice"], "base_records": 30,
        "prompt_variants": ["original", "grounding_v2"],
        "prompt_revision": "grounding_v2", "positive_controls": [],
        "candidate_prompt_module_sha256": digest(root / "scripts/judge_prompt_revisions.py"),
        "baseline_model_digest": model["model_digest"], "baseline_ollama_version": model["ollama_version"],
        "paired_evaluations": 60, "max_calls_per_variant": 150,
        "repeat_policy": "No additional repeat runs in this holdout; final study reliability sampling remains separate",
        "limitations": ["Diagnostic sample, not a population-weighted arm comparison",
                       "Independent review labels remain unfilled",
                       "Review development regression before launching paired holdout inference",
                       "Further prompt tuning using this holdout would make it development data"],
        "evaluations": evaluations,
    }
    args.output.mkdir(parents=True)
    write_json(args.output / "plan.json", plan)
    faithfulness, recall, support, key = [], [], [], []
    for item in evaluations:
        row = sources[item["arm"], item["dataset"], item["question_id"]]
        review_id = "review_" + hashlib.sha256(
            json.dumps([item["arm"], item["dataset"], item["question_id"]]).encode()).hexdigest()[:12]
        common = {"review_id": review_id, "question": row["question"], "context": row["context"],
                  "annotation_status": "unreviewed"}
        faithfulness.append({**common, "response": row["response"], "human_statements": None,
                             "human_support_verdicts": None, "evidence_spans": None})
        recall.append({**common, "reference": row["reference"], "human_reference_claims": None,
                       "human_attribution_verdicts": None, "evidence_spans": None})
        if row["parsed"]["status"] == "answer":
            support.append({**common, "final_answer": row["parsed"]["answer"], "human_claim": None,
                            "human_support_verdict": None, "evidence_spans": None})
        key.append({"review_id": review_id, **item, "parse_status": row["parsed"]["status"]})
    write_rows(args.output / "faithfulness_review.jsonl", faithfulness)
    write_rows(args.output / "context_recall_review.jsonl", recall)
    write_rows(args.output / "decisive_support_review.jsonl", support)
    write_json(args.output / "review_key.json", key)
    write_json(args.output / "review_instructions.json", {
        "purpose": "Independent source-bound review; all annotation fields start unreviewed",
        "blinding": "Reviewer files omit arm labels, Qwen scores, model claims and prompt-version labels; key stored separately",
        "faithfulness": "Use only question, full response and delivered context. Preserve answer meaning and list supported/unsupported/indeterminate claims.",
        "context_recall": "Use the reference only to identify claims to test. Require delivered-context evidence for every material fact and number.",
        "decisive_support": "Construct the final-answer claim preserving scope; record uncertainty about interpretation rather than forcing a label.",
        "rules": ["Record exact evidence spans for support decisions", "Distinguish missing evidence from evidence of absence",
                  "Do not use reference answers to infer response faithfulness", "Record indeterminate cases and reasons",
                  "Review the Maybe interpretation as a provisional protocol rule"],
        "counts": {"faithfulness": len(faithfulness), "context_recall": len(recall), "decisive_support": len(support)},
    })
    files = sorted(args.output.glob("*"))
    write_json(args.output / "manifest.json", {
        "status": "Prepared, no holdout inference and no human labels",
        "files_sha256": {p.name: digest(p) for p in files},
        "base_records": 30, "planned_paired_evaluations": 60,
        "review_counts": {"faithfulness": len(faithfulness), "context_recall": len(recall), "decisive_support": len(support)},
    })
    print(json.dumps({"holdout_records": 30, "planned_paired_evaluations": 60,
                      "excluded_development_questions": len(excluded),
                      "review_counts": {"faithfulness": len(faithfulness), "context_recall": len(recall),
                                       "decisive_support": len(support)}}))


if __name__ == "__main__":
    main()
