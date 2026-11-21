"""Verify paired holdout provenance and report descriptive score changes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, required=True)
    args = parser.parse_args()
    root = args.holdout
    plan = json.loads((root / "plan.json").read_bytes())
    expected = {r["fixture_case"] for r in plan["evaluations"]}
    profiles, inputs, configuration = {}, {}, {}
    checks = Counter()
    alignment_flags = []
    for variant in ("original", "grounding_v2"):
        folder = root / variant
        summary = json.loads((folder / "summary.json").read_bytes())
        profiles[variant] = {r["case"]: r for r in summary["results"]}
        inputs[variant] = {r["fixture_case"]: r for r in json.loads((folder / "selected_inputs.json").read_bytes())}
        if profiles[variant].keys() != expected or inputs[variant].keys() != expected:
            raise ValueError(f"Unpaired cases in {variant}")
        config = json.loads((folder / "manifest.json").read_bytes())
        if config["model_digest"] != plan["baseline_model_digest"]:
            raise ValueError("Unexpected model")
        if config["ollama_version"] != plan["baseline_ollama_version"]:
            raise ValueError("Unexpected engine")
        config["model_parameters"] = sorted(tuple(line.split(maxsplit=1))
                                            for line in config["model_parameters"].splitlines() if line.strip())
        for field in ("prompt_revision", "prompt_revision_module_sha256", "claim_instruction", "support_instruction"):
            config.pop(field, None)
        configuration[variant] = config
        for case, row in profiles[variant].items():
            source = inputs[variant][case]
            if any(row[key] != source[key] for key in ("arm", "dataset", "question_id", "parsed")):
                raise ValueError("Row metadata mismatch")
            checks["paired_evaluations"] += 1
            for metric in ("faithfulness", "context_recall"):
                measurement = row["metrics"][metric]
                if measurement["status"] != "completed":
                    raise ValueError("Expected completed primary measurements")
                calls = [json.loads((folder / "calls" / f"{i:04d}.json").read_bytes())
                         for i in measurement["call_ids"]]
                if any(c["fixture_case"] != case or c["stage"] != metric for c in calls):
                    raise ValueError("Raw-call provenance mismatch")
                parsed = [c["parsed"] for c in calls if "parsed" in c]
                if metric == "faithfulness":
                    if len(parsed) != 2:
                        raise ValueError("Missing faithfulness stage")
                    extracted = parsed[0]["statements"]
                    verified = [r["statement"] for r in parsed[1]["statements"]]
                    if extracted != verified:
                        alignment_flags.append({"variant": variant, "case": case,
                                                "extracted_statements": extracted,
                                                "verified_statements": verified,
                                                "classification": "wording_changed" if len(extracted) == len(verified) else "statement_count_changed"})
                    votes = [r["verdict"] for r in parsed[1]["statements"]]
                    checks["faithfulness_binary_judgments"] += len(votes)
                else:
                    if len(parsed) != 1:
                        raise ValueError("Missing recall classifications")
                    votes = [r["attributed"] for r in parsed[0]["classifications"]]
                    checks["reference_binary_judgments"] += len(votes)
                if not votes or any(v not in (0, 1) for v in votes):
                    raise ValueError("Invalid binary values")
                if abs(sum(votes) / len(votes) - measurement["value"]) > 1e-12:
                    raise ValueError("Incorrect saved score")
                checks["scores_recomputed"] += 1
            support = row["metrics"]["decisive_support"]
            if source["parsed"]["status"] != "answer":
                if support["status"] != "inapplicable" or row["metrics"].get("claim") is not None:
                    raise ValueError("Unexpected support for non-answer")
                checks["inapplicable_support_checks"] += 1
            else:
                claim = row["metrics"]["claim"]
                if not claim["value"]["can_construct"]:
                    if support["status"] != "missing" or support["value"] is not None:
                        raise ValueError("Unconstructed claim must remain missing")
                    checks["missing_unconstructed_claim_support"] += 1
    if inputs["original"] != inputs["grounding_v2"]:
        raise ValueError("Question, response, reference or context inputs differ")
    if configuration["original"] != configuration["grounding_v2"]:
        raise ValueError("Configuration drift outside prompt changes")
    changes = {"faithfulness": [], "context_recall": [], "support_verdict": [], "missing_support": [],
               "answered_high_faithfulness_classification": []}
    paired_support = 0
    for case in sorted(expected):
        old, new = profiles["original"][case], profiles["grounding_v2"][case]
        for metric in ("faithfulness", "context_recall"):
            before, after = old["metrics"][metric]["value"], new["metrics"][metric]["value"]
            if before != after:
                changes[metric].append({"case": case, "original": before, "candidate": after})
        before, after = old["metrics"]["decisive_support"], new["metrics"]["decisive_support"]
        if before["status"] == after["status"] == "completed":
            paired_support += 1
            if before["value"]["supported"] != after["value"]["supported"]:
                changes["support_verdict"].append({"case": case, "original": before["value"]["supported"],
                                                   "candidate": after["value"]["supported"]})
        elif before["status"] != after["status"]:
            changes["missing_support"].append({"case": case, "original_status": before["status"],
                                                "candidate_status": after["status"]})
        if old["parsed"]["status"] == "answer":
            high_before = old["metrics"]["faithfulness"]["value"] >= .8
            high_after = new["metrics"]["faithfulness"]["value"] >= .8
            if high_before != high_after:
                changes["answered_high_faithfulness_classification"].append(
                    {"case": case, "original": high_before, "candidate": high_after})
    report = {
        "scope": "Descriptive paired holdout audit; semantic correctness requires independent adjudication",
        "script_sha256": digest(Path(__file__)),
        "input_sha256": {v: digest(root / v / "summary.json") for v in profiles},
        "plan_sha256": digest(root / "plan.json"), "structural_checks": dict(checks),
        "records": len(expected), "paired_available_support_verdicts": paired_support,
        "statement_alignment_flags": alignment_flags,
        "change_counts": {k: len(v) for k, v in changes.items()}, "changes": changes,
        "interpretation": "Differences and repeatability do not determine which judge is correct.",
        "threshold_caveat": "High-faithfulness changes cover answered holdout records across all settings; they are not masking-rate estimates.",
    }
    output = root / "paired_audit.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)
    print(json.dumps({"checks": dict(checks), "changes": report["change_counts"]}))


if __name__ == "__main__":
    main()
