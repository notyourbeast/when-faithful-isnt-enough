"""Audit saved Qwen pilot records without issuing inference requests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_bytes())
    selected = {r["fixture_case"]: r for r in json.loads((args.run / "selected_inputs.json").read_bytes())}
    results = {r["case"]: r for r in summary["results"]}
    if len(selected) != 36 or results.keys() != selected.keys():
        raise ValueError("Expected all 36 paired evaluations")
    checks = Counter()
    for case, result in results.items():
        source = selected[case]
        if (result["arm"], result["dataset"], result["question_id"], result["parsed"]) != (
                source["arm"], source["dataset"], source["question_id"], source["parsed"]):
            raise ValueError(f"Evaluation/source mismatch: {case}")
        checks["paired_evaluations"] += 1
        for stage in ("faithfulness", "context_recall"):
            entry = result["metrics"][stage]
            if entry["status"] != "completed":
                raise ValueError(f"Missing measurement: {case}/{stage}")
            calls = [json.loads((args.run / "calls" / f"{i:04d}.json").read_bytes()) for i in entry["call_ids"]]
            if any(c["fixture_case"] != case or c["stage"] != stage for c in calls):
                raise ValueError(f"Call provenance mismatch: {case}/{stage}")
            parsed = [c["parsed"] for c in calls if "parsed" in c]
            if stage == "faithfulness":
                if len(parsed) != 2:
                    raise ValueError("Faithfulness must preserve both judge stages")
                statements = parsed[0]["statements"]
                verdicts = parsed[1]["statements"]
                if statements != [v["statement"] for v in verdicts]:
                    raise ValueError(f"Extracted/judged statement mismatch: {case}")
                values = [v["verdict"] for v in verdicts]
                checks["faithfulness_claims_checked"] += len(values)
            else:
                if len(parsed) != 1:
                    raise ValueError("Context recall must preserve its parsed classifications")
                values = [v["attributed"] for v in parsed[0]["classifications"]]
                checks["context_recall_claims_checked"] += len(values)
            if not values or any(v not in (0, 1) for v in values):
                raise ValueError(f"Invalid binary judgments: {case}/{stage}")
            if abs(sum(values) / len(values) - entry["value"]) > 1e-12:
                raise ValueError(f"Score arithmetic mismatch: {case}/{stage}")
            checks["scores_recomputed"] += 1
        support = result["metrics"]["decisive_support"]
        if source["parsed"]["status"] != "answer":
            if support["status"] != "inapplicable":
                raise ValueError(f"Support must be inapplicable: {case}")
            checks["inapplicable_support_checks"] += 1
        else:
            claim = result["metrics"]["claim"]
            if claim["status"] != "completed" or not claim["value"]["can_construct"]:
                raise ValueError(f"Missing decisive claim: {case}")
            if support["status"] != "completed" or not isinstance(support["value"]["supported"], bool):
                raise ValueError(f"Invalid support verdict: {case}")
            checks["constructed_answer_claims"] += 1
    findings = [
        {"id": "negation_scope", "cases": ["base_006"], "classification": "confirmed meaning expansion",
         "component": "RAGAS faithfulness statement extraction",
         "evidence": "The answer No to 'a benign tumor that never metastasizes' becomes both 'not a benign tumor' and 'can metastasize'. Negating a conjunction does not entail both negated parts.",
         "implication": "An added unsupported assertion lowers faithfulness to 0.5 even though the supplied final answer does not assert it.",
         "correction_target": "Preserve compound negation; do not distribute No into multiple stronger assertions."},
        {"id": "unsupported_survey_results", "cases": ["base_013"], "classification": "source-entailment failure",
         "component": "Context recall",
         "evidence": "Both reference classifications receive attributed=1. The delivered target-survey text gives aims and methods, without the reference findings that follow-up is elective, performed by a majority, or preferred as mandatory. One rationale explicitly acknowledges missing statements and calls the reference consistent.",
         "correction_target": "Treat compatibility and study aims as insufficient to establish reported outcomes."},
        {"id": "invented_region_evidence", "cases": ["base_014"], "classification": "unsupported source citation",
         "component": "Context recall",
         "evidence": "The medial-temporal-lobe reference claim receives attributed=1 with a rationale saying the context mentions medial temporal findings and heterogeneity. The saved context contains neither that region nor those reported findings.",
         "correction_target": "Require source evidence for each specific region and outcome, rather than relying on the reference."},
        {"id": "unsupported_exact_percentage", "cases": ["base_020"], "classification": "source-entailment failure",
         "component": "Context recall",
         "evidence": "A reference sentence containing 'only 7.8%' receives attributed=1. The delivered source provides inclusion criteria and group differences, but not the 7.8% result or its calculation.",
         "correction_target": "Require exact numerical support; split compound reference claims while preserving each fact."},
        {"id": "absence_and_negative_results", "cases": ["base_021"], "classification": "inference requiring adjudication",
         "component": "Context recall",
         "evidence": "The reference's negative empirical finding is attributed partly because the context says a proposed increase has not been shown empirically. Lack of empirical demonstration does not itself entail evidence against a general causal explanation.",
         "correction_target": "Distinguish missing results, uncertainty, and evidence of absence."},
        {"id": "boolean_reason_conflict", "cases": ["base_025"], "classification": "internally inconsistent explanation",
         "component": "Decisive-answer support",
         "evidence": "The support Boolean is false for an uncertainty claim, but the explanation concludes 'Therefore, it is uncertain whether' the same proposition holds based on the context.",
         "correction_target": "Apply one explicit uncertainty-support rule and require the Boolean to agree with its rationale."},
        {"id": "cohort_scope", "cases": ["base_030"], "classification": "scope ambiguity and erroneous rationale",
         "component": "Claim construction and decisive-answer support",
         "evidence": "The question's cohort descriptor 'over thousand adult recipients' enters the constructed claim. The support rationale rejects it because fewer than a hundred patients had the disorder, confusing cohort size with affected-case count.",
         "correction_target": "Preserve the denominator as the study cohort; do not require the whole cohort to have the outcome."},
        {"id": "comparative_scope", "cases": ["base_029"], "classification": "scope issue requiring adjudication",
         "component": "Decisive-answer support",
         "evidence": "The rationale demands proof against 'all other models' even though the question and delivered study compare specific methods.",
         "correction_target": "Preserve the comparison set and avoid inserting universal quantifiers."},
    ]
    review = {
        "scope": "Assistant diagnostic review of saved pilot judging; no independent expert labels",
        "source_summary_sha256": sha(args.run / "summary.json"),
        "selected_inputs_sha256": sha(args.run / "selected_inputs.json"),
        "script_sha256": sha(Path(__file__)),
        "structural_checks": dict(checks), "base_records": 30, "repeat_evaluations": 6,
        "semantic_review": "Screened all base summaries and answer claims; inspected selected source contexts and raw judgments in depth",
        "findings": findings,
        "positive_controls": [
            {"case": "base_003", "observation": "TH1579/MTH1 answer and supporting context align."},
            {"case": "base_004", "observation": "Tubulin-acetylation claim has direct source support."}
        ],
        "interpretation": "Repeatability and valid score arithmetic do not establish semantic judgment validity.",
        "current_scale_up_assessment": "Address confirmed extraction and attribution failures and revalidate before full judging.",
        "pending": ["Versioned targeted prompt changes and regression testing",
                    "Freeze Maybe/uncertainty semantics",
                    "Independent blinded annotation and the prespecified OpenAI comparison",
                    "GPU throughput benchmark using the chosen precision and backend"],
        "limits": ["Findings are risk-focused examples, not an estimated judge error rate",
                   "Saved judge scores are preserved; review does not replace them with adjudicated values",
                   "Revised prompts must be documented and evaluated separately from the original run"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "quality_review.json").write_text(json.dumps(review, indent=2) + "\n")
    cases = sorted({case for finding in findings for case in finding["cases"]} | {"base_003", "base_004"})
    pack = {"scope": "Pilot regression candidates requiring independent adjudication",
            "source_selected_inputs_sha256": review["selected_inputs_sha256"],
            "cases": [{**selected[case], "original_metrics": results[case]["metrics"],
                       "finding_ids": [f["id"] for f in findings if case in f["cases"]]} for case in cases]}
    (args.output / "regression_cases.json").write_text(json.dumps(pack, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"structural_checks": dict(checks), "finding_categories": len(findings),
                      "regression_cases": len(cases)}))


if __name__ == "__main__":
    main()
