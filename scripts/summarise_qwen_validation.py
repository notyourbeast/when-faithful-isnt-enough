"""Summarise a completed broader Qwen pilot validation and diagnostic rescoring."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import statistics

import numpy as np


def repeat_statistics(matrix, threshold=None):
    if not matrix:
        return {"complete_repeated_records": 0, "reason": "no_complete_repeated_scores"}
    x = np.asarray(matrix, dtype=float)
    n, k = x.shape
    differences = [abs(float(row[a] - row[b])) for row in x for a, b in combinations(range(k), 2)]
    result = {"complete_repeated_records": n, "ratings_per_record": k,
              "mean_absolute_difference": statistics.mean(differences),
              "comparison_pairs": len(differences)}
    if n < 2:
        result["icc_2_1"] = None
        result["icc_reason"] = "fewer_than_two_complete_records"
    else:
        grand = x.mean()
        row_means, column_means = x.mean(axis=1), x.mean(axis=0)
        ms_rows = k * np.sum((row_means - grand) ** 2) / (n - 1)
        ms_columns = n * np.sum((column_means - grand) ** 2) / (k - 1)
        residuals = x - row_means[:, None] - column_means[None, :] + grand
        ms_error = np.sum(residuals ** 2) / ((n - 1) * (k - 1))
        denominator = ms_rows + (k - 1) * ms_error + k * (ms_columns - ms_error) / n
        result["icc_2_1"] = float((ms_rows - ms_error) / denominator) if abs(denominator) > 1e-12 else None
        if result["icc_2_1"] is None:
            result["icc_reason"] = "zero_variance_denominator"
    if threshold is not None:
        labels = x >= threshold
        pair_results = []
        for a, b in combinations(range(k), 2):
            left, right = labels[:, a], labels[:, b]
            agreement = float(np.mean(left == right))
            expected = float(left.mean() * right.mean() + (1 - left.mean()) * (1 - right.mean()))
            kappa = (agreement - expected) / (1 - expected) if expected < 1 else None
            pair_results.append({"ratings": [a, b], "records": n, "agreement": agreement,
                                 "kappa": kappa, "kappa_reason": "degenerate_marginals" if kappa is None else None})
        result["threshold"] = threshold
        result["pairwise_threshold_agreement"] = pair_results
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    summary = json.loads((args.run / "summary.json").read_bytes())
    evaluations = {r["case"]: r for r in summary["results"]}
    assert evaluations.keys() == {r["fixture_case"] for r in plan["evaluations"]}
    base = [r for r in plan["evaluations"] if r["repeat_of"] is None]
    strata = {}
    for group in ("bioasq", "pqa_l", "pqa_u"):
        selected = [evaluations[r["fixture_case"]] for r in base if r["pilot_stratum"] == group]
        strata[group] = {"base_records": len(selected),
                         "stage_status_counts": dict(Counter(m["status"] for r in selected for m in r["metrics"].values()))}
    families = {}
    for r in plan["evaluations"]:
        if r["repeat_of"]:
            families.setdefault(r["repeat_of"], [r["repeat_of"]]).append(r["fixture_case"])
    reliability = {}
    for metric in ("faithfulness", "context_recall", "decisive_support"):
        matrix = []
        for ids in families.values():
            values = []
            for case in ids:
                entry = evaluations[case]["metrics"][metric]
                if entry["status"] != "completed":
                    break
                value = entry["value"]["supported"] if metric == "decisive_support" else entry["value"]
                values.append(float(value))
            if len(values) == 3:
                matrix.append(values)
        threshold = 0.8 if metric == "faithfulness" else 0.5 if metric == "decisive_support" else None
        reliability[metric] = repeat_statistics(matrix, threshold)
        reliability[metric]["selected_repeated_records"] = len(families)
    base_times = [sum(m.get("wall_seconds", 0) for m in evaluations[r["fixture_case"]]["metrics"].values())
                  for r in base]
    report = {
        "scope": "Diagnostic pilot validation; broader independent reliability and validity evaluation pending",
        "base_records": len(base), "repeat_evaluations": len(evaluations) - len(base),
        "base_by_group": strata, "reliability": reliability,
        "mean_base_stage_seconds_per_record": statistics.mean(base_times),
        "median_base_stage_seconds_per_record": statistics.median(base_times),
        "rough_2700_record_hours_at_base_mean": statistics.mean(base_times) * 2700 / 3600,
        "runtime_caveat": "Extrapolation from a balanced technical sample; excludes additional reliability runs, retries and idle time",
        "api_fee_usd": 0,
        "limitations": ["Three repeated records give imprecise diagnostic agreement",
                       "Repeated scores are fresh calls but use the same model and deterministic settings",
                       "Agreement is not independent evidence of judgment validity",
                       "This sample is not an arm-ranking experiment"],
    }
    path = args.run / "validation_report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(json.dumps({"base_records": len(base), "evaluations": len(evaluations),
                      "stage_status_counts": summary["stage_status_counts"]}), flush=True)


if __name__ == "__main__":
    main()
