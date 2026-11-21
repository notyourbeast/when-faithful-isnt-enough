"""Validate the ten prepared pilot settings and save their input checksums."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

output = Path(sys.argv[1])
arms = ("c1", "c2", "c3", "r0", "r1", "r2", "c1_top5", "c2_top5", "c3_top5", "c1_overlap")
baseline = None
summary = {}
corpus_hashes = None
for arm in arms:
    payload = (output / f"{arm}_full_pilot_contexts.json").read_bytes()
    report = json.loads(payload)
    if report["arm"] != arm:
        raise ValueError(f"Wrong arm in {arm}")
    if corpus_hashes is None:
        corpus_hashes = report["corpus_sha256"]
    if report["corpus_sha256"] != corpus_hashes:
        raise ValueError(f"Corpus checksum mismatch for {arm}")
    rows = {}
    coverage = Counter()
    for dataset, group in report["datasets"].items():
        for row in group["queries"]:
            key = (dataset, row["question_id"])
            if key in rows:
                raise ValueError(f"Duplicate question in {arm}: {key}")
            rows[key] = row
            if baseline is not None:
                original = baseline.get(key)
                if original is None or any(row[field] != original[field] for field in
                                           ("question", "task", "pilot_stratum")):
                    raise ValueError(f"Question pairing mismatch in {arm}: {key}")
            if arm == "r2":
                if (row["context"] or row["context_tokens"] or row["delivered"]
                        or row["faithfulness_applicable"] or row["context_recall_applicable"]):
                    raise ValueError("Invalid question-only input")
                continue
            expected_ranks = 5 if arm.endswith("_top5") else 50
            if arm != "r1" and [r["rank"] for r in row["rank_trace"]] != list(range(1, expected_ranks + 1)):
                raise ValueError(f"Incomplete ranking for {arm}: {key}")
            if not arm.endswith("_top5") and not 0 <= row["context_tokens"] <= 1024:
                raise ValueError(f"Context budget exceeded in {arm}")
            covered, total = row["covered_characters"], row["gold_characters"]
            if not 0 <= covered <= total or total <= 0:
                raise ValueError(f"Invalid evidence coverage for {arm}")
            if baseline is not None and total != baseline[key]["gold_characters"]:
                raise ValueError(f"Gold denominator mismatch for {arm}")
            coverage["zero" if covered == 0 else "full" if covered == total else "partial"] += 1
            for item in row["delivered"]:
                lo, hi = item["context_span"]
                source = item["source"]
                if not 0 <= lo < hi <= len(row["context"]) or hi - lo != source["end"] - source["start"]:
                    raise ValueError(f"Invalid delivered offsets for {arm}")
            if arm == "c1_overlap":
                spans = [item["source"] for item in row["delivered"]]
                for i, a in enumerate(spans):
                    for b in spans[i + 1:]:
                        if ((a["pmid"], a["field"]) == (b["pmid"], b["field"])
                                and max(a["start"], b["start"]) < min(a["end"], b["end"])):
                            raise ValueError("Delivered overlap was not merged")
    if Counter(r["pilot_stratum"] for r in rows.values()) != {"bioasq": 100, "pqa_l": 100, "pqa_u": 100}:
        raise ValueError(f"Wrong pilot strata in {arm}")
    if baseline is None:
        baseline = rows
    if rows.keys() != baseline.keys():
        raise ValueError(f"Different question IDs for {arm}")
    summary[arm] = {
        "input_sha256": hashlib.sha256(payload).hexdigest(),
        "questions": len(rows),
        "max_context_tokens": max(r["context_tokens"] for r in rows.values()),
        "coverage": dict(coverage) if arm != "r2" else None,
    }
result = {"scope": "Prepared pilot inputs, before generation and judging",
          "corpus_sha256": corpus_hashes, "settings": summary}
path = output / "pilot_input_reconciliation.json"
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(result, indent=2) + "\n")
temporary.replace(path)
for arm, data in summary.items():
    print(arm, data["questions"], data["coverage"])
