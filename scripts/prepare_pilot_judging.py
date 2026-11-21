"""Prepare source-linked pilot inputs for proposal-specified judge measurements."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

from run_pilot_generation import ARMS, digest, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    scores_bytes = args.scores.read_bytes()
    scores = json.loads(scores_bytes)
    manifest_bytes = (args.run / "manifest.json").read_bytes()
    assert digest(manifest_bytes) == scores["manifest_sha256"]
    ledger = json.loads((root / "outputs/retrieval/pilot_input_reconciliation.json").read_bytes())
    sources = {}
    input_hashes = {}
    for arm in ARMS:
        payload = (root / f"outputs/retrieval/{arm}_full_pilot_contexts.json").read_bytes()
        input_hashes[arm] = digest(payload)
        assert input_hashes[arm] == ledger["settings"][arm]["input_sha256"]
        for ds, group in json.loads(payload)["datasets"].items():
            for row in group["queries"]:
                sources[arm, ds, row["question_id"]] = row
    archive_path = root / "data/raw/bioasq/BioASQ-training13b.zip"
    assert digest(archive_path.read_bytes()) == scores["reference_sha256"]["bioasq_archive"]
    with zipfile.ZipFile(archive_path) as archive:
        bio = {r["id"]: r for r in json.load(archive.open("BioASQ-training13b/training13b.json"))["questions"]}
    pqa = {}
    reference_hashes = {"bioasq_archive": digest(archive_path.read_bytes())}
    pqa_manifest = json.loads((root / "outputs/pubmedqa/prepared/manifest.json").read_bytes())
    for group, filename in (("pqa_l", "ori_pqal.json"), ("pqa_u", "ori_pqau.json")):
        payload = (root / "data/raw/pubmedqa" / filename).read_bytes()
        reference_hashes[group] = digest(payload)
        assert reference_hashes[group] == pqa_manifest["input_sha256"][group]
        pqa[group] = json.loads(payload)
    scoring = {(r["arm"], r["dataset"], r["question_id"]): r for r in scores["results"]}
    records, excluded = [], []
    for attempt in scores["attempts"]:
        if attempt["status"] != "completed":
            continue
        path = args.run / attempt["path"]
        payload = path.read_bytes()
        assert digest(payload) == attempt["sha256"]
        generation = json.loads(payload)
        key = generation["arm"], generation["dataset"], generation["question_id"]
        if key[0] == "r2":
            excluded.append(key)
            continue
        source = sources[key]
        result = scoring[key]
        if key[1] == "bioasq":
            original = bio[key[2]]
            assert original["body"] == source["question"]
            raw_reference = original["ideal_answer"]
            reference = raw_reference if isinstance(raw_reference, str) else "\n\n".join(raw_reference)
        else:
            original = pqa[source["pilot_stratum"]][key[2]]
            assert original["QUESTION"] == source["question"]
            raw_reference = reference = original["LONG_ANSWER"]
        assert isinstance(reference, str) and reference.strip()
        parsed = result["parsed"]
        context_identity = digest(json.dumps({
            "question": source["question"], "context": source["context"], "reference": reference
        }, ensure_ascii=False, sort_keys=True).encode())
        records.append({
            "arm": key[0], "dataset": key[1], "question_id": key[2],
            "pilot_stratum": source["pilot_stratum"], "task": source["task"],
            "question": source["question"], "context": source["context"],
            "response": generation["raw"]["response"], "parsed": parsed,
            "reference": reference, "reference_original": raw_reference,
            "reference_field": "ideal_answer" if key[1] == "bioasq" else "LONG_ANSWER",
            "generation_attempt": attempt["path"], "generation_sha256": attempt["sha256"],
            "retrieval_report_sha256": input_hashes[key[0]],
            "context_reference_input_sha256": context_identity,
            "faithfulness_input": "full response including explanation and final answer",
            "decisive_answer_support_eligible": parsed["status"] == "answer",
            "decisive_claim": None,
        })
    assert len(records) == 2700 and len(excluded) == 300
    counts = Counter(r["arm"] for r in records)
    assert all(counts[arm] == 300 for arm in ARMS if arm != "r2")
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = args.output / "inputs.jsonl"
    temporary = data_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        for row in records:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(data_path)
    report = {
        "status": "inputs prepared; judge execution pending",
        "proposal_model": "gpt-4.1-mini-2025-04-14", "temperature": 0,
        "input_count": len(records), "excluded_r2": len(excluded), "by_arm": dict(counts),
        "decisive_answer_support_eligible": sum(r["decisive_answer_support_eligible"] for r in records),
        "scores_sha256": digest(scores_bytes), "run_manifest_sha256": digest(manifest_bytes),
        "inputs_sha256": digest(data_path.read_bytes()), "script_sha256": digest(Path(__file__).read_bytes()),
        "reference_sha256": reference_hashes,
        "reference_policy": "Preserve all BioASQ ideal-answer entries in source order, separated by two newlines; PubMedQA LONG_ANSWER unchanged",
        "pending": ["Pin and validate RAGAS release and prompts", "Define decisive-answer declarative-claim construction",
                    "Define judge failure and retry rules", "Run small judge fixture and measure cost before full judging"],
        "context_identity_policy": "Input identity only; execution cache additionally requires judge configuration and prompt hashes",
    }
    save(args.output / "manifest.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
