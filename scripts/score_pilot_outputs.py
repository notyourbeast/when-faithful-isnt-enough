"""Reconcile completed pilot generations and score available benchmark labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

from transformers import PreTrainedTokenizerFast
from check_mistral_generation import parse_answer, score, user_message
from run_pilot_generation import ARMS, digest, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Prepared local corpus workspace")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    manifest_bytes = (args.run / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    config_hash = digest(json.dumps(manifest, sort_keys=True).encode())
    ledger_bytes = (root / "outputs/retrieval/pilot_input_reconciliation.json").read_bytes()
    assert digest(ledger_bytes) == manifest["reconciliation_sha256"]
    ledger = json.loads(ledger_bytes)
    tokenfile = root / "models/tokenizers/mistral.json"
    configfile = root / "models/tokenizers/mistral_tokenizer_config.json"
    assert digest(tokenfile.read_bytes()) == manifest["tokenizer_sha256"]
    assert digest(configfile.read_bytes()) == manifest["tokenizer_config_sha256"]
    assert digest(Path(__file__).with_name("check_mistral_generation.py").read_bytes()) == manifest["prompt_and_parser_sha256"]
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenfile),
        chat_template=json.loads(configfile.read_bytes())["chat_template"], bos_token="<s>", eos_token="</s>")
    bio_path = root / "data/raw/bioasq/BioASQ-training13b.zip"
    split = json.loads((root / "outputs/bioasq/alignment_full/eligibility_and_pilot.json").read_bytes())
    assert digest(bio_path.read_bytes()) == split["archive_sha256"]
    with zipfile.ZipFile(bio_path) as archive:
        bio = {r["id"]: r for r in json.load(archive.open("BioASQ-training13b/training13b.json"))["questions"]}
    pqa_path = root / "data/raw/pubmedqa/ori_pqal.json"
    pqa_manifest = json.loads((root / "outputs/pubmedqa/prepared/manifest.json").read_bytes())
    assert digest(pqa_path.read_bytes()) == pqa_manifest["input_sha256"]["pqa_l"]
    pqa = json.loads(pqa_path.read_bytes())
    expected = {}
    for arm in ARMS:
        payload = (root / f"outputs/retrieval/{arm}_full_pilot_contexts.json").read_bytes()
        assert digest(payload) == ledger["settings"][arm]["input_sha256"]
        for dataset, ds in json.loads(payload)["datasets"].items():
            for row in ds["queries"]:
                key = arm, dataset, row["question_id"]
                assert key not in expected
                expected[key] = row
    attempts, completed = [], {}
    for path in sorted(args.run.glob("items/*/attempt_*.json")):
        payload = path.read_bytes()
        row = json.loads(payload)
        key = row["arm"], row["dataset"], row["question_id"]
        assert key in expected and row["configuration_sha256"] == config_hash
        attempts.append({"path": str(path.relative_to(args.run)), "sha256": digest(payload), "status": row["status"]})
        if row["status"] != "completed":
            continue
        assert key not in completed, f"Multiple completed attempts for {key}"
        source = expected[key]
        assert (row["task"], row["pilot_stratum"]) == (source["task"], source["pilot_stratum"])
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": user_message(
            source["question"], source["context"], source["task"], "label_only")}],
            tokenize=False, add_generation_prompt=True)
        assert row["prompt"] == prompt and row["submitted_prompt"] == prompt.removeprefix("<s>")
        assert row["context_tokens"] == source["context_tokens"]
        assert row["prompt_tokens"] == len(tokenizer.encode(prompt, add_special_tokens=False))
        assert row["faithfulness_applicable"] == (row["arm"] != "r2")
        assert row["context_recall_applicable"] == (row["arm"] != "r2")
        raw = row["raw"]
        assert raw["done"] and raw["model"] == manifest["model"] and raw["eval_count"] <= manifest["options"]["num_predict"]
        parsed = parse_answer(raw["response"], row["task"])
        assert parsed == row["parsed"]
        reference, reason = None, None
        if row["dataset"] == "bioasq":
            original = bio[key[2]]
            assert original["body"] == source["question"] and original["type"] == row["task"]
            reference = original["exact_answer"]
            if (row["task"] == "factoid" and len(reference) != 1
                    and not all(isinstance(value, str) for value in reference)):
                reference, reason = None, "factoid_multiple_answer_groups_requires_protocol_decision"
        elif row["pilot_stratum"] == "pqa_l":
            assert pqa[key[2]]["QUESTION"] == source["question"]
            reference = pqa[key[2]]["final_decision"]
        else:
            reason = "unlabelled_pqa_u"
        benchmark = score(parsed, row["task"], reference) if reference is not None else None
        completed[key] = {
            "arm": key[0], "dataset": key[1], "question_id": key[2], "pilot_stratum": row["pilot_stratum"],
            "task": row["task"], "parsed": parsed, "benchmark": benchmark, "unscored_reason": reason,
            "finish_reason": raw.get("done_reason"), "generated_tokens": raw["eval_count"],
            "context_tokens": source["context_tokens"], "prompt_tokens": row["prompt_tokens"],
            "backend_prompt_tokens": raw.get("prompt_eval_count"), "wall_seconds": row["wall_seconds"],
            "gold_characters": source.get("gold_characters"), "covered_characters": source.get("covered_characters"),
        }
    assert len(expected) == 3000 and completed.keys() == expected.keys(), "Run is incomplete or has unexpected items"
    summaries = {}
    for arm in ARMS:
        summaries[arm] = {}
        for group in ("bioasq", "pqa_l", "pqa_u"):
            rows = [r for r in completed.values() if r["arm"] == arm and r["pilot_stratum"] == group]
            assert len(rows) == 100
            scored = [r for r in rows if r["benchmark"] is not None]
            summaries[arm][group] = {
                "completed": len(rows), "parse_status_counts": dict(Counter(r["parsed"]["status"] for r in rows)),
                "correctness_denominator": len(scored), "correct": sum(r["benchmark"]["correct"] for r in scored),
                "unscored_reasons": dict(Counter(r["unscored_reason"] for r in rows if r["benchmark"] is None)),
                "token_limit_finishes": sum(r["finish_reason"] == "length" for r in rows),
            }
    report = {"scope": "Descriptive pilot reconciliation and available-label benchmark scoring",
        "manifest_sha256": digest(manifest_bytes), "scorer_sha256": digest(Path(__file__).read_bytes()),
        "factoid_policy": "Flat lists are accepted strings for one answer; one nested synonym group is accepted; multiple nested groups remain unresolved",
        "reference_sha256": {"bioasq_archive": digest(bio_path.read_bytes()), "pqa_l": digest(pqa_path.read_bytes())},
        "expected": len(expected), "completed": len(completed), "failed_attempts": sum(a["status"] == "failed" for a in attempts),
        "limitations": ["PQA-U has no benchmark correctness label", "Multiple nested factoid answer groups require a protocol decision",
                         "Contradiction flags, judge scores and M1–M4 remain pending"],
        "summary": summaries, "attempts": attempts, "results": list(completed.values())}
    save(args.output, report)
    print(json.dumps({"completed": len(completed), "failed_attempts": report["failed_attempts"],
                      "summary": summaries}, indent=2), flush=True)


if __name__ == "__main__":
    main()
