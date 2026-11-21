"""Repeat the saved four-question C1 prompt comparison with corrected BOS handling."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter
import zipfile

from transformers import PreTrainedTokenizerFast
from check_mistral_generation import (
    MODEL, MODEL_DIGEST, OPTIONS, TOKENIZER_HASH,
    parse_answer, request_json, score, user_message,
)
from run_pilot_generation import save

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--ollama", default="http://127.0.0.1:11436")
    args = parser.parse_args()
    root = args.project
    base = args.ollama.rstrip("/")
    if base != "http://127.0.0.1:11436":
        parser.error("Use the established local endpoint http://127.0.0.1:11436")
    output = root / "outputs/generation/mistral_prompt_bos_recheck.json"
    original_path = root / "outputs/generation/mistral_pilot_fresh_c1.json"
    previous = json.loads(original_path.read_bytes())
    label_path = root / "outputs/generation/mistral_pilot_fresh_c1_label_only.json"
    previous_label = json.loads(label_path.read_bytes())
    contexts_path = root / "outputs/retrieval/c1_full_pilot_contexts.json"
    contexts = json.loads(contexts_path.read_bytes())
    by_id = {(ds, row["question_id"]): row for ds, group in contexts["datasets"].items()
             for row in group["queries"]}
    tokenfile = root / "models/tokenizers/mistral.json"
    configfile = root / "models/tokenizers/mistral_tokenizer_config.json"
    if sha(tokenfile) != TOKENIZER_HASH:
        raise ValueError("Wrong tokenizer")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenfile),
        chat_template=json.loads(configfile.read_bytes())["chat_template"], bos_token="<s>", eos_token="</s>")
    with zipfile.ZipFile(root / "data/raw/bioasq/BioASQ-training13b.zip") as archive:
        bio = {r["id"]: r for r in json.load(archive.open("BioASQ-training13b/training13b.json"))["questions"]}
    pqa = json.loads((root / "data/raw/pubmedqa/ori_pqal.json").read_bytes())
    version = request_json(base, "/api/version")["version"]
    tags = request_json(base, "/api/tags")["models"]
    if not any(r["name"] == MODEL and r["digest"] == MODEL_DIGEST for r in tags):
        raise ValueError("Pinned model missing")
    for report in (previous, previous_label):
        if (report["ollama_model_digest"], report["options"], report["engine_version"],
            report["tokenizer_config_sha256"]) != (MODEL_DIGEST, OPTIONS, version, sha(configfile)):
            raise ValueError("Earlier comparison runtime differs")
    config = {"model": MODEL, "model_digest": MODEL_DIGEST, "options": OPTIONS,
        "engine_version": version, "tokenizer_config_sha256": sha(configfile),
        "original_comparison_sha256": sha(original_path), "label_comparison_sha256": sha(label_path),
        "contexts_sha256": sha(contexts_path), "script_sha256": sha(Path(__file__)),
        "prompt_parser_sha256": sha(Path(__file__).with_name("check_mistral_generation.py")),
        "bos_handling": "Remove template BOS from submitted text; Ollama supplies BOS"}
    label_rows = {(r["dataset"], r["question_id"]): r for r in previous_label["results"]}
    cases = []
    for old in previous["results"]:
        key = old["dataset"], old["question_id"]
        row = by_id[key]
        if old["arm"] != "c1" or old["task"] != row["task"]:
            raise ValueError("Comparison question differs")
        reference = bio[key[1]]["exact_answer"] if key[0] == "bioasq" else pqa[key[1]]["final_decision"]
        for variant in ("original", "label_only"):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_message(row["question"], row["context"], row["task"], variant)}],
                tokenize=False, add_generation_prompt=True)
            prior = old if variant == "original" else label_rows[key]
            if prompt != prior["prompt"] or not prompt.startswith(tokenizer.bos_token):
                raise ValueError("Prior prompt or context differs")
            n = len(tokenizer.encode(prompt, add_special_tokens=False))
            if n + OPTIONS["num_predict"] > OPTIONS["num_ctx"]:
                raise ValueError("Prompt exceeds capacity")
            cases.append((key, row, variant, prompt, n, reference))
    if len(cases) != 8 or len({key for key, *_ in cases}) != 4:
        raise ValueError("Expected exactly four paired questions")
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = {"scope": "Four previously compared reserved C1 pilot questions, corrected BOS",
                  "configuration": config, "results": []}
        if output.exists():
            report = json.loads(output.read_bytes())
            if report["configuration"] != config:
                raise ValueError("Changed comparison configuration")
        done = {(r["dataset"], r["question_id"], r["variant"]) for r in report["results"]}
        print("Verified identical prior prompts, contexts, model and engine for four questions", flush=True)
        for (dataset, qid), row, variant, prompt, n, reference in cases:
            if (dataset, qid, variant) in done:
                continue
            submitted = prompt.removeprefix(tokenizer.bos_token)
            start = perf_counter()
            raw = request_json(base, "/api/generate", {"model": MODEL, "prompt": submitted,
                "raw": True, "stream": False, "options": OPTIONS, "keep_alive": "5m"})
            if not raw.get("done") or raw.get("model") != MODEL or raw.get("eval_count", 0) > 256:
                raise ValueError("Incomplete or wrong-model generation")
            parsed = parse_answer(raw["response"], row["task"])
            result = {"dataset": dataset, "question_id": qid, "task": row["task"], "variant": variant,
                "prompt": prompt, "submitted_prompt": submitted, "prompt_tokens": n,
                "raw": raw, "parsed": parsed, "benchmark": score(parsed, row["task"], reference),
                "wall_seconds": perf_counter() - start, "completed_utc": datetime.now(timezone.utc).isoformat()}
            report["results"].append(result)
            save(output, report)
            print(dataset, qid, variant, parsed["status"], result["benchmark"]["correct"], flush=True)
        report["summary"] = {}
        for variant in ("original", "label_only"):
            rows = [r for r in report["results"] if r["variant"] == variant]
            report["summary"][variant] = {
                "questions": len(rows), "status_counts": dict(Counter(r["parsed"]["status"] for r in rows)),
                "correct": sum(r["benchmark"]["correct"] for r in rows),
                "total_seconds": sum(r["wall_seconds"] for r in rows)}
        save(output, report)
        print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
