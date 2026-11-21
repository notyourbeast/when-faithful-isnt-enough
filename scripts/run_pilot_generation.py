"""Run resumable Mistral generation on verified reserved pilot inputs."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
from urllib.parse import urlsplit

from transformers import PreTrainedTokenizerFast
from check_mistral_generation import (
    MODEL, MODEL_DIGEST, OPTIONS, TOKENIZER_HASH, TOKENIZER_REVISION,
    parse_answer, request_json, user_message,
)

ARMS = ("c1", "c2", "c3", "r0", "r1", "r2", "c1_top5", "c2_top5", "c3_top5", "c1_overlap")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        import os
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--ollama", default="http://127.0.0.1:11436")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-items", type=int, help="Maximum new calls in this invocation")
    parser.add_argument("--retry-failed", action="store_true", help="Retry failed items once per invocation")
    args = parser.parse_args()
    if args.max_items is not None and args.max_items < 1:
        parser.error("--max-items must be positive")
    base = args.ollama.rstrip("/")
    endpoint = urlsplit(base)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"
            or endpoint.username or endpoint.path or endpoint.query or endpoint.fragment):
        parser.error("Use a local HTTP endpoint at 127.0.0.1")
    root = args.project
    inputs = root / "outputs/retrieval"
    ledger_bytes = (inputs / "pilot_input_reconciliation.json").read_bytes()
    ledger = json.loads(ledger_bytes)
    tokenizer_bytes = (root / "models/tokenizers/mistral.json").read_bytes()
    if digest(tokenizer_bytes) != TOKENIZER_HASH:
        raise ValueError("Pinned Mistral tokenizer checksum mismatch")
    config_bytes = (root / "models/tokenizers/mistral_tokenizer_config.json").read_bytes()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(root / "models/tokenizers/mistral.json"),
        chat_template=json.loads(config_bytes)["chat_template"], bos_token="<s>", eos_token="</s>",
    )
    cases = []
    for arm in dict.fromkeys(args.arms):
        payload = (inputs / f"{arm}_full_pilot_contexts.json").read_bytes()
        if digest(payload) != ledger["settings"][arm]["input_sha256"]:
            raise ValueError(f"Input changed since reconciliation: {arm}")
        for dataset, group in json.loads(payload)["datasets"].items():
            for row in group["queries"]:
                content = user_message(row["question"], row["context"], row["task"], "label_only")
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
                tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                if tokens + OPTIONS["num_predict"] > OPTIONS["num_ctx"]:
                    raise ValueError(f"Prompt exceeds model capacity: {arm}/{row['question_id']}")
                cases.append((arm, dataset, row, prompt, tokens))
    version = request_json(base, "/api/version")["version"]
    installed = request_json(base, "/api/tags")["models"]
    if not any(m["name"] == MODEL and m["digest"] == MODEL_DIGEST for m in installed):
        raise ValueError("Pinned Mistral model is unavailable")
    configuration = {
        "model": MODEL, "model_digest": MODEL_DIGEST, "quantisation": "Q4_K_M",
        "options": OPTIONS, "engine": "Ollama", "engine_version": version,
        "platform": platform.platform(), "tokenizer_revision": TOKENIZER_REVISION,
        "tokenizer_sha256": TOKENIZER_HASH, "tokenizer_config_sha256": digest(config_bytes),
        "reconciliation_sha256": digest(ledger_bytes),
        "runner_sha256": digest(Path(__file__).read_bytes()),
        "prompt_and_parser_sha256": digest(Path(__file__).with_name("check_mistral_generation.py").read_bytes()),
        "prompt_variant": "label_only", "scope": "Reserved pilot only",
        "bos_handling": "Ollama adds BOS; remove the template BOS from submitted text",
    }
    config_hash = digest(json.dumps(configuration, sort_keys=True).encode())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != configuration:
                raise ValueError("Run configuration changed; use a new output directory")
        else:
            save(manifest, configuration)
        counts = {"selected": len(cases), "previously_completed": 0, "previously_failed": 0,
                  "new_completed": 0, "new_failed": 0, "not_attempted": 0}
        calls = 0
        for arm, dataset, row, prompt, tokens in cases:
            key = digest(json.dumps([arm, dataset, row["question_id"]]).encode())
            folder = args.output / "items" / key
            folder.mkdir(parents=True, exist_ok=True)
            attempts = sorted(folder.glob("attempt_*.json"))
            previous = [json.loads(path.read_bytes()) for path in attempts]
            if any(a["configuration_sha256"] != config_hash or a["prompt"] != prompt for a in previous):
                raise ValueError("Saved attempt does not match current input or configuration")
            if any(a["status"] == "completed" for a in previous):
                counts["previously_completed"] += 1
                continue
            if previous and not args.retry_failed:
                counts["previously_failed"] += 1
                continue
            if args.max_items is not None and calls >= args.max_items:
                counts["not_attempted"] += 1
                continue
            record = {
                "configuration_sha256": config_hash, "arm": arm, "dataset": dataset,
                "question_id": row["question_id"], "task": row["task"],
                "submitted_prompt": prompt.removeprefix(tokenizer.bos_token),
                "pilot_stratum": row["pilot_stratum"], "prompt": prompt, "prompt_tokens": tokens,
                "context_tokens": row["context_tokens"], "faithfulness_applicable": arm != "r2",
                "context_recall_applicable": arm != "r2",
                "started_utc": datetime.now(timezone.utc).isoformat(), "attempt": len(attempts) + 1,
            }
            start = perf_counter()
            try:
                raw = request_json(base, "/api/generate", {
                    "model": MODEL, "prompt": record["submitted_prompt"], "raw": True, "stream": False,
                    "options": OPTIONS, "keep_alive": "5m",
                })
                record["raw"] = raw
                if not raw.get("done") or not isinstance(raw.get("response"), str):
                    raise ValueError("Incomplete generation response")
                if raw.get("eval_count", 0) > OPTIONS["num_predict"]:
                    raise ValueError("Generation exceeds token limit")
                if raw.get("model") != MODEL:
                    raise ValueError("Generation returned a different model")
                record.update(status="completed", parsed=parse_answer(raw["response"], row["task"]))
                counts["new_completed"] += 1
            except Exception as error:
                record.update(status="failed", error_type=type(error).__name__, error=str(error))
                counts["new_failed"] += 1
            record["wall_seconds"] = perf_counter() - start
            save(folder / f"attempt_{len(attempts) + 1:04d}.json", record)
            calls += 1
            print(arm, dataset, row["question_id"], record["status"], flush=True)
        save(args.output / "latest_invocation.json", counts)
        print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
