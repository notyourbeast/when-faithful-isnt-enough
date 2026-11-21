"""Prepare offline OpenAI Batch inputs for a paired pilot judge comparison."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

MODEL = "gpt-4.1-mini-2025-04-14"
VARIANTS = ("original", "grounding_v2")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_requests(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def item(identifier, body):
    body = deepcopy(body)
    body["model"] = MODEL
    body["store"] = False
    if body.pop("stream", False):
        raise ValueError("Batch requests must be non-streaming")
    allowed = {"model", "messages", "max_tokens", "response_format", "seed", "temperature", "top_p", "store"}
    if set(body) - allowed or body.get("temperature") != 0 or body.get("seed") != 13:
        raise ValueError("Unexpected request settings")
    return {"custom_id": identifier, "method": "POST", "url": "/v1/chat/completions", "body": body}


def prepare_first(args):
    import tiktoken
    source = args.holdout
    plan = json.loads((source / "plan.json").read_bytes())
    expected = {r["fixture_case"] for r in plan["evaluations"]}
    requests, items, templates, sources = [], {}, {}, {}
    proxy_requests = []
    for variant in VARIANTS:
        folder = source / variant
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if manifest["model_digest"] != plan["baseline_model_digest"]:
            raise ValueError("Unexpected source model")
        if variant == "grounding_v2" and manifest["prompt_revision_module_sha256"] != sha(args.revision_module):
            raise ValueError("Candidate instructions differ from the saved Qwen run")
        selected = {r["fixture_case"]: r for r in json.loads((folder / "selected_inputs.json").read_bytes())}
        if selected.keys() != expected:
            raise ValueError("Source rows differ from frozen holdout")
        sources[variant] = selected
        first, nli, support = {}, None, None
        for file in sorted((folder / "calls").glob("*.json")):
            call = json.loads(file.read_bytes())
            if call["fixture_case"] not in expected:
                raise ValueError("Unexpected source call")
            body = call["request"]
            proxy_requests.append((body, call.get("response", {})))
            stage = call["stage"]
            parsed = call.get("parsed", {})
            if stage == "faithfulness":
                statements = parsed.get("statements")
                if isinstance(statements, list) and statements and isinstance(statements[0], str):
                    stage = "statement_generation"
                elif isinstance(statements, list) and statements and isinstance(statements[0], dict):
                    nli = body
                    continue
                else:
                    raise ValueError("Unrecognised faithfulness stage")
            elif stage == "decisive_support":
                support = body
                continue
            if stage not in ("statement_generation", "context_recall", "claim"):
                raise ValueError("Unexpected source stage")
            key = call["fixture_case"], stage
            if key in first:
                raise ValueError("Multiple source requests require explicit selection")
            first[key] = (body, sha(file))
        if nli is None or support is None:
            raise ValueError("Missing dependent-stage request template")
        templates[variant] = {"nli": nli, "support": support,
                              "nli_util_sha256": manifest["faithfulness_prompts_sha256"]}
        for case in sorted(expected):
            stages = ["statement_generation", "context_recall"]
            if selected[case]["parsed"]["status"] == "answer":
                stages.append("claim")
            for stage in stages:
                body, source_hash = first[case, stage]
                identifier = f"{variant}:{case}:{stage}"
                requests.append(item(identifier, body))
                items[identifier] = {"variant": variant, "case": case, "stage": stage,
                                     "source_call_sha256": source_hash}
    if sources["original"] != sources["grounding_v2"]:
        raise ValueError("Paired source inputs differ")
    args.output.mkdir(parents=True)
    write_requests(args.output / "stage1_requests.jsonl", requests)
    save(args.output / "request_index.json", items)
    save(args.output / "stage2_templates.json", templates)
    save(args.output / "selected_inputs.json", sources["original"])
    encoder = tiktoken.get_encoding("o200k_base")
    input_proxy = output_proxy = 0
    for body, response in proxy_requests:
        input_proxy += sum(len(encoder.encode(str(m["content"]))) + 4 for m in body["messages"]) + 3
        input_proxy += len(encoder.encode(json.dumps(body.get("response_format", {}))))
        if response.get("choices"):
            output_proxy += len(encoder.encode(response["choices"][0]["message"].get("content") or ""))
    report = {
        "status": "Prepared locally; no uploads or API calls",
        "scope": "Independent judge on 30 frozen pilot records under both prompt variants; main-study subset remains undecided",
        "model": MODEL, "stage1_requests": len(requests), "maximum_stage2_requests": 112,
        "dependency_policy": "Stage 2 uses fresh OpenAI statements and constructed claims, never Qwen intermediate judgments",
        "source_plan_sha256": sha(source / "plan.json"), "script_sha256": sha(Path(__file__)),
        "source_summary_sha256": {v: sha(source / v / "summary.json") for v in VARIANTS},
        "files_sha256": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()},
        "source_instruction_module_sha256": sha(args.revision_module),
        "source_instruction_module": str(args.revision_module.resolve()),
        "cost_proxy": {"approx_input_tokens": input_proxy, "approx_output_tokens": output_proxy,
                       "estimated_batch_usd": (input_proxy * .20 + output_proxy * .80) / 1_000_000,
                       "method": "Approximate OpenAI tokenisation of saved Qwen request/response text; fresh OpenAI output lengths can differ",
                       "batch_input_per_million": .20, "batch_output_per_million": .80,
                       "price_source": "https://developers.openai.com/api/docs/models/gpt-4.1-mini"},
        "pending": ["API credit and authorisation for this 30-record external comparison",
                    "Upload and execute stage 1", "Build stage 2 from downloaded OpenAI results",
                    "Execute stage 2 and reconcile scores and missingness"],
    }
    save(args.output / "manifest.json", report)
    print(json.dumps({"stage1_requests": len(requests), "maximum_stage2_requests": 112,
                      "estimated_batch_usd_proxy": report["cost_proxy"]["estimated_batch_usd"]}))


def prepare_second(args):
    from importlib.util import module_from_spec, spec_from_file_location
    from ragas.metrics.collections.faithfulness.util import NLIStatementInput, NLIStatementPrompt
    import inspect
    prepared = args.prepared
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    for name, expected in manifest["files_sha256"].items():
        if sha(prepared / name) != expected:
            raise ValueError("Prepared inputs changed")
    index = json.loads((prepared / "request_index.json").read_bytes())
    templates = json.loads((prepared / "stage2_templates.json").read_bytes())
    selected = json.loads((prepared / "selected_inputs.json").read_bytes())
    module_path = Path(manifest["source_instruction_module"])
    if sha(module_path) != manifest["source_instruction_module_sha256"]:
        raise ValueError("Candidate prompt module changed")
    spec = spec_from_file_location("frozen_judge_revision", module_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    util_path = Path(inspect.getfile(NLIStatementPrompt))
    if any(sha(util_path) != t["nli_util_sha256"] for t in templates.values()):
        raise ValueError("Installed RAGAS NLI definition differs from the source run")
    outputs, failures = {}, {}
    for row in load_rows(args.results):
        identifier = row["custom_id"]
        if identifier not in index or identifier in outputs or identifier in failures:
            raise ValueError("Unexpected or duplicate result")
        response = row.get("response") or {}
        body = response.get("body") or {}
        if response.get("status_code") != 200:
            failures[identifier] = {"reason": "request_failed", "raw_result": row}
            continue
        if body.get("model") != MODEL:
            raise ValueError("Judge snapshot differs")
        choice = body["choices"][0]
        if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
            failures[identifier] = {"reason": "incomplete_or_refused", "raw_result": row}
            continue
        try:
            parsed = json.loads(choice["message"]["content"])
        except (TypeError, json.JSONDecodeError):
            failures[identifier] = {"reason": "invalid_json", "raw_result": row}
            continue
        outputs[identifier] = parsed
    requests, dependencies, missing = [], {}, dict(failures)
    for variant in VARIANTS:
        prompt = NLIStatementPrompt()
        if variant == "grounding_v2":
            prompt.instruction += "\n\n" + module.NLI_RULES
        for case, row in sorted(selected.items()):
            for stage in ("statement_generation", "claim"):
                identifier = f"{variant}:{case}:{stage}"
                if identifier not in index:
                    continue
                parsed = outputs.get(identifier)
                if parsed is None:
                    missing.setdefault(identifier, {"reason": "no_successful_result"})
                    continue
                body = deepcopy(templates[variant]["nli" if stage == "statement_generation" else "support"])
                if stage == "statement_generation":
                    statements = parsed.get("statements")
                    if not isinstance(statements, list) or any(not isinstance(s, str) or not s.strip() for s in statements):
                        missing[identifier] = {"reason": "invalid_statement_list"}
                        continue
                    if not statements:
                        missing[identifier] = {"reason": "no_evaluable_statements"}
                        continue
                    content = prompt.to_string(NLIStatementInput(context=row["context"], statements=statements))
                    target = "faithfulness_nli"
                else:
                    if parsed.get("can_construct") is False:
                        missing[identifier] = {"reason": "claim_not_constructed"}
                        continue
                    if parsed.get("can_construct") is not True or not isinstance(parsed.get("claim"), str) or not parsed["claim"].strip():
                        missing[identifier] = {"reason": "invalid_constructed_claim"}
                        continue
                    content = json.dumps({"claim": parsed["claim"], "context": row["context"]})
                    target = "decisive_support"
                users = [m for m in body["messages"] if m["role"] == "user"]
                if len(users) != 1:
                    raise ValueError("Unexpected template message structure")
                users[0]["content"] = content
                target_id = f"{variant}:{case}:{target}"
                requests.append(item(target_id, body))
                dependencies[target_id] = identifier
    args.output.mkdir(parents=True)
    write_requests(args.output / "stage2_requests.jsonl", requests)
    save(args.output / "dependencies.json", dependencies)
    save(args.output / "stage1_missing.json", missing)
    save(args.output / "manifest.json", {
        "status": "Stage 2 prepared from fresh independent judge outputs; no API calls",
        "model": MODEL, "stage1_results_sha256": sha(args.results),
        "stage1_manifest_sha256": sha(prepared / "manifest.json"),
        "requests": len(requests), "missing_or_failed_dependencies": len(missing),
        "context_recall_results": "Retained in stage-1 raw results; validate and score during reconciliation",
    })
    print(json.dumps({"stage2_requests": len(requests), "missing_dependencies": len(missing)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    first = commands.add_parser("stage1")
    first.add_argument("--holdout", type=Path, required=True)
    first.add_argument("--revision-module", type=Path, required=True)
    first.add_argument("--output", type=Path, required=True)
    second = commands.add_parser("stage2")
    second.add_argument("--prepared", type=Path, required=True)
    second.add_argument("--results", type=Path, required=True)
    second.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve the frozen files and use a new directory")
    if args.stage == "stage1":
        prepare_first(args)
    else:
        prepare_second(args)


if __name__ == "__main__":
    main()
