"""Exercise fixture plumbing using a local HTTP mock, with no network calls."""
import os
os.environ["OPENAI_API_KEY"] = "offline-validation"
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
import asyncio
import argparse
import json
from pathlib import Path
import tempfile
import httpx
import run_qwen_judge_fixture as fixture
import io
def local_metadata(request, timeout=None):
    url = request if isinstance(request, str) else request.full_url
    if url.endswith("/api/tags"):
        data = {"models": [{"name": fixture.MODEL, "digest": "synthetic-model-digest"}]}
    elif url.endswith("/api/version"):
        data = {"version": "synthetic-offline"}
    else:
        data = {"template": "synthetic", "parameters": "num_ctx 8192", "details": {"quantization_level": "Q4_K_M"}}
    return io.BytesIO(json.dumps(data).encode())
fixture.urlopen = local_metadata

failure_pending = False

async def respond(request):
    global failure_pending
    if failure_pending:
        failure_pending = False
        return httpx.Response(503, json={"error": {"message": "Synthetic unavailable service",
                                                 "type": "server_error", "code": "synthetic_failure"}}, request=request)
    body = json.loads(request.content)
    if body.get("tools"):
        name = body["tools"][0]["function"]["name"]
        outputs = {
            "StatementGeneratorOutput": {"statements": ["Synthetic offline test statement."]},
            "NLIStatementOutput": {"statements": [{"statement": "Synthetic offline test statement.",
                                                  "reason": "Synthetic test verdict.", "verdict": 1}]},
            "ContextRecallOutput": {"classifications": [{"statement": "Synthetic reference statement.",
                                                        "reason": "Synthetic test attribution.", "attributed": 1}]},
        }
        assert name in outputs, name
        message = {"role": "assistant", "content": None, "tool_calls": [{
            "id": "offline-tool", "type": "function", "function": {"name": name, "arguments": json.dumps(outputs[name])}}]}
        finish = "tool_calls"
    elif body.get("response_format", {}).get("type") == "json_object":
        prompts = json.dumps(body["messages"])
        outputs = {
            "StatementGeneratorOutput": {"statements": ["Synthetic offline test statement."]},
            "NLIStatementOutput": {"statements": [{"statement": "Synthetic offline test statement.",
                                                  "reason": "Synthetic test verdict.", "verdict": 1}]},
            "ContextRecallOutput": {"classifications": [{"statement": "Synthetic reference statement.",
                                                        "reason": "Synthetic test attribution.", "attributed": 1}]},
        }
        name = next(name for name in outputs if name in prompts)
        message = {"role": "assistant", "content": json.dumps(outputs[name]), "refusal": None}
        finish = "stop"
    else:
        name = body["response_format"]["json_schema"]["name"]
        data = ({"can_construct": True, "claim": "Synthetic offline test claim.", "reason": "Synthetic."}
                if name == "Claim" else {"supported": True, "reason": "Synthetic."})
        message = {"role": "assistant", "content": json.dumps(data), "refusal": None}
        finish = "stop"
    return httpx.Response(200, json={
        "id": "offline-completion", "object": "chat.completion", "created": 1, "model": fixture.MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }, request=request)

OriginalClient = httpx.AsyncClient
class OfflineClient(OriginalClient):
    def __init__(self, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        super().__init__(*args, **kwargs)

fixture.httpx.AsyncClient = OfflineClient
output = Path(tempfile.mkdtemp(prefix="faithful-qwen-offline-test."))
args = argparse.Namespace(inputs=Path(os.environ.get("FAITHFUL_JUDGE_TEST_INPUTS",
                          str(Path(__file__).resolve().parents[1] / "outputs/judging/pilot_inputs"))),
                          prompt_revision="grounding_v2", request_timeout=600, max_calls=32,
                          output=output, retry_failed=False, prepare_only=False)
asyncio.run(fixture.run(args))
summary = json.loads((output / "summary.json").read_bytes())
assert len(summary["results"]) == 6
assert summary["stage_status_counts"] == {"completed": 20, "inapplicable": 2}, summary["stage_status_counts"]
assert summary["call_count"] == 26, summary["call_count"]
before = summary["call_count"]
asyncio.run(fixture.run(args))
assert json.loads((output / "summary.json").read_bytes())["call_count"] == before
failure_pending = True
failure_output = Path(tempfile.mkdtemp(prefix="faithful-qwen-offline-failure."))
failure_args = argparse.Namespace(inputs=args.inputs, output=failure_output, retry_failed=False, prepare_only=False,
                                  prompt_revision="grounding_v2", request_timeout=600, max_calls=32)
asyncio.run(fixture.run(failure_args))
failure_summary = json.loads((failure_output / "summary.json").read_bytes())
first = failure_summary["results"][0]["metrics"]["faithfulness"]
assert first["status"] == "failed" and first["value"] is None
assert failure_summary["stage_status_counts"]["failed"] == 1
failure_call = json.loads((failure_output / "calls/0001.json").read_bytes())
assert failure_call["http_status"] == 503
fixture.save(output / "offline_validation.json", {
    "validation_mode": "Synthetic local HTTP mock; no real judge scores",
    "fixtures": 6, "logged_mock_requests": before,
    "checks": ["faithfulness two-stage parsing", "reference-based context recall", "claim construction",
               "decisive support", "abstention and malformed inapplicability",
               "raw request and response capture", "resume skips completed stages",
               "HTTP failure preserved as missing without zero substitution"],
    "passed": True,
})
print("Offline mocked fixture and resume checks passed.", str(output), flush=True)
