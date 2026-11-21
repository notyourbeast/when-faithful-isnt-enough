"""Verify independent-judge dependencies with synthetic local batch results."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["RAGAS_DO_NOT_TRACK"] = "true"
from prepare_independent_judge_batch import prepare_second


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/judging/independent_batch_v1")
    args = parser.parse_args()
    index = json.loads((args.prepared / "request_index.json").read_bytes())
    assert len(index) == 172
    responses = []
    for identifier, specification in index.items():
        stage = specification["stage"]
        if stage == "statement_generation":
            content = {"statements": [] if identifier == "original:holdout_001:statement_generation"
                       else ["INDEPENDENT_STATEMENT_" + identifier]}
        elif stage == "claim":
            content = {"can_construct": identifier != "original:holdout_002:claim",
                       "claim": "INDEPENDENT_CLAIM_" + identifier, "reason": "Synthetic plumbing check"}
        else:
            content = {"classifications": [{"statement": "synthetic reference", "reason": "synthetic", "attributed": 1}]}
        response = {"status_code": 200, "body": {
            "model": "gpt-4.1-mini-2025-04-14",
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}]}}
        if identifier == "original:holdout_003:context_recall":
            response = {"status_code": 429, "body": {"error": {"code": "synthetic_test_error"}}}
        responses.append({"custom_id": identifier, "response": response})
    with TemporaryDirectory(prefix="independent-batch-offline.") as temporary:
        folder = Path(temporary)
        results = folder / "stage1.jsonl"
        with results.open("w") as stream:
            for row in reversed(responses):
                stream.write(json.dumps(row) + "\n")
        output = folder / "stage2"
        prepare_second(argparse.Namespace(prepared=args.prepared, results=results, output=output))
        manifest = json.loads((output / "manifest.json").read_bytes())
        assert manifest["requests"] == 110 and manifest["missing_or_failed_dependencies"] == 3
        with (output / "stage2_requests.jsonl").open() as stream:
            requests = [json.loads(line) for line in stream]
        assert len({r["custom_id"] for r in requests}) == 110
        for row in requests:
            assert row["body"]["model"] == "gpt-4.1-mini-2025-04-14"
            text = json.dumps(row["body"]["messages"])
            marker = "INDEPENDENT_STATEMENT_" if row["custom_id"].endswith("faithfulness_nli") else "INDEPENDENT_CLAIM_"
            assert marker in text
        ids = {r["custom_id"] for r in requests}
        assert "original:holdout_001:faithfulness_nli" not in ids
        assert "original:holdout_002:decisive_support" not in ids
        duplicate = folder / "duplicate.jsonl"
        duplicate.write_text(results.read_text() + json.dumps(responses[0]) + "\n")
        try:
            prepare_second(argparse.Namespace(prepared=args.prepared, results=duplicate, output=folder / "invalid"))
        except ValueError as error:
            assert "duplicate" in str(error)
        else:
            raise AssertionError("Duplicate results were accepted")
    print("Offline dependency, missingness, shuffled-order and duplicate-result checks passed.")


if __name__ == "__main__":
    main()
