"""Freeze targeted pilot regression inputs for a versioned judge-prompt candidate."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    pack_path = root / "outputs/judging/qwen_quality_review/regression_cases.json"
    pack = json.loads(pack_path.read_bytes())
    source_manifest_path = root / "outputs/judging/pilot_inputs/manifest.json"
    source_manifest = json.loads(source_manifest_path.read_bytes())
    cases = pack["cases"]
    if len(cases) != 10 or len({(r["arm"], r["dataset"], r["question_id"]) for r in cases}) != 10:
        raise ValueError("Expected the ten documented regression records")
    baseline_path = root / "outputs/judging/qwen_validation_v1/manifest.json"
    baseline = json.loads(baseline_path.read_bytes())
    plan = {
        "scope": "Targeted pilot regression; changes on these selected cases are not an unbiased validity estimate",
        "inputs_sha256": source_manifest["inputs_sha256"],
        "regression_pack_sha256": digest(pack_path),
        "baseline_manifest_sha256": digest(baseline_path),
        "baseline_model_digest": baseline["model_digest"],
        "baseline_ollama_version": baseline["ollama_version"],
        "prompt_revision": "grounding_v2",
        "prompt_revision_module_sha256": digest(root / "scripts/judge_prompt_revisions.py"),
        "script_sha256": digest(Path(__file__)),
        "max_model_calls": 50,
        "positive_controls": ["base_003", "base_004"],
        "selection_policy": "Exactly the eight documented failure/ambiguity cases and two positive controls",
        "evaluation_policy": "Compare saved original outputs with fresh candidate outputs; independently adjudicate whether changes correct errors",
        "pending": ["Review candidate claims and evidence reasons", "Evaluate on fresh held-out pilot cases before protocol freeze"],
        "evaluations": [
            {"fixture_case": r["fixture_case"], "arm": r["arm"], "dataset": r["dataset"],
             "question_id": r["question_id"], "repeat_of": None, "repeat_number": 0}
            for r in cases
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(plan, indent=2) + "\n"
    if args.output.exists() and args.output.read_text() != content:
        raise ValueError("Existing different regression plan; use a new path")
    args.output.write_text(content)
    print("Frozen ten-record grounding_v2 plan with two positive controls.")


if __name__ == "__main__":
    main()
