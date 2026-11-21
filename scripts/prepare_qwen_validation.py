"""Freeze a broader pilot-only Qwen validation plan without using judge outcomes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ARMS = ("c1", "c2", "c3", "r0", "r1", "c1_top5", "c2_top5", "c3_top5", "c1_overlap")
SEED = 13


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def rank(text):
    return fingerprint(f"{SEED}|{text}".encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--previous-fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = (args.inputs / "inputs.jsonl").read_bytes()
    manifest = json.loads((args.inputs / "manifest.json").read_bytes())
    if fingerprint(payload) != manifest["inputs_sha256"]:
        raise ValueError("Judge inputs changed")
    rows = [json.loads(line) for line in payload.decode().split("\n") if line]
    previous_bytes = args.previous_fixture.read_bytes()
    previous = json.loads(previous_bytes)
    excluded = {(r["dataset"], r["question_id"]) for r in previous}
    used = set()
    base = []
    for group, extra in (("bioasq", "c1"), ("pqa_l", "c2"), ("pqa_u", "c3")):
        slots = sorted([*ARMS, extra], key=lambda arm: rank(group + "|" + arm))
        for slot, arm in enumerate(slots):
            task = ("factoid" if slot % 2 == 0 else "yesno") if group == "bioasq" else "pubmedqa"
            candidates = [r for r in rows if r["arm"] == arm and r["pilot_stratum"] == group
                          and r["task"] == task and (r["dataset"], r["question_id"]) not in excluded | used]
            selected = min(candidates, key=lambda r: rank(group + "|" + arm + "|" + task + "|" + r["question_id"]))
            used.add((selected["dataset"], selected["question_id"]))
            base.append({"fixture_case": f"base_{len(base) + 1:03d}", "arm": arm, "dataset": selected["dataset"],
                         "question_id": selected["question_id"], "pilot_stratum": group, "task": task,
                         "repeat_of": None, "repeat_number": 0})
    assert len(base) == 30 and len(used) == 30
    assert Counter(r["pilot_stratum"] for r in base) == {"bioasq": 10, "pqa_l": 10, "pqa_u": 10}
    assert Counter(r["task"] for r in base if r["dataset"] == "bioasq") == {"factoid": 5, "yesno": 5}
    assert Counter(r["arm"] for r in base) == {arm: 4 if arm in ("c1", "c2", "c3") else 3 for arm in ARMS}
    repeats = []
    for group in ("bioasq", "pqa_l", "pqa_u"):
        chosen = min((r for r in base if r["pilot_stratum"] == group),
                     key=lambda r: rank("repeat|" + r["fixture_case"]))
        for number in (1, 2):
            repeats.append({**chosen, "fixture_case": chosen["fixture_case"] + f"_repeat_{number}",
                            "repeat_of": chosen["fixture_case"], "repeat_number": number})
    report = {
        "scope": "Broader pilot diagnostics; main study validation and final reliability sample remain pending",
        "seed": SEED, "inputs_sha256": fingerprint(payload),
        "previous_fixture_sha256": fingerprint(previous_bytes),
        "script_sha256": fingerprint(Path(__file__).read_bytes()),
        "selection_policy": "Hash-ranked selection within prespecified dataset/task/arm slots, excluding previous fixture questions and using distinct question IDs",
        "outcome_policy": "Selection does not use correctness, judge scores, parsing status or evidence coverage",
        "allocation_choice": "30 fresh records: 10 per dataset group, BioASQ split 5 factoid and 5 yes/no; all nine context-bearing settings represented",
        "repeat_policy": "Three records (10%), one per dataset group, each rescored twice with fresh calls and identical inference settings",
        "limitations": ["Three repeated records provide a diagnostic check, not a precise reliability estimate",
                        "Selection is balanced for technical coverage and is not a population-weighted arm comparison",
                        "Independent manual review and the OpenAI comparison remain pending"],
        "base_records": len(base), "additional_repeats": len(repeats),
        "max_model_calls": 5 * (len(base) + len(repeats)),
        "evaluations": base + repeats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"base_records": 30, "additional_repeats": 6, "evaluations": 36,
                      "base_by_arm": dict(Counter(r["arm"] for r in base))}), flush=True)


if __name__ == "__main__":
    main()
