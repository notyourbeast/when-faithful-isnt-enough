"""Build full-pilot oracle, question-only and fixed top-five contexts."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_medcpt_faiss import gold_for
from check_retrieval_corpora import load_corpus
from reference_arms import oracle_input, question_only_input
from retrieval_fixture import CONTEXT_BUDGET, TOKENIZER_SHA256, Chunk, Span, covered_characters, pack
from retrieve_c1_pilot_contexts import completed_shards, read, reserved_pilot_questions, sha


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def assemble_top_five(report, dataset, base, folders):
    """Recover ranked chunks by verified shard and slot, including skipped ranks."""
    source_rows = report["datasets"][dataset]["queries"]
    paired = {row["question_id"]: row for row in source_rows}
    if len(paired) != len(source_rows) or paired.keys() != base.keys():
        raise ValueError(f"Top-five questions differ for {report['arm']}/{dataset}")
    needed, ranks = {}, {}
    for qid, row in paired.items():
        expected = base[qid]
        if (row["question"], row["task"], row["pilot_stratum"]) != (expected[1], expected[0], expected[2]):
            raise ValueError(f"Question metadata mismatch: {dataset}/{qid}")
        top = row["rank_trace"][:5]
        if [entry["rank"] for entry in top] != [1, 2, 3, 4, 5]:
            raise ValueError(f"Missing top-five ranks for {dataset}/{qid}")
        ranks[qid] = top
        for entry in top:
            needed.setdefault(entry["shard"], set()).add(entry["offset"])
    chunks = {}
    for shard, offsets in needed.items():
        path = folders[shard] / "chunks.jsonl"
        if sha(path) != read(folders[shard] / "manifest.json")["chunks_sha256"]:
            raise ValueError(f"Shard provenance checksum mismatch: {path}")
        with path.open(encoding="utf-8") as lines:
            for i, line in enumerate(lines):
                if i in offsets:
                    row = json.loads(line)
                    chunks[shard, i] = Chunk(row["id"], tuple(Span(**span) for span in row["spans"]))
    selected = {}
    for qid, top in ranks.items():
        selected[qid] = [chunks[entry["shard"], entry["offset"]] for entry in top]
        if [chunk.id for chunk in selected[qid]] != [entry["chunk"] for entry in top]:
            raise ValueError(f"Saved ranking differs from shard provenance: {dataset}/{qid}")
    return selected, ranks


def context_metadata(context, count, delivered, gold, source, tokenizers):
    if not all(context[lo:hi] == source[s.pmid, s.field][s.start:s.end] for s, lo, hi in delivered):
        raise ValueError("Packed context differs from its source")
    if count != len(tokenizers["mistral"].encode(context, add_special_tokens=False).ids):
        raise ValueError("Incorrect context token count")
    total = sum(s.end - s.start for s in gold)
    covered = sum(covered_characters(s, delivered) for s in gold)
    if not 0 <= covered <= total or not total:
        raise ValueError("Invalid evidence coverage")
    return {
        "context": context, "context_tokens": count,
        "medcpt_context_tokens": len(tokenizers["medcpt"].encode(context, add_special_tokens=False).ids),
        "gold_characters": total, "covered_characters": covered,
        "delivered": [{"source": asdict(s), "context_span": [lo, hi]} for s, lo, hi in delivered],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--index-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    output = root / "outputs/retrieval"
    tokenizers = {}
    for name, expected in TOKENIZER_SHA256.items():
        path = root / "models/tokenizers" / f"{name}.json"
        if sha(path) != expected:
            raise ValueError(f"Wrong {name} tokenizer")
        tokenizers[name] = Tokenizer.from_file(str(path))
    cases = reserved_pilot_questions(root)
    hashes = {dataset: read(root / "outputs" / dataset / "prepared/manifest.json")["corpus_sha256"]
              for dataset in cases}
    reports, fingerprints = {}, {}
    for arm in ("c1", "c2", "c3"):
        path = output / f"{arm}_full_pilot_contexts.json"
        reports[arm] = read(path)
        if reports[arm]["arm"] != arm or reports[arm]["corpus_sha256"] != hashes:
            raise ValueError(f"Unexpected retrieval report for {arm}")
        fingerprints[arm] = sha(path)
    results = {arm: {"arm": arm, "scope": "All 300 reserved pilot questions",
                     "corpus_sha256": hashes, "tokenizer_sha256": TOKENIZER_SHA256, "datasets": {}}
               for arm in ("r1", "r2", "c1_top5", "c2_top5", "c3_top5")}
    for dataset, questions in cases.items():
        print(f"{dataset}: assembling reference and sensitivity contexts for {len(questions)} questions", flush=True)
        corpus_file = root / "outputs" / dataset / "prepared/corpus.jsonl"
        gold, original_questions = gold_for(dataset, root, list(questions), corpus_file)
        if gold.keys() != questions.keys() or original_questions.keys() != questions.keys():
            raise ValueError(f"Question/evidence records missing: {dataset}")
        needed = {span.pmid for spans in gold.values() for span in spans}
        rankings = {}
        for arm, report in reports.items():
            folders, _ = completed_shards(args.index_root / arm / dataset, hashes[dataset], arm)
            chunks, traces = assemble_top_five(report, dataset, questions, folders)
            rankings[arm] = chunks, traces
            needed.update(s.pmid for row in chunks.values() for chunk in row for s in chunk.spans)
        corpus = load_corpus(corpus_file, hashes[dataset], needed)
        source = {(pmid, field): value for pmid, row in corpus.items() for field, value in row.items() if field != "pmid"}
        per_arm = {arm: [] for arm in results}
        for qid, (task, question, stratum) in questions.items():
            if original_questions[qid] != question:
                raise ValueError(f"Question source mismatch: {dataset}/{qid}")
            common = {"question_id": qid, "question": question, "task": task, "pilot_stratum": stratum}
            oracle, spans = oracle_input(question, gold[qid], source, tokenizers["mistral"])
            meta = context_metadata(oracle["context"], oracle["context_tokens"], spans, gold[qid], source, tokenizers)
            if not 0 < meta["context_tokens"] <= CONTEXT_BUDGET or not meta["covered_characters"]:
                raise ValueError(f"Invalid oracle context: {dataset}/{qid}")
            per_arm["r1"].append({**common, **oracle, **meta})
            per_arm["r2"].append({**common, **question_only_input(question), "medcpt_context_tokens": 0,
                                   "rank_trace": [], "delivered": []})
            for arm, (chunks, ranks) in rankings.items():
                context, count, trace, delivered = pack(chunks[qid], source, tokenizers["mistral"], budget=None)
                if len(trace) != 5 or not all(entry["accepted"] for entry in trace):
                    raise ValueError(f"Lost a top-five candidate: {arm}/{dataset}/{qid}")
                for entry, original in zip(trace, ranks[qid], strict=True):
                    entry.update(inner_product=original["inner_product"], shard=original["shard"], offset=original["offset"])
                meta = context_metadata(context, count, delivered, gold[qid], source, tokenizers)
                per_arm[f"{arm}_top5"].append({**common, **meta, "rank_trace": trace,
                                              "context_recall_applicable": True, "faithfulness_applicable": True})
        for arm, rows in per_arm.items():
            results[arm]["datasets"][dataset] = {"queries": rows}

    for arm, report in results.items():
        if arm.endswith("_top5"):
            report["ranking_report_sha256"] = fingerprints[arm.removesuffix("_top5")]
            report["packing"] = "exact first five ranks, no 1024-token cap"
        else:
            report["packing"] = "gold prefix, 1024-token cap" if arm == "r1" else "question only"
        rows = [q for ds in report["datasets"].values() for q in ds["queries"]]
        if len(rows) != 300:
            raise ValueError(f"Unexpected output count: {arm}")
        save(output / f"{arm}_full_pilot_contexts.json", report)
        print(arm, len(rows), "inputs; max tokens", max(q["context_tokens"] for q in rows), flush=True)


if __name__ == "__main__":
    main()
