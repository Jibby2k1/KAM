"""Count exact token and causal-score work in matched shared-table carriers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from common import batches, digest, encode_panel, private_roster, read, write
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent
METHODS = ("full", "within_batch", "per_table")
SOURCE_SEAL = "07edd9026a35558e1c858323855c172556d9d9342a9654aabe7eb73a6ef96ade"


def prefix(seq):
    first = seq[0]
    for i, choices in enumerate(zip(*seq)):
        if len(set(choices)) > 1:
            return list(first[:i])
    return list(first[:min(map(len, seq))])


def triangle(n):
    return n * (n + 1) // 2


def block_work(rows, shared):
    left = max(len(row) for row in rows) - shared
    return len(rows) * left, len(rows) * (shared * left + triangle(left))


def record(metrics, method, tokens, pairs):
    metrics[method + "_tokens"] += tokens
    metrics[method + "_causal_score_pairs"] += pairs


def table_work(grouped):
    row_batches = [tuple(view for claim in grouped[index:index + 2] for view in claim)
                   for index in range(0, len(grouped), 2)]
    flat = tuple(view for batch in row_batches for view in batch)
    shared = prefix(flat)
    assert all(row[:len(shared)] == shared and len(row) > len(shared) for row in flat)
    stats = Counter({"groups": 1, "claims": len(grouped), "views": len(flat),
                     "b4_batches": sum(len(batch) == 4 for batch in row_batches),
                     "b2_batches": sum(len(batch) == 2 for batch in row_batches),
                     "unpacked_prompt_tokens": sum(map(len, flat))})
    record(stats, "per_table", len(shared), triangle(len(shared)))
    for batch in row_batches:
        batched = prefix(batch)
        assert batched[:len(shared)] == shared and all(batched + row[len(batched):] == row for row in batch)
        for method, common in (("full", []), ("within_batch", batched), ("per_table", shared)):
            tokens, pairs = block_work(batch, len(common))
            if method == "within_batch":
                tokens += len(common)
                pairs += triangle(len(common))
            record(stats, method, tokens, pairs)
    return stats, shared, row_batches


def fixture():
    pairs = [([1, 2, 3, 4], [1, 2, 3, 5]), ([1, 2, 3, 6], [1, 2, 3, 7]),
             ([1, 2, 8, 9, 10], [1, 2, 8, 9, 11])]
    stats, shared, row_batches = table_work(pairs)
    assert shared == [1, 2] and list(map(len, row_batches)) == [4, 2]
    assert [stats[n + "_tokens"] for n in METHODS] == [26, 13, 16]
    assert [stats[n + "_causal_score_pairs"] for n in METHODS] == [70, 42, 55]
    return {"verified_explicit_tables": 1, "odd_claim_batch": "B2", "matched_views": 6}


def counts_and_ratios(parts):
    out = Counter()
    for totals, _, _ in parts:
        out.update(totals)
    prefixes = [len(shared) for _, shared, _ in parts]
    result = {"work": out, "table_prefix_tokens_min_median_max": [min(prefixes), median(prefixes), max(prefixes)]}
    for measure in ("tokens", "causal_score_pairs"):
        result[measure + "_per_table_over_full"] = out[f"per_table_{measure}"] / out[f"full_{measure}"]
        result[measure + "_per_table_over_within_batch"] = out[f"per_table_{measure}"] / out[f"within_batch_{measure}"]
    return result


def prepare(stage, tokenizer_root, output):
    seal_path = stage / "source-seal.json"
    assert digest(seal_path) == SOURCE_SEAL
    seal = read(seal_path)
    assert seal["labels_in_inference_wire"] is False and not (stage / "gold.json").exists()
    plan = read(stage / "protocol.json")
    for name, wanted in seal["tokenizer_sha256"].items():
        assert digest(tokenizer_root / name) == wanted
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)
    encoded = encode_panel(stage, tokenizer, seal, plan)
    _, claims = private_roster(stage, seal)
    table_ids = defaultdict(list)
    for key, row in claims.items():
        table_ids[row["table"]].append(key)
    profiles = {k: table_work([encoded[claim] for claim in sorted(v)]) for k, v in table_ids.items()}
    all_counts = counts_and_ratios(profiles.values())
    assert all_counts["work"]["groups"] == 298 and all_counts["work"]["views"] == 3996

    historical_groups = batches(encoded)
    historical_timing_work = Counter()
    for batch in historical_groups:
        record(historical_timing_work, "full", *block_work([prompt for _, _, prompt in batch], 0))

    roster = [k for k, (stats, shared, _) in profiles.items() if stats["claims"] >= 4 and len(shared) >= 64]
    ordered = sorted(roster, key=lambda item: sha256(f"tabfact-shared-table-e155:{item}".encode()).digest())
    holdout = {"commissioning": ordered[:16], "held": ordered[16:64]}
    output.mkdir(mode=0o700)
    public = {"source_seal_sha256": SOURCE_SEAL, "protocol_sha256": digest(ROOT / "PROTOCOL.md"),
              "fixture": fixture(), "full_official_roster": all_counts, "historical_global_b4_work": historical_timing_work,
              "eligible_tables": len(ordered), "geometry_passed": False, "labels_and_model_outputs_opened": False}
    if len(ordered) >= 64:
        public["by_split"] = {phase: counts_and_ratios([profiles[k] for k in keys]) for phase, keys in holdout.items()}
        public["geometry_passed"] = public["by_split"]["held"]["tokens_per_table_over_within_batch"] <= .8
        if public["geometry_passed"]:
            committed = {}
            for phase, keys in holdout.items():
                path = output / f"private-{phase}-inputs.json"
                payload = []
                for k in keys:
                    _, shared, row_batches = profiles[k]
                    assert all(shared + row[len(shared):] == row for batch in row_batches for row in batch)
                    payload.append({"table_prefix": shared, "suffix_batches": [[row[len(shared):] for row in batch] for batch in row_batches]})
                write(path, payload)
                committed[phase] = digest(path)
            public["blinded_gpu_replay_sha256"] = committed
    write(output / "geometry-aggregate.json", public)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.stage, args.tokenizer, args.output)
