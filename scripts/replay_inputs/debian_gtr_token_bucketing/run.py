"""Compare exact tokenizer-length caching and existing word-count sorting."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace


BATCH = 128
BANK_HASH = "79f140573cc4683229e3fe69e932ec340dadf12e3539087a7a5dd748bad077f5"
QUERY_HASH = "f42a03c9d24cc4028381b403415fa49e98bcfc6df4abfa22ef401e991d35dccf"


def load(path, digest):
    content = path.read_bytes()
    assert sha256(content).hexdigest() == digest
    return json.loads(gzip.decompress(content))


def token_cache(gtr, texts):
    tokenized = {}
    items = sorted(texts)
    for start in range(0, len(items), 1024):
        keys = items[start:start + 1024]
        batch = gtr.codec([texts[key] for key in keys], padding=False, truncation=False)
        assert set(batch) == {"input_ids", "attention_mask"}
        for key, ids, mask in zip(keys, batch["input_ids"], batch["attention_mask"], strict=True):
            assert 0 < len(ids) <= 512 and mask == [1] * len(ids)
            tokenized[key] = {"input_ids": ids, "attention_mask": mask}
    batches = sorted(items, key=lambda digest: (len(tokenized[digest]["input_ids"]), digest))
    parts = []
    torch = gtr.torch
    with torch.inference_mode():
        for start in range(0, len(batches), BATCH):
            subset = [tokenized[key] for key in batches[start:start + BATCH]]
            batch = gtr.codec.pad(subset, padding=True, return_tensors="pt").to(gtr.device)
            values = gtr.net(**batch).last_hidden_state
            pooled = (values * batch.attention_mask.unsqueeze(-1)).sum(1)
            parts.append(torch.nn.functional.normalize(pooled, dim=-1))
    vectors = torch.cat(parts)
    assert vectors.shape == (len(items), 768) and bool(torch.isfinite(vectors).all().cpu())
    return vectors, {key: i for i, key in enumerate(batches)}


def ranking(dense, lexical, gtr, indices, mappings, queries, cache, methods):
    pooled, rows = cache
    output = {arm: [] for arm in methods}
    for capture, ((ids, hashes), index) in enumerate(zip(mappings, indices, strict=True)):
        perm = gtr.torch.tensor([rows[h] for h in hashes], device=gtr.device)
        search = dense["Search"](gtr, ids, pooled[perm], index, dense["full_ranker"](lexical))
        selected = [words for _, (ordinal, words) in queries.items() if ordinal == capture]
        for offset in range(0, len(selected), 64):
            values = search.search(selected[offset:offset + 64], methods)
            for arm in methods:
                output[arm].extend(values[arm])
    assert {len(rows) for rows in output.values()} == {652}
    return output


def run(repo, metadata, assets, output):
    if not __debug__:
        raise RuntimeError("assertions required")
    source = repo / "scripts/replay_inputs/debian_gtr_dense_scout/dense_scout.py"
    lexical_source = repo / "scripts/replay_inputs/debian_development_lexical_scout/scout-source.py"
    scope = repo / "scripts/replay_inputs/debian_metadata_augmented_scout"
    protocol_path = Path(__file__).with_name("protocol.json")
    protocol = json.loads(protocol_path.read_bytes())
    public_lock = json.loads((scope / "run-lock.json").read_bytes())
    assert sha256((assets / "assets.json").read_bytes()).hexdigest() == public_lock["encoder_assets_manifest_sha256"]
    local_lock = json.loads(Path(__file__).with_name("lock.json").read_bytes())
    for source_path in (source, lexical_source, Path(__file__), protocol_path):
        assert sha256(source_path.read_bytes()).hexdigest() == local_lock["sources"][source_path.name]
    dense = runpy.run_path(str(source))
    lexical = SimpleNamespace(**runpy.run_path(str(lexical_source)))
    assert dense["verify_assets"](lexical, assets) == public_lock["encoder"]
    bank = load(metadata / "restricted/augmented-banks.json.gz", BANK_HASH)
    queries = load(metadata / "restricted/blind-queries.json.gz", QUERY_HASH)
    gtr = dense["GTR"](assets / "model", "mps")
    assert gtr.codec.padding_side == "right"
    indices = [lexical.Index(b["profiles"]) for b in bank]
    texts, mappings = dense["content_map"](bank)
    assert len(texts) == 37256
    gtr.encode(["generated processor fixture"] * BATCH)
    gtr.sync()
    builders = {"reference": lambda: dense["candidate_cache"](gtr, texts, mappings, BATCH),
                "token_bucket": lambda: token_cache(gtr, texts)}
    clocks, order_changes, max_value_drift = [], {}, None
    for round_number, order in enumerate(protocol["timing_order"]):
        built, milliseconds = {}, {}
        for arm in order:
            built[arm], milliseconds[arm] = dense["measured"](gtr, builders[arm])
        clocks.append(milliseconds)
        if round_number == 0:
            methods = ("dense", "hybrid")
            a, b = [ranking(dense, lexical, gtr, indices, mappings, queries, built[arm], methods)
                    for arm in ("reference", "token_bucket")]
            for arm in methods:
                paired = list(zip(a[arm], b[arm], strict=True))
                order_changes[arm] = {"ordered_row_differences": sum(old != new for old, new in paired),
                                      "membership_row_differences": sum(set(old) != set(new) for old, new in paired)}
            va, pa = built["reference"]
            vb, pb = built["token_bucket"]
            ordered = sorted(texts)
            ia, ib = [gtr.torch.tensor([positions[k] for k in ordered], device="mps") for positions in (pa, pb)]
            max_value_drift = float((va[ia] - vb[ib]).abs().max().cpu())
            if any(changes["ordered_row_differences"] for changes in order_changes.values()):
                break
            del va, vb, ia, ib, a, b
    savings = [(p["reference"] - p["token_bucket"]) / p["reference"] for p in clocks]
    result = {"protocol": protocol["protocol"], "protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
              "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "input_sha256s": [BANK_HASH, QUERY_HASH],
              "model_asset_manifest_sha256": public_lock["encoder_assets_manifest_sha256"],
              "timings_ms": clocks, "candidate_wall_savings": savings, "max_embedding_abs_drift": max_value_drift,
              "changes": order_changes, "requests_checked": len(queries),
              "adoption_gate_passed": len(clocks) == 2 and all(s >= .20 for s in savings),
              "model_fit_or_labels_read": False}
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.repo, args.metadata, args.assets, args.output)
