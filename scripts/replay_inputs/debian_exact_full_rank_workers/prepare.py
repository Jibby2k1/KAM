#!/usr/bin/env python3
"""Seal fresh blind request positions and prepare their restricted CPU embeddings."""

from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace

import numpy as np


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
REPO = Path("/private/tmp/kam-dec01-public.qux912")
SCOPE = ROOT / "debian_metadata_augmented_scout" / "restricted"
ASSETS = ROOT / "gtr_base_assets"
CACHE = ROOT / "gtr_layout_cache" / "prior-cache"
PRIOR = ROOT / "exact_partial_corpus_rank"


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        checksum = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, value):
    with path.open("x") as out:
        out.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verified_plan():
    plan = BASE / "protocol.json"
    checksum = digest(plan)
    require(checksum == read(BASE / "planning-lock.json")["protocol_sha256"], "planning protocol mismatch")
    return read(plan), checksum


def read_prior():
    plan, _ = verified_plan()
    prior = PRIOR / "real-lock.json"
    require(digest(prior) == plan["source"]["prior_authorized_real_lock_sha256"], "historical real lock mismatch")
    require(digest(PRIOR / "signed-development-receipt.json") == plan["source"]["prior_signed_aggregate_sha256"],
            "historical signed aggregate mismatch")
    return read(prior)


def blind(path, expected):
    require(digest(path) == expected, "locked opaque input bytes changed")
    with gzip.open(path, "rt") as f:
        return json.load(f)


def by_cutoff(prior):
    queries = blind(SCOPE / "blind-queries.json.gz", prior["queries_sha256"])
    require(len(queries) == 652, "opaque query split size changed")
    slots = [[] for _ in range(2)]
    for slot, words in queries.values():
        require(slot in (0, 1) and isinstance(words, list), "unexpected opaque request schema")
        slots[slot].append(words)
    return slots


def select():
    plan, commitment = verified_plan()
    prior = read_prior()
    rows = by_cutoff(prior)
    spec = plan["sampling"]
    archived_rng = np.random.default_rng(spec["previous_selection_rng"])
    earlier = []
    for slot in rows:
        earlier.append(archived_rng.choice(len(slot), size=spec["previous_draw_count_per_cutoff"], replace=False))
        for _ in range(spec["previous_timing_permutations_per_cutoff"]):
            archived_rng.permutation(("reference", "partial"))
    previous_cues = {tuple(rows[i][int(j)]) for i in range(2) for j in earlier[i]}
    used_cues = set(previous_cues)
    rng = np.random.default_rng(spec["new_seed"])
    selected = []
    receipts = []
    for i, slot in enumerate(rows):
        count = spec["new_rows_per_cutoff"]
        known = set(used_cues)
        admissible = [j for j, words in enumerate(slot) if tuple(words) not in known]
        fresh = []
        for j in rng.permutation(admissible).tolist():
            cue = tuple(slot[j])
            if cue in used_cues:
                continue
            require(j not in earlier[i], "fresh request overlaps old positional panel")
            fresh.append(j)
            used_cues.add(cue)
            if len(fresh) == count:
                break
        require(len(fresh) == count, "too few disjoint opaque queries")
        selected.append(fresh)
        receipts.append({"cutoff_ordinal": i, "existing_request_count": len(slot),
                         "eligible_new_requests_after_old_and_prior_cutoff_cues": len(admissible),
                         "selected_new_requests": len(fresh)})
    require(len(used_cues) == len(previous_cues) + 2 * spec["new_rows_per_cutoff"], "duplicate new cue")
    target = BASE / "selection.private.json"
    write_new(target, selected)
    result = {
        "protocol_sha256": commitment, "selection_sha256": digest(target),
        "previous_timed_unique_cues": len(previous_cues),
        "request_cue_overlap_with_prior_panel": 0, "duplicate_new_requests_by_cue": 0,
        "cutoffs": receipts, "model_outputs_before_selection": 0,
    }
    write_new(BASE / "selection-receipt.json", result)
    print("Two fresh opaque request panels frozen without opening any labels or scores.")


def verify_helpers(prior):
    paths = {
        "dense_scout.py": REPO / "scripts/replay_inputs/debian_gtr_dense_scout/dense_scout.py",
        "scout-source.py": REPO / "scripts/replay_inputs/debian_development_lexical_scout/scout-source.py",
        "run.py": REPO / "scripts/replay_inputs/debian_exact_partial_rank/run.py",
        "assets.json": ASSETS / "assets.json", "cache-manifest.json": CACHE / "manifest.json",
    }
    for key, path in paths.items():
        require(digest(path) == prior["files"][key], "frozen helper or cache manifest changed")
    return paths


def packed_inputs(prior, paths):
    dense_src = runpy.run_path(str(paths["dense_scout.py"]))
    lexical = SimpleNamespace(**runpy.run_path(str(paths["scout-source.py"])))
    ranking = runpy.run_path(str(paths["run.py"]))
    return dense_src, lexical, ranking


def selected_positions():
    _, commitment = verified_plan()
    receipt = read(BASE / "selection-receipt.json")
    sample = BASE / "selection.private.json"
    require(receipt["protocol_sha256"] == commitment and digest(sample) == receipt["selection_sha256"],
            "opaque selection mismatch")
    return read(sample)


def encode():
    import torch

    torch.set_num_interop_threads(1)
    prior = read_prior()
    paths = verify_helpers(prior)
    dense_src, lexical, _ = packed_inputs(prior, paths)
    selected = selected_positions()
    rows = by_cutoff(prior)
    require(os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1",
            "model asset loading requires verified offline settings")
    require(dense_src["verify_assets"](lexical, ASSETS), "published GTR asset verification failed")
    start = perf_counter()
    encoder = dense_src["GTR"](ASSETS / "model", "cpu")
    model_load = perf_counter() - start
    timings = []
    files = []
    for i, slot in enumerate(rows):
        start = perf_counter()
        embeddings = torch.cat([encoder.encode([" ".join(words) for words in slot[j:j + 64]])
                                for j in range(0, len(slot), 64)])
        require(embeddings.shape == (len(slot), 768), "encoder output shape drift")
        matrix = embeddings[selected[i]].numpy()
        require(matrix.dtype == np.float32 and np.isfinite(matrix).all(), "encoder emitted invalid selected values")
        output = BASE / f"query-embeddings-{i}.private.npy"
        with output.open("xb") as f:
            np.save(f, matrix, allow_pickle=False)
        files.append(digest(output))
        timings.append(perf_counter() - start)
    write_new(BASE / "encoding-receipt.json", {
        "selection_receipt_sha256": digest(BASE / "selection-receipt.json"),
        "restricted_embedding_sha256_by_cutoff": files,
        "query_encoding_seconds_by_cutoff": timings,
        "offline_model_load_seconds": model_load, "inner_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(), "torch_version": torch.__version__,
    })
    print("Selected opaque query embeddings prepared in restricted offline scratch.")


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "encode"))
    args = parser.parse_args()
    (select if args.phase == "select" else encode)()


if __name__ == "__main__":
    main()
