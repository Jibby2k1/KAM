#!/usr/bin/env python3
"""Count title-disjoint matched HotpotQA panels without opening model outcomes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_long_hotpot_transfer import candidate, documents
from prepare_kam_natural_router import title_key

PROTOCOL = "kam-hotpot-replication-capacity-v1"
ROLES = ("earlier", "gold", "foil")
FIRST_SHARD_SHA256 = "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68"


def eligible(source_path, reserved, previously_staged):
    records, staged = {}, set()
    for batch in pq.ParquetFile(source_path).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            ident = row["id"]
            if ident in reserved and ident not in previously_staged:
                continue
            if row["type"] != "bridge" or row["level"] != "hard":
                continue
            context = row["context"]
            facts = row["supporting_facts"]
            native = row | {"_id": ident, "context": list(zip(context["title"], context["sentences"], strict=True)),
                            "supporting_facts": list(zip(facts["title"], facts["sent_id"], strict=True))}
            adapted = candidate(native, documents(native), "train")
            if adapted is None:
                continue
            titles = tuple(title_key(adapted[role]["title"]) for role in ROLES)
            if len(set(titles)) != len(ROLES):
                continue
            records[ident] = {"linked": bool(adapted["anchored_foil"]), "titles": titles}
            if ident in previously_staged:
                record = previously_staged[ident]
                assert record["anchored_foil"] == adapted["anchored_foil"]
                assert set(record["support_ids"]) == {adapted[role]["id"] for role in ROLES[:2]}
                assert record["foil_id"] == adapted["foil"]["id"]
                staged.update(titles)
    assert set(previously_staged) <= records.keys()
    assert len(staged) == len(ROLES) * len(previously_staged)
    return records, staged


def capacity(records, *, balance, title_count):
    order = sorted(records)
    indices = defaultdict(list)
    linked = np.array([records[key]["linked"] for key in order], dtype=bool)
    for i, key in enumerate(order):
        for title in records[key]["titles"][:title_count]:
            indices[title].append(i)
    counts = Counter({str(i): int((linked == i).sum()) for i in (True, False)})
    row_coordinates, col_coordinates, entries = [], [], []
    for j, ids in enumerate(indices.values()):
        row_coordinates.extend([j] * len(ids))
        col_coordinates.extend(ids)
        entries.extend([1.0] * len(ids))
    rows = len(indices)
    lower = np.zeros(rows)
    upper = np.ones(rows)
    if balance:
        row_coordinates.extend([rows] * len(order))
        col_coordinates.extend(range(len(order)))
        entries.extend(np.where(linked, 1.0, -1.0))
        lower = np.r_[lower, 0.]
        upper = np.r_[upper, 0.]
        rows += 1
    constraints = coo_array((entries, (row_coordinates, col_coordinates)), shape=(rows, len(order))).tocsc()
    result = milp(-np.ones(len(order)), integrality=np.ones(len(order)),
                  bounds=Bounds(np.zeros(len(order)), np.ones(len(order))),
                  constraints=LinearConstraint(constraints, lower, upper), options={"time_limit": 45})
    assert result.x is not None
    picked = np.rint(result.x).astype(int)
    assert np.max(np.abs(result.x - picked)) < 1e-5
    sums = constraints @ picked
    assert ((sums >= lower) & (sums <= upper)).all()
    return {"raw_candidates": counts, "unique_titles": len(indices), "feasible_total": int(picked.sum()),
            "feasible_linked": int(picked[linked].sum()), "feasible_unlinked": int(picked[~linked].sum()),
            "solver_optimal": result.status == 0, "largest_possible_total_from_solver_bound":
                int(np.floor(-result.mip_dual_bound + 1e-6))}


def audit(source_path, prior_path, reservation_path, staged_path, *, additional_shard=None):
    before = json.loads(prior_path.read_text())
    staged = json.loads(staged_path.read_text())
    hash_source = digest(source_path)
    assert staged["source_sha256"] == hash_source
    assert staged["prior_questions_sha256"] == digest(prior_path) and staged["reservations_sha256"] == digest(reservation_path)
    prior_titles = {title_key(row[role]["title"]) for row in before["cases"] for role in ROLES}
    excluded = set(reservation_path.read_text().split()) | {row["id"] for row in before["cases"]}
    staged_ids = {row["id"]: row for row in staged["questions"]}
    assert len(staged_ids) == 256 and not excluded & staged_ids.keys()
    records, staged_titles = eligible(source_path, excluded, staged_ids)
    before_stage = {key: row for key, row in records.items() if not (set(row["titles"]) & prior_titles)}
    unused = {key: row for key, row in before_stage.items() if not (set(row["titles"]) & staged_titles)}
    result = {"protocol": PROTOCOL, "source_sha256": hash_source,
            "prior_questions_sha256": digest(prior_path), "reservation_sha256": digest(reservation_path),
            "staged_manifest_sha256": digest(staged_path), "excluded_question_ids": len(excluded),
            "excluded_titles_from_prior": len(prior_titles), "staged_question_ids": len(staged_ids),
            "staged_titles": len(staged_titles), "counts": {
                "strict_balanced_before_staging": capacity(before_stage, balance=True, title_count=3),
                "strict_balanced_additional": capacity(unused, balance=True, title_count=3),
                "strict_natural_mix_additional": capacity(unused, balance=False, title_count=3),
                "support_only_balanced_additional": capacity(unused, balance=True, title_count=2),
            }}
    if additional_shard is not None:
        assert digest(additional_shard) == FIRST_SHARD_SHA256
        extra, _ = eligible(additional_shard, excluded, {})
        assert not extra.keys() & records.keys()
        more = {key: row for key, row in extra.items() if not (set(row["titles"]) & (prior_titles | staged_titles))}
        result["additional_shard_sha256"] = FIRST_SHARD_SHA256
        result["counts"]["both_shards_balanced_additional"] = capacity(unused | more, balance=True, title_count=3)
        result["counts"]["both_shards_natural_mix_additional"] = capacity(unused | more, balance=False, title_count=3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "reservations", "staged", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--additional-shard", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.source, args.prior, args.reservations, args.staged,
                                  additional_shard=args.additional_shard))
