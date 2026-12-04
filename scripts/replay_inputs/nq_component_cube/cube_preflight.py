"""Seal finite physical recombinations before any native NQ cube continuation."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from itertools import product
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np
import torch

import development_gate as gate
import native_contract as native
import review_stock as old
from cube_hooks import CORNERS, HOSTS, HOST_CORNERS, recombine
from run_upstream_stock import admit_wire
from up_exchange import physical_change, same_words, vector_norm


STUDY = "kam-nq-upstream-component-cube-preflight-v1"
PLAN = "kam-nq-upstream-component-cube-plan-v1"
ORIGINAL_REVIEW = "272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a"
ARM, AGE = "top4-silu", 256
BOOTSTRAP_SEED = 901251
LINKAGE_FIELDS = ("protocol_sha256", "stock_protocol_sha256", "source_manifest_sha256", "wire_sha256",
                  "fit_authority_sha256", "runtime_sha256", "stock_review_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_linkage(args):
    for folder in (args.stage, args.wire.parent, args.stock_review.parent):
        native.owner_dir(folder)
    native.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    prior = native.read_json(args.stock_review, ORIGINAL_REVIEW, private=True)
    lineage = {"protocol_sha256": args.protocol_sha256, "stock_protocol_sha256": old.PROTOCOL_SHA256,
               "source_manifest_sha256": args.source_manifest_sha256, "wire_sha256": args.wire_sha256,
               "fit_authority_sha256": native.FIT_AUTHORITY_SHA256, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
               "stock_review_sha256": ORIGINAL_REVIEW}
    stock_lineage = {key: lineage[key] for key in ("source_manifest_sha256", "wire_sha256", "fit_authority_sha256", "runtime_sha256")}
    stock_lineage["protocol_sha256"] = lineage["stock_protocol_sha256"]
    require(args.protocol_sha256 != old.PROTOCOL_SHA256 and all(prior.get(k) == v for k, v in stock_lineage.items())
            and prior.get("study") == old.STUDY and prior.get("development_only") is True
            and prior.get("edit_continuations_run") is False and prior["native_stock_score"]["passed"] is True,
            "the original source, stock review or separate design lineage differs")
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    rows = admit_wire(native.read_json(args.wire, args.wire_sha256, private=True), old.PROTOCOL_SHA256)
    require(prior["source_articles"] == len(rows), "the archived stock review has a different source roster")
    return lineage, stock_lineage, rows, prior


def host_dict(world):
    return {**dict(zip(old.METRICS, world.scores, strict=True)), "layout": world.layout,
            "incoming": world.write.incoming, "up": world.write.stock_up, "outgoing": world.write.outgoing}


def cosine(a, b, a_norm=None, b_norm=None):
    left = vector_norm(a) if a_norm is None else a_norm
    right = vector_norm(b) if b_norm is None else b_norm
    if not left or not right:
        return None
    return min(1., max(-1., float(torch.dot(a, b)) / (left * right)))


def inspect_vectors(stock, outputs):
    require(all(bool(torch.isfinite(value).all()) for value in outputs.values()), "a mixed represented row overflows")
    base, sham = (outputs[key].double() for key in ("RR", "SS"))
    mixed_x, mixed_u = (outputs[key].double() for key in ("SR", "RS"))
    net = vector_norm(sham - base)
    write_x = physical_change(stock["removed"].incoming, stock["sham"].incoming)
    write_u = physical_change(stock["removed"].stock_up, stock["sham"].stock_up)
    numeric = {"stock_diagonal_norm": net, "native_x_source_norm": vector_norm(write_x),
               "native_u_source_norm": vector_norm(write_u), "source_delta_cosine": cosine(write_x, write_u),
               "bf16_vector_interaction_norm": vector_norm(sham - mixed_x - mixed_u + base)}
    flags = {"diagonal_zero": int(net == 0.)}
    for host in HOSTS:
        row = outputs[HOST_CORNERS[host]].double()
        for option in CORNERS:
            if HOST_CORNERS[host] != option:
                change = outputs[option].double() - row
                norm = vector_norm(change)
                name = f"{host}_{option}"
                numeric[f"{name}_norm"], numeric[f"{name}_radial"] = norm, cosine(row, change, b_norm=norm)
                numeric[f"{name}_over_net_ratio"] = norm / net if net else None
                flags[f"{name}_above_twice_net"] = int(net > 0. and norm > 2 * net)
                flags[f"{name}_nonzero_when_net_zero"] = int(net == 0. and norm > 0.)
                flags[f"{name}_words_equal_host"] = int(same_words(outputs[option], outputs[HOST_CORNERS[host]]))
    return numeric, flags


def summarize_physical(records):
    numbers, flags = zip(*records, strict=True)
    stats = {}
    for name in numbers[0]:
        observed = np.asarray([entry[name] for entry in numbers if entry[name] is not None], dtype=np.float64)
        require(bool(np.isfinite(observed).all()), "nonfinite aggregate physical geometry")
        stats[name] = {"finite_cells": len(observed), "unavailable_cells": len(records) - len(observed),
                       "p0_p50_p95_p100": np.quantile(observed, [0., .5, .95, 1.]).tolist() if len(observed) else None}
    totals = Counter()
    for result in flags:
        totals.update(result)
    return {"cells": len(records), "statistics": stats, "event_counts": dict(totals)}


def focal_stock_gate(scores):
    require(scores.ndim == 2 and scores.shape[1] == len(gate.SEEDS) and bool(np.isfinite(scores).all()),
            "stock measure has invalid article or fit axes")
    per_article = scores.mean(axis=1)
    indices = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, len(scores), size=(gate.BOOTSTRAP_DRAWS, len(scores)), dtype=np.int64)
    draws = per_article[indices].mean(axis=1)
    center = float(per_article.mean())
    interval = np.quantile(draws, [.025, .975]).tolist()
    by_fit = dict(zip(map(str, gate.SEEDS), scores.mean(axis=0).tolist(), strict=True))
    return {"mean": center, "pointwise_ci95": interval, "by_fit": by_fit, "target": gate.STOCK_TARGET,
            "passed": center >= gate.STOCK_TARGET and interval[0] > 0. and all(x > 0. for x in by_fit.values())}


def assemble(tapes, rows, receipts, lineage):
    decoded = {seed: old.decode_fit(tapes[seed], rows) for seed in gate.SEEDS}
    scores = np.empty((len(rows), len(gate.SEEDS)), dtype=np.float64)
    physical, focal, plans = [], [], {}
    for index, seed in enumerate(gate.SEEDS):
        ref = receipts[seed]
        output = []
        for arm, age, ordinal in product(gate.ARMS, gate.AGES, range(len(rows))):
            all_worlds = decoded[seed][arm, age, ordinal]
            paired = {host: all_worlds[host].write for host in HOSTS}
            mixes = recombine(paired)
            observation = inspect_vectors(paired, mixes)
            physical.append(observation)
            if (arm, age) == (ARM, AGE):
                focal.append(observation)
                row = rows[ordinal]
                scores[ordinal, index] = all_worlds["sham"].scores[0] - all_worlds["removed"].scores[0]
                output.append({"id": row["id"], "receiver": row["receiver"],
                               "stock": {host: host_dict(all_worlds[host]) for host in HOSTS}, "outgoing": mixes})
        require(len(output) == len(rows), "physical scan dropped a focal family")
        plans[seed] = {"study": PLAN, **lineage, "seed": seed, "arm": ARM, "age": AGE, "articles": len(rows),
                      "checkpoint_sha256": ref["checkpoints_sha256"][ARM][str(AGE)],
                      "stock_execution_sha256": ref["execution_sha256"], "stock_native_rows_sha256": ref["native_rows_sha256"],
                      "rows": output}
    stock = focal_stock_gate(scores)
    safe = {"study": STUDY, **lineage, "arm": ARM, "age": AGE, "articles": len(rows),
            "focal_stock": stock, "all_archive_states": summarize_physical(physical), "focal_states": summarize_physical(focal),
            "original_stock_receipts": {str(k): v for k, v in receipts.items()},
            "physical_recombinations_finite": True, "physical_eligibility_filter_used": False,
            "continuation_authorized": stock["passed"], "edit_continuations_run": False}
    return safe, plans if stock["passed"] else {}


def publish(destination, safe, plans):
    native.owner_dir(destination.parent)
    require(not os.path.lexists(destination), "preflight output already exists")
    scratch = Path(mkdtemp(prefix=".nq-cube-preflight-", dir=destination.parent))
    try:
        pins = {}
        for seed, plan in plans.items():
            path = scratch / f"cube-plan-{seed}.private.pt"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                torch.save(plan, stream)
                stream.flush()
                os.fsync(stream.fileno())
            with path.open("rb") as stream:
                pins[str(seed)] = file_digest(stream, "sha256").hexdigest()
        native.write_once(scratch / "preflight.safe.json", {**safe, "plan_sha256": pins})
        os.rename(scratch, destination)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    with (destination / "preflight.safe.json").open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), "preflight.safe.json")


def shared_arguments(parser):
    for name in ("stage", "protocol", "wire", "fit-authority", "stock-review"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("source-manifest-sha256", "protocol-sha256", "wire-sha256"):
        parser.add_argument(f"--{name}", required=True)


@torch.inference_mode()
def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = ArgumentParser(description=__doc__)
    shared_arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lineage, previous, rows, old_review = read_linkage(args)
    authority = native.fit_authority(args.fit_authority)
    refs = [[seed, fit["execution_sha256"], fit["job_id"]] for seed, fit in sorted(old_review["fit_receipts"].items())]
    tapes, receipts = old.load_attested(args.stage, refs, previous, authority, len(rows))
    require(old.same_tree({str(seed): value for seed, value in receipts.items()}, old_review["fit_receipts"]),
            "the archived owner review and actual stock fit seals disagree")
    publish(args.out, *assemble(tapes, rows, receipts, lineage))


if __name__ == "__main__":
    main()
