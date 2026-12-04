"""Authenticate the owner NQ stock tapes and grade the fixed physical continuation gate."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
from itertools import product
import math
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np
import torch

import development_gate as gate
import native_contract as native
from run_upstream_stock import HIDDEN, STUDY as STOCK_STUDY, admit_wire
from up_exchange import RowWrite, match_scope, represented_add, same_words


PROTOCOL_SHA256 = "1c14bd319409b4bd03caea96955010d507a903543170bf848b4c7d66131808b4"
STUDY = "kam-nq-upstream-development-stock-review-v1"
PLAN = "kam-nq-upstream-development-continuation-plan-v1"
METRICS = ("mean", "first", "summed")
STOCK_WORLDS = gate.STOCK_WORLDS
PATCH_WORLDS = gate.PATCH_WORLDS


@dataclass(frozen=True)
class World:
    write: RowWrite
    layout: tuple
    scores: tuple


def require(check, message):
    if not check:
        raise ValueError(message)


def pin(word):
    return type(word) is str and native.HEX.fullmatch(word) is not None


def job_id(word):
    return type(word) is str and native.JOB.fullmatch(word) is not None


def same_tree(value, expected):
    return native.canon(value) == native.canon(expected)


def check_receipt(value, lineage, *, seed, phase, articles, checkpoints):
    expected = {"study": STOCK_STUDY, "phase": phase, "seed": seed, **lineage, "native_precision": native.REFERENCE_PRECISION,
                "checkpoints_sha256": checkpoints, "articles": articles, "prediction_mode": "fixed_teacher_forced_gold",
                "native_score_rows_only": True, "four_matched_states": True, "edit_continuations_run": False}
    require(type(value) is dict and set(value) == set(expected) | {"job_id", "canary_sha256", "native_row_capture_sha256"}
            and all(same_tree(value[key], answer) for key, answer in expected.items())
            and job_id(value["job_id"]), "worker receipt metadata or sealed fit identity differs")
    if phase == "stock":
        require(pin(value["canary_sha256"]) and pin(value["native_row_capture_sha256"]),
                "stock requires the exact linked canary and native row tape")
    else:
        require(value["canary_sha256"] is None and value["native_row_capture_sha256"] is None, "the canary has a stock tape")


def load_attested(stage, refs, lineage, authority, articles):
    require(len(refs) == len(gate.SEEDS), "exactly three independently committed stock receipts are needed")
    payload, receipts, known_jobs = {}, {}, set()
    for seed_word, receipt_sha, external_job in refs:
        seed = int(seed_word) if seed_word in set(map(str, gate.SEEDS)) else None
        require(seed in gate.SEEDS and seed not in receipts and pin(receipt_sha) and job_id(external_job)
                and external_job not in known_jobs, "duplicate or invalid fixed fit receipt argument")
        folder, canary_folder = (stage / f"{phase}-{seed}" for phase in ("stock", "canary"))
        for path in (folder, canary_folder):
            native.owner_dir(path)
        expected = {arm: {str(age): authority["fits"][str(seed)][arm]["checkpoints"][str(age)]
                          for age in gate.AGES} for arm in gate.ARMS}
        stock = native.read_json(folder / "execution.safe.json", receipt_sha, private=True)
        check_receipt(stock, lineage, seed=seed, phase="stock", articles=articles, checkpoints=expected)
        require(stock["job_id"] == external_job, "the supplied accounting job and stock worker differ")
        canary = native.read_json(canary_folder / "execution.safe.json", stock["canary_sha256"], private=True)
        check_receipt(canary, lineage, seed=seed, phase="canary", articles=2, checkpoints=expected)
        require(canary["job_id"] != external_job and canary["job_id"] not in known_jobs, "fit and canary jobs must be distinct")
        known_jobs.update((external_job, canary["job_id"]))
        payload[seed] = native.signed(folder / "native-rows.private.pt", stock["native_row_capture_sha256"], private=True)
        receipts[seed] = {"job_id": external_job, "execution_sha256": receipt_sha, "canary_job_id": canary["job_id"],
                          "canary_sha256": stock["canary_sha256"], "native_rows_sha256": stock["native_row_capture_sha256"],
                          "checkpoints_sha256": expected}
    require(set(receipts) == set(gate.SEEDS), "the complete fixed stock receipt roster is required")
    # Find byte or receipt drift in any of the three seals before loading even one tape.
    return {seed: torch.load(BytesIO(payload[seed]), map_location="cpu", weights_only=True) for seed in gate.SEEDS}, receipts


def normalize_layout(layout, turns):
    require(type(layout) is tuple and len(layout) == 5, "the reported native boundary is missing its exact layout")
    shape, stride, offset, dtype, device = layout
    require(type(shape) is list and all(type(n) is int for n in shape) and shape == [1, turns, HIDDEN]
            and type(stride) is list and len(stride) == 3 and all(type(n) is int and n > 0 for n in stride)
            and type(offset) is int and offset >= 0 and dtype == str(torch.bfloat16) and device == "cuda:0",
            "the reported native CUDA BF16 layout differs from source geometry")
    # Regular, potentially strided native rows. The last two strides must
    # address disjoint elements, with singleton batch stride unconstrained.
    active = sorted((step, length) for step, length in zip(stride, shape, strict=True) if length > 1)
    span = 1
    for step, length in active:
        require(step >= span, "the reported native residual layout overlaps")
        span += (length - 1) * step
    return torch.Size(shape), tuple(stride), offset, torch.bfloat16, torch.device("cuda:0")


def read_world(payload, receiver, turns):
    require(type(payload) is dict and set(payload) == {*METRICS, "incoming", "up", "outgoing", "layout"},
            "stock world record keys differ")
    layout = normalize_layout(payload["layout"], turns)
    rows = [payload[which] for which in ("incoming", "up", "outgoing")]
    require(all(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.bfloat16
                and value.shape == (HIDDEN,) and bool(torch.isfinite(value).all()) for value in rows),
            "invalid sealed BF16 boundary row")
    incoming, up, outgoing = rows
    require(same_words(represented_add(incoming, up), outgoing),
            "stored outgoing row differs from the represented native addition")
    scores = tuple(payload[name] for name in METRICS)
    require(all(type(value) is float and math.isfinite(value) and value <= 0. for value in scores),
            "invalid sealed teacher-forced score summary")
    write = RowWrite(0, receiver, layout, incoming, up, up, outgoing, 0.)
    return World(write, payload["layout"], scores)


def decode_fit(tape, rows):
    roster = tuple(product(gate.ARMS, gate.AGES, range(len(rows))))
    require(type(tape) is list and len(tape) == len(roster), "incomplete four-state article stock tape")
    cells = {}
    for offered, (arm, age, ordinal) in zip(tape, roster, strict=True):
        row = rows[ordinal]
        require(type(offered) is dict and set(offered) == {"id", "arm", "age", "worlds"} and offered["id"] == row["id"]
                and offered["arm"] == arm and type(offered["age"]) is int and offered["age"] == age,
                "stock tape lost the exact arm, checkpoint, article ordering")
        turns = row["prompt_width"] + len(row["target"]) - 1
        worlds = offered["worlds"]
        require(type(worlds) is dict and set(worlds) == set(STOCK_WORLDS), "stock tape world roles differ")
        decoded = {world: read_world(worlds[world], row["receiver"], turns) for world in STOCK_WORLDS}
        first = decoded[STOCK_WORLDS[0]]
        require(all(entry.write.full_layout == first.write.full_layout for entry in decoded.values()),
                "stock worlds for the same recipient have different native layouts")
        cells[arm, age, ordinal] = decoded
    return cells


def physical_review(tapes, rows):
    states = tuple(product(gate.SEEDS, gate.ARMS, gate.AGES))
    plans, reason_counts = {}, Counter()
    cell_counts = dict.fromkeys(("evaluated", "norms_match", "radials_match", "distinct", "both_brackets_reached", "matched"), 0)
    mask = np.zeros(len(rows), dtype=bool)
    for ordinal in range(len(rows)):
        captures = []
        for seed, arm, age in states:
            cell = tapes[seed][arm, age, ordinal]
            captures.append((cell["intact"].write, cell["removed"].write.stock_up, cell["sham"].write.stock_up))
        match = match_scope(captures, fraction=.5, floor_ratio=.01, cap=.5, bisections=40,
                            norm_tolerance=.05, radial_tolerance=.10)
        require(type(match["matched"]) is bool and len(match["full_norms"]) == len(states)
                and (match["reason"] is None if match["matched"] else
                     match["reason"] in {"zero_stock_write", "zero_full_swap", "below_target_floor", "represented_cell_mismatch"}),
                "physical review did not cover all 12 matched states or returned an unknown failure")
        mask[ordinal] = match["matched"]
        reason_counts["matched" if match["matched"] else match["reason"]] += 1
        for trial in match["cells"]:
            cell_counts["evaluated"] += 1
            cell_counts["norms_match"] += int(trial["norms_pass"])
            cell_counts["radials_match"] += int(trial["radial_pass"])
            cell_counts["distinct"] += int(trial["pair_and_stock_words_distinct"])
            cell_counts["both_brackets_reached"] += int(all(trial["bracket_reached"]))
            cell_counts["matched"] += int(trial["matched"])
        if match["matched"]:
            require(len(match["cells"]) == len(states) and all(item["matched"] for item in match["cells"]),
                    "physical admission omitted a registered cell")
            plans[ordinal] = dict(zip(states, match["cells"], strict=True))
    return mask, plans, {"article_reasons": dict(reason_counts), "cell_counts": cell_counts}


def stock_measures(tapes, articles):
    values = np.empty((len(METRICS), articles, *gate.STATE_SHAPE, len(STOCK_WORLDS)), dtype=np.float64)
    for j, seed in enumerate(gate.SEEDS):
        for k, arm in enumerate(gate.ARMS):
            for m, age in enumerate(gate.AGES):
                for n in range(articles):
                    cell = tapes[seed][arm, age, n]
                    for w, world in enumerate(STOCK_WORLDS):
                        values[:, n, j, k, m, w] = cell[world].scores
    return values


def make_plans(decoded, private_matches, rows, lineage, fit_receipts):
    plans = {}
    for seed in gate.SEEDS:
        records = []
        for arm, age, ordinal in product(gate.ARMS, gate.AGES, sorted(private_matches)):
            worlds = decoded[seed][arm, age, ordinal]
            ref = worlds["intact"]
            trial = private_matches[ordinal][seed, arm, age]
            edits = {}
            for i, (name, role) in enumerate(zip(PATCH_WORLDS, ("removed", "sham"), strict=True)):
                edits[name] = {"alpha": trial["alphas"][i], "donor_up": worlds[role].write.stock_up,
                               "issued_up": trial["issued_up"][i], "outgoing": trial["outgoing"][i]}
            row = rows[ordinal]
            records.append({"id": row["id"], "arm": arm, "age": age, "receiver": row["receiver"],
                            "reference": {"incoming": ref.write.incoming, "up": ref.write.stock_up,
                                          "outgoing": ref.write.outgoing, "layout": ref.layout},
                            "edits": edits})
        plans[seed] = {"study": PLAN, "seed": seed, **lineage, "source_articles": len(rows),
                       "admitted_articles": len(private_matches), "stock_execution_sha256": fit_receipts[seed]["execution_sha256"],
                       "stock_native_rows_sha256": fit_receipts[seed]["native_rows_sha256"],
                       "checkpoints_sha256": fit_receipts[seed]["checkpoints_sha256"], "rows": records}
    return plans


def assess(rows, raw_tapes, receipts, lineage):
    decoded = {seed: decode_fit(raw_tapes[seed], rows) for seed in gate.SEEDS}
    # The physical match receives captured residual/write rows alone.
    mask, private_matches, dose = physical_review(decoded, rows)
    ids = [row["id"] for row in rows]
    bands = np.asarray([int(row["prompt_width"] > 4096) for row in rows], dtype=np.int64)
    lengths = np.asarray([len(row["target"]) for row in rows], dtype=np.int64)
    geometry = gate.geometry_gate(ids, bands, mask)
    values = stock_measures(decoded, len(rows))
    stock = gate.stock_gate(values[0], ids, bands, first=values[1], summed=values[2], answer_tokens=lengths)
    advance = geometry["passed"] and stock["passed"]
    safe = {"study": STUDY, **lineage, "source_articles": len(rows), "development_only": True,
            "fit_receipts": {str(seed): receipts[seed] for seed in gate.SEEDS},
            "native_stock_score": stock, "physical": geometry, "physical_diagnostics": dose,
            "continuation_authorized": advance, "edit_continuations_run": False}
    return safe, make_plans(decoded, private_matches, rows, lineage, receipts) if advance else {}


def publish(destination, safe, plans):
    native.owner_dir(destination.parent)
    require(not os.path.lexists(destination), "review output already exists")
    stage = Path(mkdtemp(prefix=".nq-stock-review-", dir=destination.parent))
    try:
        plan_pins = {}
        for seed, payload in sorted(plans.items()):
            name = f"plan-{seed}.private.pt"
            fd = os.open(stage / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            with (stage / name).open("rb") as stream:
                plan_pins[str(seed)] = file_digest(stream, "sha256").hexdigest()
        native.write_once(stage / "review.safe.json", {**safe, "continuation_plan_sha256": plan_pins})
        os.rename(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


@torch.inference_mode()
def run(args):
    native.owner_dir(args.stage)
    native.owner_dir(args.wire.parent)
    require(args.protocol_sha256 == PROTOCOL_SHA256, "wrong independently frozen NQ development protocol")
    native.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    wire = native.read_json(args.wire, args.wire_sha256, private=True)
    rows = admit_wire(wire, args.protocol_sha256)
    authority = native.fit_authority(args.fit_authority)
    lineage = {"protocol_sha256": args.protocol_sha256, "source_manifest_sha256": args.source_manifest_sha256,
               "wire_sha256": args.wire_sha256, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
               "fit_authority_sha256": native.FIT_AUTHORITY_SHA256}
    torch.set_num_threads(1)
    tapes, receipts = load_attested(args.stage, args.fit, lineage, authority, len(rows))
    safe, plans = assess(rows, tapes, receipts, lineage)
    publish(args.out, safe, plans)
    with (args.out / "review.safe.json").open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), "review.safe.json")


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("stage", "protocol", "wire", "fit-authority", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("protocol-sha256", "wire-sha256", "source-manifest-sha256"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--fit", nargs=3, action="append", required=True, metavar=("SEED", "EXECUTION_SHA", "JOB"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
