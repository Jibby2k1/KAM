"""Invented receipts, BF16 boundary rows, and owner publication smoke checks."""

from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import review_stock as review


PIN = "a" * 64
LINEAGE = {name: PIN for name in ("protocol_sha256", "source_manifest_sha256", "wire_sha256",
                                 "runtime_sha256", "fit_authority_sha256")}


def rejects(action, expected):
    try:
        action()
    except ValueError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError("An invented invalid row, attestation or output was accepted.")


def invented_rows():
    rows = []
    for ordinal in range(48):
        width = 2049 if ordinal < 24 else 4097
        base = review.native.HEADER + [42] * (width - len(review.native.HEADER) - len(review.native.SUFFIX)) + review.native.SUFFIX
        removed, sham = base.copy(), base.copy()
        removed[5] = 43
        sham[6] = 44
        rows.append({"id": f"{ordinal:064x}", "prompt_width": width, "receiver": 12,
                     "views": dict(zip(review.STOCK_WORLDS, (base, removed, sham), strict=True)),
                     "target": [10] if ordinal % 2 else [10, 11]})
    pinned = {name: PIN for name in ("protocol_sha256", "manifest_sha256", "fixture_sha256", "shards_sha256")}
    pinned.update(tokenizer_sha256=review.native.TOKENIZER_SHA256,
                  tokenizer_config_sha256=review.native.TOKENIZER_CONFIG_SHA256)
    return review.admit_wire({"study": "kam-nq-upstream-development-capsule-v1", "pins": pinned, "rows": rows}, PIN)


def invented_tape(rows, *, physical_limit=48, score_lift=.25):
    x = torch.zeros(review.HIDDEN, dtype=torch.bfloat16)
    x[0] = 2.
    stock = torch.zeros_like(x)
    stock[0] = .25
    removed, sham = stock.clone(), stock.clone()
    removed[1], sham[2] = .5, .5
    entries = []
    for arm, age, ordinal in product(review.gate.ARMS, review.gate.AGES, range(len(rows))):
        row = rows[ordinal]
        length = len(row["target"])
        turns = row["prompt_width"] + length - 1
        layout = ([1, turns, review.HIDDEN], [turns * review.HIDDEN, review.HIDDEN, 1], 0, "torch.bfloat16", "cuda:0")
        fields = {}
        for role, up, score in zip(review.STOCK_WORLDS, (stock, removed, sham), (-2.5, -3., -3. + score_lift), strict=True):
            donor = up if ordinal < physical_limit else stock
            fields[role] = {"mean": score, "first": score, "summed": score * length,
                            "incoming": x, "up": donor, "outgoing": x + donor, "layout": layout}
        # The native worker rotates wire dictionary iteration order.
        entries.append({"id": row["id"], "arm": arm, "age": age, "worlds": dict(reversed(list(fields.items())))})
    return entries


def save_attested(root, sources, *, output_size):
    checkpoint = {arm: {str(age): PIN for age in review.gate.AGES} for arm in review.gate.ARMS}
    authority = {"fits": {str(seed): {arm: {"checkpoints": checkpoint[arm]} for arm in review.gate.ARMS}
                          for seed in review.gate.SEEDS}}
    refs = []
    for offset, seed in enumerate(review.gate.SEEDS):
        canary, stock = (root / f"{phase}-{seed}" for phase in ("canary", "stock"))
        for folder in (canary, stock):
            folder.mkdir(mode=0o700)
        common = {"study": review.STOCK_STUDY, "seed": seed, **LINEAGE,
                  "native_precision": review.native.REFERENCE_PRECISION, "checkpoints_sha256": checkpoint,
                  "prediction_mode": "fixed_teacher_forced_gold", "native_score_rows_only": True,
                  "four_matched_states": True, "edit_continuations_run": False}
        canary_receipt = canary / "execution.safe.json"
        review.native.write_once(canary_receipt, {**common, "phase": "canary", "job_id": str(100 + offset),
                                                 "articles": 2, "canary_sha256": None, "native_row_capture_sha256": None})
        tape_path = stock / "native-rows.private.pt"
        torch.save(sources[seed], tape_path)
        stock_receipt = stock / "execution.safe.json"
        review.native.write_once(stock_receipt, {**common, "phase": "stock", "job_id": str(200 + offset), "articles": output_size,
                                                "canary_sha256": sha256(canary_receipt.read_bytes()).hexdigest(),
                                                "native_row_capture_sha256": sha256(tape_path.read_bytes()).hexdigest()})
        refs.append((str(seed), sha256(stock_receipt.read_bytes()).hexdigest(), str(200 + offset)))
    return refs, authority


def tamper_cell(row_tape, key, replacement):
    result = row_tape.copy()
    result[0] = entry = row_tape[0].copy()
    entry["worlds"] = entry["worlds"].copy()
    world = entry["worlds"]["intact"] = entry["worlds"]["intact"].copy()
    world[key] = replacement
    return result


def lineage_smoke(root, rows):
    raw = invented_tape(rows)
    rejects(lambda: review.decode_fit(raw[1:] + raw[:1], rows), "exact arm")
    fake_outgoing = torch.zeros(review.HIDDEN, dtype=torch.bfloat16)
    rejects(lambda: review.decode_fit(tamper_cell(raw, "outgoing", fake_outgoing), rows), "represented native addition")
    strange = ([1, 2050, review.HIDDEN], [1, 1, 1], 0, "torch.bfloat16", "cuda:0")
    rejects(lambda: review.decode_fit(tamper_cell(raw, "layout", strange), rows), "overlaps")
    sources = dict.fromkeys(review.gate.SEEDS, raw)
    refs, authority = save_attested(root, sources, output_size=len(rows))
    tapes, receipts = review.load_attested(root, refs, LINEAGE, authority, len(rows))
    assert list(tapes) == list(review.gate.SEEDS) and len(tapes[review.gate.SEEDS[0]]) == 4 * len(rows)

    damaged = root / f"stock-{review.gate.SEEDS[-1]}" / "native-rows.private.pt"
    original = damaged.read_bytes()
    damaged.write_bytes(original + b"x")
    old = review.torch.load
    try:
        def must_not_load(*args, **kwargs):
            raise AssertionError("A tape was deserialized before verifying the third independently pinned seal.")
        review.torch.load = must_not_load
        rejects(lambda: review.load_attested(root, refs, LINEAGE, authority, len(rows)), "SHA-256 commitment")
    finally:
        review.torch.load = old
        damaged.write_bytes(original)
    return tapes, receipts


def test_review():
    rows = invented_rows()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        tapes, receipts = lineage_smoke(root, rows)
        decoded = {seed: review.decode_fit(tapes[seed], rows) for seed in review.gate.SEEDS}
        mask, decisions, diagnostics = review.physical_review(decoded, rows[:1])
        assert mask.tolist() == [True] and len(decisions[0]) == 12 and diagnostics["cell_counts"]["matched"] == 12

        # Smoke the aggregate and both release branches with fabricated complete
        # review cells from the real physical primitive above. This keeps fixture
        # runtime independent of the 56 real articles' bisection budget.
        real_review = review.physical_review
        try:
            review.physical_review = lambda _t, _r: (
                np.ones(len(rows), dtype=bool), dict.fromkeys(range(len(rows)), decisions[0]), diagnostics)
            safe, plans = review.assess(rows, tapes, receipts, LINEAGE)
            assert safe["continuation_authorized"] and set(plans) == set(review.gate.SEEDS)
            location = root / "passed"
            review.publish(location, safe, plans)
            parsed = json.loads((location / "review.safe.json").read_text())
            assert len(parsed["continuation_plan_sha256"]) == 3 and parsed["native_stock_score"]["passed"]
            assert not any(row["id"] in json.dumps(parsed) for row in rows)
            for seed in review.gate.SEEDS:
                sealed = location / f"plan-{seed}.private.pt"
                assert sealed.stat().st_mode & 0o777 == 0o600
                assert parsed["continuation_plan_sha256"][str(seed)] == sha256(sealed.read_bytes()).hexdigest()
                payload = torch.load(sealed, map_location="cpu", weights_only=True)
                assert set(payload["rows"][0]["reference"]) == {"incoming", "up", "outgoing", "layout"}
                assert set(payload["rows"][0]["edits"]) == set(review.PATCH_WORLDS)
                assert len(payload["rows"]) == 4 * len(rows)

            review.physical_review = lambda _t, _r: (
                np.zeros(len(rows), dtype=bool), {}, diagnostics)
            stopped, plans = review.assess(rows, tapes, receipts, LINEAGE)
            assert not stopped["continuation_authorized"] and not plans
            location = root / "stopped"
            review.publish(location, stopped, plans)
            assert {path.name for path in location.iterdir()} == {"review.safe.json"}
            rejects(lambda: review.publish(location, stopped, plans), "output already exists")
        finally:
            review.physical_review = real_review


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    test_review()
    print("Invented sealed receipts, exact BF16/layout, true 12-state dose, and conditional private-plan publication passed.")
