"""Generated checks for locked cohorts, exact edits, role order and paired effects."""

from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reduce_specificity as r
from fixture_reduce_layer_band import active_audit


N = 6


def pin(label):
    return sha256(label.encode()).hexdigest()


def write(path, value):
    raw = value if isinstance(value, bytes) else r.mass.encoded(value)
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


def source_rows():
    cases, keys, audits = [], [], []
    states = ("matched", "matched", "matched", "insufficient_pool", "empty_nonanchor", "no_caliper_assignment")
    for i, state in enumerate(states):
        ident = pin(f"invented-case-{i}")
        e = list(range(64, 128)) if state != "empty_nonanchor" else []
        candidates = []
        if state == "matched":
            for shift in (64, 65):
                candidates.append({"positions": [position + shift for position in e], "total_distance": len(e) * shift,
                                   "within_64": len(e) if shift == 64 else 0})
        cases.append({"id": ident, "width": 640, "question_start": 260, "preoption": 619,
                      "receiver": 620, "anchor": list(range(1, 64)), "evidence": e,
                      "backgrounds": candidates, "match_status": state})
        rotation = i % 3
        labels = [0, 1] if i % 2 else [1, 0]
        roles = r.WORLDS[rotation:] + r.WORLDS[:rotation]
        worlds = [{"role": role, "expected": labels[::-1] if role == "changed" else labels} for role in roles]
        keys.append({"id": ident, "family": pin(f"invented-family-{i}"), "worlds": worlds,
                     "geometries": {"aligned_short": {"width": 640, "question_start": 260, "query_rows": [639],
                                                       "native_eligible": True, "evidence_blocks": [0, 1] if e else [0],
                                                       "foil_blocks": [2, 3], "gold_span": [80, 82] if e else [30, 32],
                                                       "sham_span": [200, 202]}}})
        audits.append({"available_foil_tokens": 63, "nonanchor_overlaps_sham": False})
    return cases, keys, audits


def simulated_mass(cases):
    out = []
    for item, case in enumerate(cases):
        candidates = ((.5, .75), (.75, .5), (.75, .8125), (), (), ())[item]
        out.append({"anchor": np.full((8, 32), .875),
                    "evidence": np.full((8, 32), .5) if case["evidence"] else None,
                    "backgrounds": [np.full((8, 32), x) for x in candidates]})
    return [out] * len(r.SEEDS)


def sealed_arms(index, fit, role):
    stock = [1.5, 1.5]
    if index == 4 and fit == 0 and role == "factual":
        stock[1] = -0.
    values = {r.STOCK: stock, r.ANCHOR: [x - .25 for x in stock], r.UNION: [x - .625 for x in stock],
              r.EVIDENCE: [x - .5 for x in stock], r.DISTANCE: [x + index / 8 for x in stock],
              r.MASS: [x + .25 + index / 8 for x in stock]}
    if role == "sham":
        values[r.DISTANCE] = [x + .375 for x in values[r.DISTANCE]]
    return values


def rebind(args):
    listing = "".join(f"{r.band.file_pin(args.stage / r.tape_name(seed))}  {r.tape_name(seed)}\n" for seed in r.SEEDS)
    args.edit_manifest_sha256 = write(args.edit_manifest, listing.encode())


def fixture_args(root):
    args = Namespace(stage=root / "edits", edit_manifest=root / "episodes.sha256", geometry_stage=root / "sources",
                     mass_stage=root / "mass", layout_stage=root / "orientations", development_receipt=root / "dev.safe.json",
                     edge_development_receipt=root / "parent.safe.json", protocol=r.HERE / "PROTOCOL.md")
    for path in (args.stage, args.geometry_stage, args.layout_stage):
        path.mkdir(mode=0o700)
    cases, keys, audits = source_rows()
    source = {"strict_layout_sha256": r.geometry.LAYOUT_PIN, "wire_sha256": pin("invented-wire"),
              "boundary_receipt_sha256": pin("invented-boundary"), "tokenizer_sha256": pin("invented-tokenizer"),
              "key_sha256": write(args.layout_stage / "short.key.private.json", {"study": r.band.LAYOUT_STUDY, "rows": keys})}
    parent = {"study": r.band.LEGACY_STUDY, "seeds": r.SEEDS,
              "references_sha256_by_seed": {str(seed): {"adapter_sha256": pin(f"adapter-{seed}")} for seed in r.SEEDS}}
    parent_pin = write(args.edge_development_receipt, parent)
    nominee = {"study": r.band.STUDY, "nominee": "9-16", "eligible_bands": ["9-16"], "decision": "one_band_nominated",
               "bands": {"9-16": {"gate": {"passes": True}}}, "layout_manifest_sha256": source["strict_layout_sha256"],
               "layout_key_sha256": source["key_sha256"], "layout_wire_sha256": source["wire_sha256"],
               "boundary_sha256": source["boundary_receipt_sha256"], "tokenizer_sha256": source["tokenizer_sha256"],
               "audit": {"held_worlds_used_in_selection": False}, "sources_paired": N, "fixed_seeds": r.SEEDS,
               "development_receipt_sha256": parent_pin,
               "worker_tape_sha256_by_seed": {str(seed): pin(f"old-{seed}") for seed in r.SEEDS},
               "worker_source_checkpoint_sha256_by_seed": {str(seed): pin(f"source-{seed}") for seed in r.SEEDS}}
    nominee_pin = write(args.development_receipt, nominee)
    return args, cases, keys, audits, source, parent, nominee, parent_pin, nominee_pin


def sealing(args, cases, keys, audits, source, parent, nominee):
    args.geometry_manifest_sha256, source = r.geometry.freeze(args.geometry_stage, cases, audits, source)
    provides = {"geometry_manifest_sha256": args.geometry_manifest_sha256, "geometry_roster_sha256": source["roster_sha256"],
                "wire_sha256": source["wire_sha256"], "protocol_sha256": r.PROTOCOL_PIN,
                "development_receipt_sha256": r.SELECTOR_PIN, "edge_development_receipt_sha256": r.band.DEVELOPMENT_PIN,
                "stock_profile_manifest_sha256": pin("invented stock roster"),
                "stock_profile_tape_sha256_by_seed": {str(seed): pin(f"stock-{seed}") for seed in r.SEEDS},
                "chooser_sha256": r.band.file_pin(Path(r.mass.__file__))}
    roster, safe = r.mass.summarize(cases, simulated_mass(cases), provides)
    result = r.mass.release(args.mass_stage, roster, safe)
    args.mass_manifest_sha256 = r.band.file_pin(args.mass_stage / r.mass.SAFE_FILENAME)
    shares = {name: provides[name] for name in ("geometry_manifest_sha256", "wire_sha256", "stock_profile_manifest_sha256")}
    shares.update({"mass_match_receipt_sha256": args.mass_manifest_sha256, "mass_match_roster_sha256": result["private_roster_sha256"]})
    audit = [active_audit("cut") for _ in r.LAYERS]
    for fit, seed in enumerate(r.SEEDS):
        claims = r.fits_claims(seed, nominee, parent, shares)
        records = []
        for i, (case, decision, key) in enumerate(zip(cases, roster["rows"], keys, strict=True)):
            info = {name: decision[name] for name in ("distance_status", "mass_match_status", "nearest_distance_rank",
                                                     "selected_mass_distance_rank")}
            counts = r.expected_counts(case, decision)
            worlds = []
            for world in key["worlds"]:
                scores = sealed_arms(i, fit, world["role"])
                margins = {arm: [float(n) * (2 * bit - 1) for n, bit in zip(scores[arm], world["expected"], strict=True)]
                           if counts[arm] is not None else None for arm in r.ARMS}
                worlds.append({"margins": margins, "audit": {arm: [] if arm == r.STOCK else
                               audit if counts[arm] is not None else None for arm in r.ARMS}})
            records.append({"id": case["id"], "width": case["width"], "receivers": 20, "sender_counts": counts,
                            "worlds": worlds, **info})
        write(args.stage / r.tape_name(seed), {**claims, "job_id": str(900 + fit), "records": records})
    rebind(args)


def reject(fn, reason):
    try:
        fn()
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError("invalid edited source release was graded")


def verify_statistics(result):
    assert result["frozen_cohort_sizes"] == {"all": 6, "nonanchor_present": 5, "distance_matched": 3, "mass_matched": 2}
    assert result["scores"][r.STOCK]["strict_both_worlds_both_orders"]["correct"] == 17
    assert result["scores"][r.ANCHOR]["strict_both_worlds_both_orders"]["denominator"] == 18
    assert result["scores"][r.EVIDENCE]["strict_both_worlds_both_orders"]["denominator"] == 15
    assert result["scores"][r.MASS]["strict_both_worlds_both_orders"]["denominator"] == 6
    parts = result["contrasts"]
    assert parts["stock_minus_anchor"]["compared_families"] == 6
    assert parts["stock_minus_anchor"]["factual_changed"]["mean"] == .25
    assert parts["anchor_nonanchor_margin_interaction"]["compared_families"] == 5
    assert parts["anchor_nonanchor_margin_interaction"]["factual_changed"]["mean"] == .125
    primary = parts["distance_background_minus_nonanchor"]
    assert primary["compared_families"] == 3 and primary["unavailable_families"] == 3
    assert primary["worlds"]["factual"]["mean"] == .625
    assert primary["worlds"]["sham"]["mean"] == 1.
    assert parts["mass_background_minus_nonanchor"]["compared_families"] == 2
    assert parts["mass_background_minus_nonanchor"]["factual_changed"]["mean"] == .8125
    pcg = np.random.Generator(np.random.PCG64(738197))
    draws = pcg.integers(3, size=(20_000, 3))
    expected = np.quantile(np.asarray([.5, .625, .75])[draws].mean(axis=1), (.025, .975))
    assert np.allclose(primary["factual_changed"]["paired_95_interval"], expected)
    assert result["dose"][r.MASS]["all"]["active_mirror_writes"] == 3 * 2 * 3 * 2 * 8


def fixture(root):
    args, cases, keys, audits, source, parent, nominee, parent_pin, nominee_pin = fixture_args(root)
    with (patch.multiple(r, CASES=N, SELECTOR_PIN=nominee_pin), patch.multiple(r.mass, CASES=N, SELECTOR_PIN=nominee_pin),
          patch.multiple(r.geometry, CASES=N, DEVELOPMENT_PIN=nominee_pin), patch.object(r.band, "DEVELOPMENT_PIN", parent_pin)):
        sealing(args, cases, keys, audits, source, parent, nominee)
        result = r.reduce(args)
        verify_statistics(result)
        assert all(row["id"] not in r.mass.encoded(result).decode() and row["family"] not in r.mass.encoded(result).decode()
                   for row in keys)
        assert r.reduce(args) == result

        altered = args.stage / r.tape_name(r.SEEDS[1])
        old = altered.read_bytes()
        write(altered, old + b" ")
        with patch.object(r, "read_orientation", wraps=r.read_orientation) as orient:
            reject(lambda: r.reduce(args), "before orientation")
            orient.assert_not_called()
        write(altered, old)
        drift = json.loads(old)
        drift["records"][4]["worlds"][0]["margins"][r.EVIDENCE] = [0., 0.]
        write(altered, drift)
        rebind(args)
        reject(lambda: r.reduce(args), "unavailable comparator")
        drift = json.loads(old)
        drift["records"][1]["selected_mass_distance_rank"] = 0
        write(altered, drift)
        rebind(args)
        reject(lambda: r.reduce(args), "comparator rank")
        drift = json.loads(old)
        drift["archived_combined_cut_margins_exact"] = False
        write(altered, drift)
        rebind(args)
        reject(lambda: r.reduce(args), "native fidelity")
        write(altered, old)
        rebind(args)
        assert r.reduce(args) == result

        no_optional_cohorts = {"all": np.arange(N), "nonanchor_present": np.asarray([0, 1, 2, 3, 5]),
                               "distance_matched": np.asarray([], dtype=int), "mass_matched": np.asarray([], dtype=int)}
        any_panel = np.zeros((3, N, 3, 2), dtype=float)
        no_optional = r.receipt_contrasts(dict.fromkeys(r.ARMS, any_panel), no_optional_cohorts,
                                          lambda subset: np.zeros((4, len(subset)), dtype=int))
        for arm in ("distance_background_minus_nonanchor", "mass_background_minus_nonanchor"):
            assert not no_optional[arm]["available"] and "factual_changed" not in no_optional[arm]


def main():
    with TemporaryDirectory(prefix="generated-edited-source-owner-") as temporary:
        fixture(Path(temporary))
    print("Generated specificity custody, exact cohort denominators, intervention parity and pointwise effects passed.")


if __name__ == "__main__":
    main()
