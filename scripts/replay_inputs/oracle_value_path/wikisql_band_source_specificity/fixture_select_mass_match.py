"""Generated cases for fixed-fit mass selection, lineage and private release."""

from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import select_mass_match as m
import source_geometry as geometry


N = 9


def digest(value):
    return sha256(value.encode()).hexdigest()


def write(path, obj):
    value = obj if isinstance(obj, bytes) else m.encoded(obj)
    path.write_bytes(value)
    path.chmod(0o600)
    return sha256(value).hexdigest()


def geometry_rows():
    states = ("matched",) * 6 + m.GEOMETRY_FAILURES
    candidates = ([76, 202], [83, 204], [143, 270])
    rows = []
    for index, state in enumerate(states):
        evidence = [] if state == "empty_nonanchor" else [75, 200]
        backgrounds = []
        if state == "matched":
            for positions in candidates:
                errors = [abs(a - b) for a, b in zip(evidence, positions, strict=True)]
                backgrounds.append({"positions": positions, "total_distance": sum(errors),
                                    "within_64": sum(x <= 64 for x in errors)})
        rows.append({"id": digest(f"invented-case-{index}"), "width": 640, "question_start": 550, "preoption": 619,
                     "receiver": 620, "anchor": list(range(1, 64)), "evidence": evidence,
                     "backgrounds": backgrounds, "match_status": state})
    return rows


def matrix(value):
    return np.full((8, 32), value).tolist()


def fit_groups(case, fit, row):
    anchors = matrix(.875)
    e, alternatives = {
        0: (.625, (.75, .875, 1.)),  # inclusive exactly .2 relative error
        1: (.5, ((.25, .5, .75)[fit], .5625, .75)),  # fit-average before absolute error
        2: (.5, (.5625, .4375, .75)),  # exact equal scores, frozen candidate rank wins
        3: (.5, (.5, .53125, .75)),  # coordinate error, not absolute mean difference
        4: (0., (0., .25, .5)),  # no match even when the optional distance-zero candidate exists
        5: (.5, (.625, .75, .875)),  # too much relative error
        6: (None, ()),
        7: (.5, ()),
        8: (.5, ()),
    }[case]
    bg = [matrix(x) for x in alternatives]
    if case == 3:
        bg[0] = np.tile([.375, .625] * 16, (8, 1)).tolist()
    return {"id": row["id"], "width": row["width"], "receivers": row["width"] - row["receiver"],
            "match_status": row["match_status"], "group_profiles": {
                "anchor": anchors, "evidence": None if e is None else matrix(e), "backgrounds": bg}}


def bind(args):
    text = "".join(f"{m.band.file_pin(args.stage / m.tape_name(seed))}  {m.tape_name(seed)}\n" for seed in m.SEEDS)
    args.stock_manifest_sha256 = write(args.stock_manifest, text.encode())


def setup(root):
    args = Namespace(geometry_stage=root / "geometry", stage=root / "tapes", stock_manifest=root / "tapes.sha256",
                     development_receipt=root / "nominee.safe.json", edge_development_receipt=root / "edge.safe.json",
                     protocol=m.HERE / "PROTOCOL.md", out=root / "release")
    for folder in (args.geometry_stage, args.stage):
        folder.mkdir(mode=0o700)
    parent = {"study": m.band.LEGACY_STUDY, "seeds": m.SEEDS,
              "references_sha256_by_seed": {str(seed): {"adapter_sha256": digest(f"adapter-{seed}")} for seed in m.SEEDS}}
    parent_pin = write(args.edge_development_receipt, parent)
    nomination = {"study": m.band.STUDY, "nominee": "9-16", "eligible_bands": ["9-16"], "decision": "one_band_nominated",
                  "bands": {"9-16": {"gate": {"passes": True}}},
                  "audit": {"held_worlds_used_in_selection": False}, "fixed_seeds": m.SEEDS, "sources_paired": N,
                  "layout_manifest_sha256": geometry.LAYOUT_PIN, "layout_wire_sha256": digest("fictional blinded input wire"),
                  "boundary_sha256": digest("fictional boundary"), "tokenizer_sha256": digest("fictional tokenizer"),
                  "development_receipt_sha256": parent_pin,
                  "worker_tape_sha256_by_seed": {str(s): digest(f"archive-{s}") for s in m.SEEDS},
                  "worker_source_checkpoint_sha256_by_seed": {str(s): digest(f"source-{s}") for s in m.SEEDS}}
    nomination_pin = write(args.development_receipt, nomination)
    return args, parent, parent_pin, nomination, nomination_pin


def setup_geometry_and_tapes(args, parent, nomination):
    rows = geometry_rows()
    wire_pin = digest("fictional blinded input wire")
    args.geometry_manifest_sha256, _ = geometry.freeze(
        args.geometry_stage, rows, [{"available_foil_tokens": 10, "nonanchor_overlaps_sham": False}] * N,
        {"wire_sha256": wire_pin, "strict_layout_sha256": geometry.LAYOUT_PIN,
         "boundary_receipt_sha256": nomination["boundary_sha256"], "tokenizer_sha256": nomination["tokenizer_sha256"]})
    for index, seed in enumerate(m.SEEDS):
        tape = {"study": m.WORKER_STUDY, "phase": "stock_only", "seed": seed, "array_index": index,
                "job_id": str(405 + index), "paired_components": N, "nominee": list(m.NOMINEE),
                "layers": list(m.LAYERS), "query_heads": m.HEADS, "worlds_per_case": 3, "mirrors_per_world": 2,
                "protocol_sha256": m.PROTOCOL_PIN, "geometry_manifest_sha256": args.geometry_manifest_sha256,
                "wire_sha256": wire_pin, "development_receipt_sha256": m.SELECTOR_PIN,
                "archived_worker_tape_sha256": nomination["worker_tape_sha256_by_seed"][str(seed)],
                "adapter_sha256": parent["references_sha256_by_seed"][str(seed)]["adapter_sha256"],
                "source_checkpoint_sha256": nomination["worker_source_checkpoint_sha256_by_seed"][str(seed)],
                "stock_logits_exact": True, "stock_margins_exact": True, "archived_stock_margins_exact": True,
                "records": [fit_groups(i, index, row) for i, row in enumerate(rows)]}
        write(args.stage / m.tape_name(seed), tape)
    bind(args)
    return rows


def assert_reject(fn, clue):
    try:
        fn()
    except ValueError as error:
        assert clue in str(error), str(error)
    else:
        raise AssertionError("the generated invalid stock evidence was accepted")


def test(root):
    args, parent, parent_pin, nomination, nomination_pin = setup(root)
    with (patch.multiple(m, CASES=N, SELECTOR_PIN=nomination_pin),
          patch.multiple(geometry, CASES=N, DEVELOPMENT_PIN=nomination_pin),
          patch.object(m.band, "DEVELOPMENT_PIN", parent_pin)):
        rows = setup_geometry_and_tapes(args, parent, nomination)
        roster, report = m.choose(args)
        assert report["geometry_matched_families"] == 6 and report["mass_matched_families"] == 4
        assert report["mass_match_status_counts"] == {"matched": 4, "zero_evidence_mass": 1,
                                                       "mass_error_above_20_percent": 1,
                                                       **dict.fromkeys(m.GEOMETRY_FAILURES, 1)}
        assert report["best_mass_rank_tied_families"] == 1
        assert report["selected_distance_rank_counts"] == {0: 3, 1: 1}
        assert [row["selected_mass_distance_rank"] for row in roster["rows"]] == [0, 0, 0, 1, None, None, None, None, None]
        assert [row["id"] for row in roster["rows"]] == [row["id"] for row in rows]
        assert roster["rows"][4]["best_mass_distance_rank"] == 0
        chosen = report["accepted_mass_matches_nearest_vs_selected"]
        assert chosen["best_minus_nearest_token_distance_l1"]["min_max"] == [0., 9.]
        assert chosen["best_minus_nearest_absolute_mass_error"]["min_max"] == [-.09375, 0.]
        assert chosen["best_relative_mass_error"]["min_max"] == [0., .2]
        assert all(row["id"] not in m.encoded(report).decode() for row in rows)
        assert m.choose(args) == (roster, report)
        receipt = m.release(args.out, roster, report)
        private = args.out / m.PRIVATE_FILENAME
        assert args.out.stat().st_mode & 0o777 == 0o700 and private.stat().st_mode & 0o777 == 0o600
        assert receipt["private_roster_sha256"] == m.band.file_pin(private, private=True)
        assert json.loads((args.out / m.SAFE_FILENAME).read_bytes()) == json.loads(m.encoded(receipt))

        path = args.stage / m.tape_name(m.SEEDS[-1])
        original = path.read_bytes()
        write(path, original + b" ")
        with patch.object(geometry, "admit_roster", wraps=geometry.admit_roster) as source:
            assert_reject(lambda: m.choose(args), "failed its sealed digest")
            source.assert_not_called()
        write(path, original)
        changed = json.loads(original)
        changed["archived_stock_margins_exact"] = False
        write(path, changed)
        bind(args)
        assert_reject(lambda: m.choose(args), "stock fidelity")
        changed = json.loads(original)
        changed["records"][0]["group_profiles"]["backgrounds"][0][0].pop()
        write(path, changed)
        bind(args)
        assert_reject(lambda: m.choose(args), "attention mass profile")
        changed = json.loads(original)
        changed["records"][2]["group_profiles"]["backgrounds"].pop()
        write(path, changed)
        bind(args)
        assert_reject(lambda: m.choose(args), "frozen source and distance ranks")
        write(path, original)
        bind(args)
        assert m.choose(args) == (roster, report)


def main():
    with TemporaryDirectory(prefix="generated-stock-mass-selection-") as tmp:
        test(Path(tmp))
    print("Generated stock authority, fit-mean order, rank ties, 20% caliper, misses and sealed release passed.")


if __name__ == "__main__":
    main()
