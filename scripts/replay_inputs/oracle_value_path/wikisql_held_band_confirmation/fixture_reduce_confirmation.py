"""Generated cases for ordered opening, nomination, exact fidelity and inference."""

from argparse import Namespace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reduce_confirmation as r
from fixture_reduce_layer_band import active_audit

sys.path.insert(0, str(r.HERE.parents[1] / "wikisql_held_edge_source"))
import confirm_source as source  # noqa: E402


N = 4


def digest(value):
    return sha256(value.encode()).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def write(path, content):
    raw = content if isinstance(content, bytes) else encode(content)
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


def synthetic_panels(count=N):
    shape = (3, count, 3, 2)
    offsets = np.arange(count)[None, :, None, None] / 16
    return {
        r.STOCK: np.full(shape, 1.),
        r.ALL_CUT: np.full(shape, -.25),
        r.ALL_ROTATED: np.full(shape, .75),
        r.CUT: np.full(shape, -.25),
        r.CUT_ROTATED: np.full(shape, .25) + offsets,
        r.RETAIN: np.full(shape, 1.),
        r.RETAIN_ROTATED: np.full(shape, .375) + offsets / 2,
    }


def reduce_arrays(panels):
    opened = []

    def load(phase):
        opened.append(phase)
        return {arm: panels[arm] for arm in r.PHASE_ARMS[phase]}, {}

    result = r.summarize_phases(load, panels[r.STOCK].shape[1], {})
    assert result["opened_phases"] == opened
    return result


def test_statistics():
    result = reduce_arrays(synthetic_panels())
    assert result["decision"] == "held_band_pass"
    assert result["band"]["near_stock"]["claim_authorized"]
    assert result["scores"][r.STOCK]["strict_both_worlds_both_orders"]["correct"] == 12
    assert result["scores"][r.RETAIN]["strict_both_worlds_both_orders"]["correct"] == 12
    assert result["all_layer"]["rotated_minus_cut"]["factual_changed"]["mean"] == 1.
    assert result["band"]["retain_minus_all_cut"]["factual_changed"]["mean"] == 1.25
    cut = .5 + np.arange(N) / 16
    retain = .625 - np.arange(N) / 32
    roster = np.random.Generator(np.random.PCG64(738173)).integers(N, size=(20_000, N))
    centered = np.maximum(abs(cut[roster].mean(axis=1) - cut.mean()),
                          abs(retain[roster].mean(axis=1) - retain.mean()))
    expected_half = float(np.quantile(centered, .95))
    assert math.isclose(result["band"]["simultaneous_95_half_width"], expected_half)

    stock_fail = synthetic_panels()
    stock_fail[r.STOCK][0, :3, 1, 1] = 0.
    stock_result = reduce_arrays(stock_fail)
    assert stock_result["decision"] == "stop_held_stock_competence"
    assert stock_result["stock_gate"]["joint_pooled_at_least_60_percent"]
    assert not stock_result["stock_gate"]["joint_each_fit_at_least_50_percent"]
    assert "all_layer" not in stock_result and "band" not in stock_result

    control_fail = synthetic_panels()
    control_fail[r.ALL_ROTATED][0].fill(-.5)
    control_result = reduce_arrays(control_fail)
    assert control_result["decision"] == "stop_held_all_layer_control" and "band" not in control_result
    assert control_result["all_layer"]["gate"]["point_at_least_0p20"]
    assert not control_result["all_layer"]["gate"]["all_three_fixed_fits_positive"]

    near_miss = synthetic_panels()
    near_miss[r.RETAIN].fill(.75)
    near_miss[r.RETAIN_ROTATED].fill(.25)
    close = reduce_arrays(near_miss)
    assert close["decision"] == "held_band_pass" and not close["band"]["near_stock"]["claim_authorized"]
    assert close["band"]["near_stock"]["strict_accuracy_lower_exceeds_minus_5_points"]
    assert not close["band"]["near_stock"]["margin_lower_exceeds_minus_0p20"]

    recovery_miss = synthetic_panels()
    recovery_miss[r.RETAIN].fill(-.5)
    recovery_miss[r.RETAIN_ROTATED].fill(-1)
    no_recovery = reduce_arrays(recovery_miss)
    assert no_recovery["decision"] == "held_band_miss"
    assert all(row["gate"]["passed"] for row in no_recovery["band"]["primary"].values())
    assert not no_recovery["band"]["positive_recovery_over_all_cut"]

    simultaneous_miss = synthetic_panels()
    simultaneous_miss[r.CUT_ROTATED].fill(0.)
    simultaneous_miss[r.CUT_ROTATED][:, 0] = -2.
    simultaneous_miss[r.CUT_ROTATED][:, 1] = 2.
    simultaneous_miss[r.CUT_ROTATED][:, 2] = -2.
    simultaneous_miss[r.CUT_ROTATED][:, 3] = 2.
    conditional = reduce_arrays(simultaneous_miss)
    effect = conditional["band"]["primary"]["rotated_cut_minus_cut"]
    assert effect["gate"]["point_at_least_0p20"] and not effect["gate"]["lower_bound_positive"]
    assert conditional["decision"] == "held_band_miss"


def build_source(args):
    handoff = args.handoff
    handoff.mkdir(mode=0o700)
    for name in ("worker", "owner"):
        (handoff / name).mkdir(mode=0o700)
    wire, geometry, key = [], [], []
    for case in range(N):
        ident = digest(f"generated-case-{case}")
        signs = [0, 1] if case % 2 else [1, 0]
        offset = case % 3
        roles = r.WORLDS[offset:] + r.WORLDS[:offset]
        worlds = [{"role": role, "expected": signs[::-1] if role == "changed" else signs} for role in roles]
        observations = [[([128000] + [100 + index] * 619 + [200 + mirror] * 20)
                         for mirror in range(2)] for index in range(3)]
        wire.append({"id": ident, "presentations": observations})
        geometry.append({"id": ident, "width": 640, "question_start": 550, "preoption": 619,
                         "receiver": 620, "evidence": [64, 65], "background": [128, 129]})
        key.append({"id": ident, "family": digest(f"generated-family-{case}"), "worlds": worlds})
    sheets = {}
    for group, filename, rows in (("worker", source.WORKER_WIRE, wire),
                                  ("worker", source.WORKER_GEOMETRY, geometry),
                                  ("owner", source.OWNER_ORIENTATION, key)):
        sheets[filename] = write(handoff / group / filename, {"study": source.STUDY, "rows": rows})
    lineage = source.lineage(r.CONFIRMATION_PIN, args.prefix_manifest_sha256)
    qualification = write(handoff / source.QUALIFICATION, {**lineage, "status": "source-capacity-pass",
                          "qualified_independent_components": N, "required_independent_components": N,
                          "prior_prefix_excluded_components": source.prefix.PREFIX_COUNT, "selected_reserved_family_overlap": 0,
                          "model_evaluated": False, "source_only": True})
    manifest = {**lineage, "cases": N, "source_qualification_sha256": qualification,
                "files_sha256": sheets, "model_executed": False, "worker_contains_answer_orientation": False}
    args.handoff_sha256 = write(handoff / source.MANIFEST, manifest)
    return manifest, key


def write_pages(args, source_manifest, keys, panels=None):
    panels = synthetic_panels() if panels is None else panels
    prior_by_seed = {seed: None for seed in r.SEEDS}
    page_audit = {arm: [active_audit(r.band.action_for(arm, layer)) for layer in r.LAYERS] for arm in panels}
    for phase, arms in r.PHASE_ARMS.items():
        for fit, seed in enumerate(r.SEEDS):
            out = args.stage / r.page_name(seed, phase)
            records = []
            for case, key in enumerate(keys):
                worlds = []
                for world in key["worlds"]:
                    index = r.WORLDS.index(world["role"])
                    margins = {arm: [float(x) * (2 * bit - 1) for x, bit in zip(panels[arm][fit, case, index],
                                                                               world["expected"], strict=True)]
                               for arm in arms}
                    worlds.append({"margins": margins, "audit": {arm: page_audit[arm] for arm in arms}})
                records.append({"id": key["id"], "width": 640, "worlds": worlds})
            info = r.expected_page_identity(source_manifest, args, seed)
            prior_by_seed[seed] = write(out, dict(info, study=r.WORKER_STUDY, phase=phase.replace("-", "_"),
                                                   job_id=str(101 + fit), records=records,
                                                   prior_page_sha256=prior_by_seed[seed]))
    pin_pages(args)


def pin_pages(args):
    listing = "".join(f"{r.band.file_pin(args.stage / name)}  {name}\n"
                      for seed in r.SEEDS for phase in r.PHASE_ARMS for name in (r.page_name(seed, phase),))
    args.page_manifest_sha256 = write(args.page_manifest, listing.encode())


def raises(fn, reason):
    try:
        fn()
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError("sealed generated source drift was accepted")


def test_custody(root):
    protocol = r.HERE / "CONFIRMATION_PROTOCOL.md"
    args = Namespace(handoff=root / "handoff", stage=root / "stage", protocol=protocol,
                     protocol_sha256=r.CONFIRMATION_PIN, prefix_manifest_sha256=digest("generated-prefix"),
                     nomination_receipt=root / "nomination.safe.json", page_manifest=root / "pages.sha256")
    args.stage.mkdir(mode=0o700)
    for seed in r.SEEDS:
        (args.stage / f"held-band-{seed}").mkdir(mode=0o700)
    nominee = {"study": r.band.STUDY, "nominee": r.NOMINEE, "decision": "one_band_nominated", "eligible_bands": [r.NOMINEE],
               "bands": {r.NOMINEE: {"gate": {"passes": True}}}, "sources_paired": N, "fixed_seeds": r.SEEDS,
               "protocol_sha256": r.PROSPECT_PIN, "public_held_gate_sha256": r.PRIOR_HELD_PIN,
               "worker_source_checkpoint_sha256_by_seed": {str(seed): fit[1] for seed, fit in r.FITS.items()},
               "development_receipt_sha256": r.DEVELOPMENT_ALL_LAYER_PIN, "audit": {"held_worlds_used_in_selection": False}}
    nomination_pin = write(args.nomination_receipt, nominee)
    with patch.multiple(r, CASES=N, SELECTOR_PIN=nomination_pin), patch.multiple(source, CASES=N, DEVELOPMENT_PIN=nomination_pin):
        manifest, keys = build_source(args)
        write_pages(args, manifest, keys)
        valid = r.reducer(args)
        assert valid["decision"] == "held_band_pass"
        assert valid["jobs_by_seed"] == dict(zip(r.SEEDS, ("101", "102", "103"), strict=True))
        assert valid["band"]["near_stock"]["claim_authorized"]
        assert valid["dose"][r.BAND_PHASE]["by_arm"][r.RETAIN]["all_active"]["active_mirror_writes"] == 3 * N * 3 * 2 * 24
        assert all(row["id"] not in encode(valid).decode() and row["family"] not in encode(valid).decode() for row in keys)
        assert r.reducer(args) == valid

        target = args.stage / r.page_name(r.SEEDS[1], r.BAND_PHASE)
        original = target.read_bytes()
        write(target, original + b" ")
        with patch.object(source, "load_owner", wraps=source.load_owner) as owner_key:
            raises(lambda: r.reducer(args), "externally committed digest")
            owner_key.assert_not_called()
        write(target, original)

        modified = json.loads(original)
        modified["prior_page_sha256"] = digest("wrong predecessor")
        write(target, modified)
        pin_pages(args)
        raises(lambda: r.reducer(args), "predecessor")

        modified = json.loads(original)
        modified["records"][0]["worlds"][0]["margins"]["1-8.cut_band"] = [0., 0.]
        write(target, modified)
        pin_pages(args)
        raises(lambda: r.reducer(args), "unapproved outcomes")

        panels = synthetic_panels()
        panels[r.STOCK].fill(0.)
        write_pages(args, manifest, keys, panels)
        for phase in (r.ALL_LAYER_PHASE, r.BAND_PHASE):
            for seed in r.SEEDS:
                write(args.stage / r.page_name(seed, phase), f"hashed but unparseable {phase} {seed}".encode())
        pin_pages(args)
        stopped = r.reducer(args)
        assert stopped["decision"] == "stop_held_stock_competence" and list(stopped["dose"]) == [r.STOCK_PHASE]

        panels = synthetic_panels()
        panels[r.ALL_ROTATED].fill(-.25)
        write_pages(args, manifest, keys, panels)
        for seed in r.SEEDS:
            write(args.stage / r.page_name(seed, r.BAND_PHASE), f"hashed but unparseable band {seed}".encode())
        pin_pages(args)
        stopped = r.reducer(args)
        assert stopped["decision"] == "stop_held_all_layer_control" and r.BAND_PHASE not in stopped["dose"]


def main():
    test_statistics()
    with TemporaryDirectory(prefix="generated-held-band-owner-") as directory:
        test_custody(Path(directory))
    print("Generated held-band gate order, unopened pages, source/fit parity, and simultaneous intervals passed.")


if __name__ == "__main__":
    main()
