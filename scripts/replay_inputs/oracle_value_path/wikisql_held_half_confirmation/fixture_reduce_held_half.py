"""Generated-only tests of the independent half-band owner decision and custody."""

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import half_confirmation_source as source
import reduce_held_half as half
from fixture_reduce_confirmation import digest, raises, write
from fixture_reduce_layer_band import active_audit


N = 4


def invented_panels():
    shape = (3, N, 3, 2)
    panels = {half.STOCK: np.full(shape, 1.), half.ALL_CUT: np.full(shape, -.25), half.ALL_ROTATED: np.full(shape, .75)}
    offset = np.arange(N)[None, :, None, None] / 16
    for interval, gain, retention in ((half.PARENT, 1., .875), (half.NOMINEE, .75, .6875)):
        cut, rotated, retain, add_back = half.local_arms(interval)
        panels.update({cut: np.full(shape, -.25), rotated: np.full(shape, gain - .25) + offset,
                       retain: np.full(shape, retention), add_back: np.full(shape, .125) + offset / 4})
    return panels


def statistics(panels):
    opened = []

    def load(phase):
        opened.append(phase)
        return {arm: panels[arm] for arm in half.PHASE_ARMS[phase]}, {}

    result = half.summarize_phases(load, N, {})
    assert opened == result["opened_phases"]
    return result


def test_statistics():
    panels = invented_panels()
    result = statistics(panels)
    assert result["decision"] == "held_half_band_pass" and len(result["scores"]) == 11
    for phase, interval in (("parent_band", half.PARENT), ("half_band", half.NOMINEE)):
        cut, rotated, retain, add_back = half.local_arms(interval)
        cut_effects, retain_effects = ((panels[a] - panels[b]).mean(axis=(0, 2, 3))
                                        for a, b in ((rotated, cut), (retain, add_back)))
        draw = np.random.Generator(np.random.PCG64(738223)).integers(N, size=(20_000, N))
        maxima = np.maximum(abs(cut_effects[draw].mean(axis=1) - cut_effects.mean()),
                            abs(retain_effects[draw].mean(axis=1) - retain_effects.mean()))
        expected_half_width = np.quantile(maxima, .95)
        np.testing.assert_allclose(result[phase]["simultaneous_95_half_width"], expected_half_width)
        assert result["scores"][retain]["strict_both_worlds_both_orders"]["correct"] == 12
    half_result = result["half_band"]
    assert half_result["retain_minus_parent_retain"]["factual_changed"]["mean"] == -.1875
    assert half_result["retain_minus_stock"]["factual_changed"]["mean"] == -.3125
    assert half_result["near_parent_retain"]["claim_authorized"] and not half_result["near_stock"]["claim_authorized"]

    stock_fail = invented_panels()
    stock_fail[half.STOCK][0, :3, 1, 1] = 0.
    result = statistics(stock_fail)
    assert result["decision"] == "stop_held_stock_competence" and result["opened_phases"] == [half.STOCK_PHASE]
    assert result["stock_gate"]["joint_pooled_at_least_60_percent"]
    assert not result["stock_gate"]["joint_each_fit_at_least_50_percent"]

    effect_fail = invented_panels()
    effect_fail[half.ALL_ROTATED][0].fill(-.5)
    result = statistics(effect_fail)
    assert result["decision"] == "stop_held_all_layer_control" and half.PARENT_PHASE not in result["opened_phases"]
    assert result["all_layer"]["gate"]["point_at_least_0p20"]
    assert not result["all_layer"]["gate"]["all_three_fixed_fits_positive"]

    parent_fail = invented_panels()
    _, _, retain, add_back = half.local_arms(half.PARENT)
    parent_fail[retain].fill(-.5)
    parent_fail[add_back].fill(-1.)
    result = statistics(parent_fail)
    assert result["decision"] == "stop_held_parent_band_control" and half.HALF_PHASE not in result["opened_phases"]
    assert all(row["gate"]["passed"] for row in result["parent_band"]["primary"].values())
    assert not result["parent_band"]["positive_recovery_over_all_cut"]

    half_fail = invented_panels()
    cut, rotation, _, _ = half.local_arms(half.NOMINEE)
    half_fail[cut].fill(0.)
    half_fail[rotation][:] = np.array([-2., 2.5, -2., 2.5])[None, :, None, None]
    result = statistics(half_fail)
    gate = result["half_band"]["primary"]["rotated_cut_minus_cut"]["gate"]
    assert result["decision"] == "held_half_band_miss" and result["opened_phases"][-1] == half.HALF_PHASE
    assert gate["point_at_least_0p20"] and all((gate["all_three_fixed_fits_positive"], not gate["lower_bound_positive"]))


def invented_authority(args):
    old = {"study": half.band.STUDY, "nominee": half.PARENT, "decision": "one_band_nominated", "eligible_bands": [half.PARENT],
           "bands": {half.PARENT: {"gate": {"passes": True}}}, "sources_paired": N, "fixed_seeds": half.SEEDS,
           "protocol_sha256": half.prior.PROSPECT_PIN, "public_held_gate_sha256": half.prior.PRIOR_HELD_PIN,
           "development_receipt_sha256": half.prior.DEVELOPMENT_ALL_LAYER_PIN,
           "worker_source_checkpoint_sha256_by_seed": {str(seed): fit[1] for seed, fit in half.prior.FITS.items()},
           "audit": {"held_worlds_used_in_selection": False}}
    old_pin = write(args.nomination_receipt, old)
    held = {"study": half.prior.STUDY, "decision": "held_band_pass", "nominee": half.PARENT, "paired_families": N,
            "fixed_seeds": half.SEEDS, "development_nomination_sha256": old_pin,
            "all_nine_blinded_pages_authenticated_before_owner_orientation": True,
            "stock_gate": {"passed": True}, "all_layer": {"gate": {"passed": True}},
            "band": {"positive_recovery_over_all_cut": True,
                     "primary": {name: {"gate": {"passed": True}} for name in ("cut", "retain")}}}
    held_pin = write(args.held_parent_confirmation, held)
    development = {"study": "kam-wikisql-development-flash-half-band-owner-grade-v1",
                   "protocol_sha256": half.HALF_SCREEN_PROTOCOL_PIN, "development_nomination_sha256": old_pin,
                   "held_confirmation_sha256": held_pin, "parent_band": half.PARENT, "decision": "one_half_nominated",
                   "nominee": half.NOMINEE, "eligible_halves": [half.NOMINEE], "paired_families": N, "fixed_seeds": half.SEEDS,
                   "halves": {half.NOMINEE: {"gate": {"passed": True}}}, "fidelity": {"held_worlds_used_in_selection": False}}
    return old_pin, held_pin, write(args.half_development_receipt, development)


def build_source(args):
    wire, geometry, owner = [], [], []
    for case in range(N):
        ident = digest(f"invented-half-case-{case}")
        signs = [0, 1] if case % 2 else [1, 0]
        shift = case % 3
        roles = half.WORLDS[shift:] + half.WORLDS[:shift]
        worlds = [{"role": role, "expected": signs[::-1] if role == "changed" else signs} for role in roles]
        observations = [[([128000] + [100 + index] * 619 + [200 + mirror] * 20)
                         for mirror in range(2)] for index in range(3)]
        wire.append({"id": ident, "presentations": observations})
        geometry.append({"id": ident, "width": 640, "question_start": 550, "preoption": 619,
                         "receiver": 620, "evidence": [64, 65], "background": [128, 129]})
        owner.append({"id": ident, "family": digest(f"invented-half-family-{case}"), "worlds": worlds})
    scope = source.lineage(half.PROTOCOL_PIN, args.prefix_manifest_sha256)
    pool = digest("invented-separated-pool")
    receipt = {**scope, "status": "source-capacity-pass", "qualified_independent_components": N,
               "required_independent_components": N, "selected_reserved_family_overlap": 0,
               "historic_inspected_prefix_components": [123, 109], "separate_triad_reserved_components": 384,
               "pool_partition_sha256": pool, "source_only": True, "model_evaluated": False}
    sheets = [{"study": source.release.STUDY, "rows": rows} for rows in (wire, geometry, owner)]
    args.handoff_sha256, _ = source.release_cohort(args.handoff.parent, sheets, receipt, scope, pool)
    manifest = source.admit_handoff(args.handoff, args.handoff_sha256, protocol_sha256=half.PROTOCOL_PIN,
                                    prefix_manifest_sha256=args.prefix_manifest_sha256)
    return manifest, owner


def seal_manifest(args):
    paths = [half.page_name(seed, phase) for seed in half.SEEDS for phase in half.PHASE_ARMS]
    listing = "".join(f"{half.band.file_pin(args.stage / path)}  {path}\n" for path in paths)
    args.page_manifest_sha256 = write(args.page_manifest, listing.encode("ascii"))


def write_pages(args, manifest, keys, panels):
    traces = {arm: [active_audit(half.band.action_for(arm, layer)) for layer in half.LAYERS] for arm in panels}
    for fit, seed in enumerate(half.SEEDS):
        previous = None
        for phase, arms in half.PHASE_ARMS.items():
            records = []
            for case, key in enumerate(keys):
                worlds = []
                for row in key["worlds"]:
                    world = half.WORLDS.index(row["role"])
                    scores = {arm: [float(value) * (2 * bit - 1) for value, bit in
                                    zip(panels[arm][fit, case, world], row["expected"], strict=True)] for arm in arms}
                    worlds.append({"margins": scores, "audit": {arm: traces[arm] for arm in arms}})
                records.append({"id": key["id"], "width": 640, "worlds": worlds})
            identity = half.expected_page_identity(manifest, args, seed)
            previous = write(args.stage / half.page_name(seed, phase), {
                **identity, "study": half.WORKER_STUDY, "phase": phase, "job_id": args.job_ids[fit],
                "prior_page_sha256": previous, "records": records})
    seal_manifest(args)


def test_custody(root):
    args = Namespace(handoff=root / "handoff", stage=root / "stage", protocol=half.HERE / "CONFIRMATION_PROTOCOL.md",
                     protocol_sha256=half.PROTOCOL_PIN, prefix_manifest_sha256=source.FIRST_PREFIX_MANIFEST_SHA256,
                     nomination_receipt=root / "nomination.safe.json", held_parent_confirmation=root / "parent.safe.json",
                     half_development_receipt=root / "half.safe.json", page_manifest=root / "scores.sha256",
                     job_ids=["101", "103", "140"])
    args.stage.mkdir(mode=0o700)
    for seed in half.SEEDS:
        (args.stage / f"held-half-{seed}").mkdir(mode=0o700)
    old, held, dev = invented_authority(args)
    with (patch.multiple(half, CASES=N, HELD_PARENT_PIN=held, HALF_DEVELOPMENT_PIN=dev),
          patch.multiple(half.prior, CASES=N, SELECTOR_PIN=old),
          patch.multiple(source, CASES=N, DEVELOPMENT_PIN=old, HELD_PARENT_PIN=held, HALF_DEVELOPMENT_PIN=dev)):
        manifest, keys = build_source(args)
        write_pages(args, manifest, keys, invented_panels())
        result = half.reducer(args)
        assert result["decision"] == "held_half_band_pass"
        assert result["jobs_by_seed"] == dict(zip(half.SEEDS, args.job_ids, strict=True))
        assert result["all_twelve_blinded_pages_authenticated_before_owner_orientation"] is True
        retain = half.local_arms(half.NOMINEE)[2]
        assert result["dose"][half.HALF_PHASE]["by_arm"][retain]["all_active"]["active_mirror_writes"] == 3 * N * 3 * 2 * 28
        safe = json.dumps(result, allow_nan=False)
        assert all(row["id"] not in safe and row["family"] not in safe for row in keys)

        target = args.stage / half.page_name(half.SEEDS[1], half.HALF_PHASE)
        original = target.read_bytes()
        write(target, original + b" ")
        with patch.object(source, "load_owner", wraps=source.load_owner) as owner_key:
            raises(lambda: half.reducer(args), "changed before owner orientation")
            owner_key.assert_not_called()

        modified = json.loads(original)
        modified["prior_page_sha256"] = digest("wrong prior page")
        write(target, modified)
        seal_manifest(args)
        raises(lambda: half.reducer(args), "predecessor")

        modified = json.loads(original)
        modified["records"][0]["worlds"][0]["margins"]["13-16.cut_band"] = [0., 0.]
        write(target, modified)
        seal_manifest(args)
        raises(lambda: half.reducer(args), "unapproved outcomes")

        for failed_phase, arm in ((half.STOCK_PHASE, half.STOCK), (half.ALL_LAYER_PHASE, half.ALL_ROTATED),
                                  (half.PARENT_PHASE, half.local_arms(half.PARENT)[1])):
            panels = invented_panels()
            panels[arm].fill(-1.)
            write_pages(args, manifest, keys, panels)
            phases = list(half.PHASE_ARMS)
            unopened = phases[phases.index(failed_phase) + 1:]
            for phase in unopened:
                for seed in half.SEEDS:
                    write(args.stage / half.page_name(seed, phase), f"authenticated but unparsed body {phase} {seed}".encode())
            seal_manifest(args)
            result = half.reducer(args)
            assert result["decision"].startswith("stop_") and result["opened_phases"][-1] == failed_phase
            assert not set(result["dose"]) & set(unopened)


def main():
    test_statistics()
    with TemporaryDirectory(prefix="invented-wikisql-held-half-owner-") as temporary:
        test_custody(Path(temporary))
    print("Generated held-half ordered custody, fixed source/fit identity, gates, and intervals passed")


if __name__ == "__main__":
    main()
