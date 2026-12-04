"""Generated-only custody and exact calibrated count replay tests."""

from argparse import Namespace
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fixture_reduce_calibrated_fidelity import fake_method
import fixture_reduce_donor_exchange as original_fixture
import reduce_calibrated_donor_effect as owner


prior, fidelity = owner.prior, owner.fidelity
donor, geo, band = prior.donor_source, prior.geometry, prior.band
digest = original_fixture.digest


def modify_geometry(args):
    source, cases, key = original_fixture.fake_sources(args)
    case, label = cases[-2], key[-2]
    case["width"] = 704
    label["geometries"]["aligned_short"].update(width=704, query_rows=[703])
    layout_path, key_path = (args.layout_stage / path for path in ("short.safe.json", "short.key.private.json"))
    layout = json.loads(layout_path.read_bytes())
    layout_path.unlink()
    key_path.unlink()
    source["key_sha256"] = geo.write(key_path, {"study": geo.LAYOUT_STUDY, "rows": key})
    source["strict_layout_sha256"] = geo.write(layout_path, layout | {"key_sha256": source["key_sha256"]})
    return source, cases, key


def methods_for(rows, parallel=1):
    counts = {"zero": 3, "parallel": parallel, "failed": 1, "ideal": rows - 4 - parallel}
    return dict.fromkeys(fidelity.METHODS, 0) | counts


def cell_counts(rows, parallel=1):
    totals = fidelity.sum_counts(fake_method(method, count, 1)["counts"]
                                 for method, count in methods_for(rows, parallel).items())
    return totals | {"executed_rows": totals["rotatable_rows"]}


def source_summary(cases, admitted):
    methods = Counter()
    for row, decision in zip(cases, admitted, strict=True):
        if decision["eligible"]:
            rows = (row["width"] - row["receiver"]) * owner.MIRRORS * len(owner.LAYERS)
            for _ in range(owner.WORLDS * (owner.WORLDS - 1)):
                methods.update(methods_for(rows))
    groups = {name: fake_method(name, methods[name], 1) for name in fidelity.METHODS}
    counts = fidelity.sum_counts(row["counts"] for row in groups.values())
    eligible = sum(row["eligible"] for row in admitted)
    return {"counts": counts, "method_strata": groups, "stock_components": len(cases), "eligible_components": eligible,
            "ordered_off_diagonal_cells": eligible * owner.WORLDS * (owner.WORLDS - 1)}


def sealed_fidelity(args, dev, edge, source, cases, admitted, endpoints):
    full_summary = source_summary(cases, admitted)
    fits = {str(seed): full_summary | {"seed": seed, "job_id": str(800 + i)} for i, seed in enumerate(owner.SEEDS)}
    canary = source_summary([cases[i] for i in endpoints], [admitted[i] for i in endpoints]) | {"seed": owner.SEEDS[0], "job_id": "799"}
    receipt = {"study": fidelity.STUDY, "decision": "calibrated_fidelity_pass", "fixed_seeds": list(owner.SEEDS),
               "answer_orientation_opened": False, "treatment_answer_projection_performed": False,
               "technical_stop_receipt_sha256": fidelity.TECHNICAL_STOP_PIN, "calibrated_protocol_sha256": fidelity.PROTOCOL_PIN,
               "calibrator_sha256": fidelity.CALIBRATOR_PIN, "fixed_route_core_sha256": fidelity.CORE_PIN,
               "wire_sha256": source["wire_sha256"], "original_worker_sha256": fidelity.ORIGINAL_RUNNER_PIN,
               "checked_native_flags": fidelity.NATIVE_CHECKS, "thresholds": fidelity.THRESHOLDS, "canary_sha256": fidelity.CANARY_PIN,
               "canary": canary, "by_seed": fits, "pooled": fidelity.pool(fits),
               "job_ids_by_seed": {key: fit["job_id"] for key, fit in fits.items()},
               "geometry_manifest_sha256": args.geometry_manifest_sha256, "overlay_manifest_sha256": args.overlay_manifest_sha256,
               "development_receipt_sha256": geo.DEVELOPMENT_PIN, "held_band_receipt_sha256": prior.HELD_BAND_PIN,
               "archived_worker_tape_sha256_by_seed": dev["worker_tape_sha256_by_seed"],
               "source_checkpoint_sha256_by_seed": dev["worker_source_checkpoint_sha256_by_seed"],
               "adapter_sha256_by_seed": {str(seed): edge["references_sha256_by_seed"][str(seed)]["adapter_sha256"] for seed in owner.SEEDS}}
    pin = geo.write(args.dose_fidelity_receipt, receipt)
    return receipt, pin


def seal(args):
    names = [owner.tape_name(seed) for seed in owner.SEEDS]
    raw = "".join(f"{band.file_pin(args.stage / name, private=True)}  {name}\n" for name in names).encode("ascii")
    args.tape_manifest.write_bytes(raw)
    args.tape_manifest.chmod(0o600)
    args.tape_manifest_sha256 = band.file_pin(args.tape_manifest, private=True)


def write_effect_workers(args, dev, edge, source, cases, key, admitted, stock, dose, endpoints):
    first = owner.SEEDS[0]
    canary = owner.fit_authority(first, dev, edge, args, source, 2, dose, phase="canary")
    bare_counts = dose["canary"]["counts"]
    args.canary_sha256 = geo.write(args.canary, canary | {"job_id": args.canary_job_id, "paired_components": 2,
        "canary_widths": [cases[i]["width"] for i in endpoints],
        "counts": bare_counts | {"executed_rows": bare_counts["rotatable_rows"]}})
    for seed, job in zip(owner.SEEDS, args.job_ids, strict=True):
        rows = original_fixture.worker_records(cases, key, admitted, stock[str(seed)])
        for row in rows:
            if row["exchange"] is None:
                continue
            for recipients in row["exchange"]:
                for cell in recipients:
                    if cell["post_projection"] is not None:
                        cell["post_projection"] = cell_counts(row["receivers"] * owner.MIRRORS * len(owner.LAYERS))
        full = owner.fit_authority(seed, dev, edge, args, source, 47, dose)
        geo.write(args.stage / owner.tape_name(seed), full | {"job_id": job, "records": rows})
    seal(args)


def rejects_before_roles(args, reason):
    with patch.object(prior, "read_orientation", side_effect=AssertionError("opened roles before exact dose replay")):
        original_fixture.reject(lambda: owner.reduce(args), reason)


def test_negatives(args):
    worker = args.stage / owner.tape_name(owner.SEEDS[2])
    original = worker.read_bytes()
    worker.write_bytes(original + b" ")
    rejects_before_roles(args, "independent commitment")
    worker.write_bytes(original)

    def edited(change, reason):
        row = json.loads(original)
        change(row)
        worker.write_text(json.dumps(row), encoding="utf-8")
        seal(args)
        rejects_before_roles(args, reason)
        worker.write_bytes(original)
        seal(args)

    edited(lambda tape: tape.update(job_id="1007"), "independent scheduler provenance")
    edited(lambda tape: tape.update(original_protocol_sha256=digest("wrong original effect protocol")), "frozen source, fit")
    edited(lambda tape: tape["records"][0]["exchange"][0][1]["post_projection"].update(executed_rows=0), "executed rotation")
    edited(lambda tape: tape["records"][0]["exchange"][0][1].update(post_projection=cell_counts(320, parallel=2)),
           "exactly replays the dose-only counts for parallel_rows")

    original = args.canary.read_bytes()
    canary = json.loads(original)
    canary["canary_widths"] = [640, 700]
    args.canary.write_text(json.dumps(canary), encoding="utf-8")
    pin = args.canary_sha256
    args.canary_sha256 = band.file_pin(args.canary)
    rejects_before_roles(args, "exact width extremes")
    args.canary.write_bytes(original)
    args.canary_sha256 = pin


def exercise(directory):
    args = Namespace(stage=directory / "workers", archived_band_stage=directory / "archive", geometry_stage=directory / "blind",
                     layout_stage=directory / "owner", overlay_stage=directory / "overlay", tape_manifest=directory / "workers.sha256",
                     protocol=prior.HERE / "PROTOCOL.md", protocol_sha256=prior.PROTOCOL_PIN,
                     effect_protocol=prior.HERE / "CALIBRATED_EFFECT_PROTOCOL.md", dose_fidelity_receipt=directory / "dose.safe.json",
                     development_receipt=directory / "development.safe.json", edge_development_receipt=directory / "edge.safe.json",
                     held_band_receipt=directory / "held-band.safe.json", canary=directory / "canary.safe.json",
                     job_ids=["1001", "1002", "1003"], canary_job_id="1000")
    for folder in (args.stage, args.archived_band_stage, args.geometry_stage, args.layout_stage):
        folder.mkdir(mode=0o700)
    source, cases, key = modify_geometry(args)
    dev, edge, old, new, parent, stock = original_fixture.archive(args, source, cases, key)
    with ExitStack() as patches:
        for module, field, value in ((geo, "DEVELOPMENT_PIN", new), (geo, "LAYOUT_PIN", source["strict_layout_sha256"]),
                                     (band, "DEVELOPMENT_PIN", old), (prior, "HELD_BAND_PIN", parent),
                                     (fidelity, "WIRE_PIN", source["wire_sha256"])):
            patches.enter_context(patch.object(module, field, value))
        args.geometry_manifest_sha256, source = geo.freeze(args.geometry_stage, cases, [
            {"available_foil_tokens": 128, "nonanchor_overlaps_sham": False} for _ in cases], source)
        patches.enter_context(patch.object(donor, "GEOMETRY_PIN", args.geometry_manifest_sha256))
        overlay, roster = donor.compile_overlay(Namespace(**(vars(args) | {"out": args.overlay_stage})))
        _, args.overlay_manifest_sha256 = donor.write_release(args.overlay_stage, overlay, roster)
        endpoints = (0, len(cases) - 2)
        dose, pin = sealed_fidelity(args, dev, edge, source, cases, roster["rows"], endpoints)
        patches.enter_context(patch.object(owner, "DOSE_RECEIPT_PIN", pin))
        write_effect_workers(args, dev, edge, source, cases, key, roster["rows"], stock, dose, endpoints)
        result = owner.reduce(args)
        assert result["decision"]["advances"] and result["fidelity"]["all_prespecified_dose_counts_exact_by_seed"]
        assert result["fidelity"]["pooled_counts"]["failed_rows"] == 47 * 3 * 6
        assert result["fidelity"]["pooled_counts"]["both_norms_matched_rows"] < result["fidelity"]["pooled_counts"]["nonzero_rows"]
        assert result["canary"]["all_dose_counts_exact"] and result["canary"]["widths"] == [640, 704]
        assert result["counts"]["eligible_families"] == 47 and result["same_answer"] is not None
        public = json.dumps(result, allow_nan=False)
        assert all(row["id"] not in public and row["family"] not in public for row in key)
        test_negatives(args)


def main():
    with TemporaryDirectory(prefix="generated-calibrated-donor-effect-owner-") as temporary:
        exercise(Path(temporary))
    print("Generated calibrated effect custody, exact dose replay and blinded reduction passed")


if __name__ == "__main__":
    main()
