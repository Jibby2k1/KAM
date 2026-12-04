"""Invented end-to-end custody, archive lineage, metrics and fidelity checks."""

from argparse import Namespace
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fixture_donor_source as source_fixture
import reduce_donor_exchange as owner


donor, geo, band = owner.donor_source, owner.geometry, owner.band
digest, reject = source_fixture.digest, source_fixture.reject


def fake_sources(args):
    cases, keys = map(list, zip(*(source_fixture.fake_family(i + 6) for i in range(owner.CASES)), strict=True))
    for row in keys:
        row["geometries"]["aligned_short"]["foil_blocks"] = [2, 3]
    keys[-1]["geometries"]["aligned_short"]["gold_span"] = [63, 65]
    ancestry = {key: digest(key) for key in ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256")}
    parent = geo.write(args.layout_stage / "layout.safe.json", {"width": 8192, "held_groups": owner.CASES, **ancestry})
    key = geo.write(args.layout_stage / "short.key.private.json", {"study": geo.LAYOUT_STUDY, "rows": keys})
    layout = {"wire_sha256": digest("never-materialized-wire"), "key_sha256": key, "parent_layout_sha256": parent,
              "tokenizer_sha256": digest("invented-tokenizer")}
    source = {**layout, "boundary_receipt_sha256": digest("invented-option-boundary"),
              "strict_layout_sha256": geo.write(args.layout_stage / "short.safe.json", {
                  **layout, **ancestry, "study": geo.LAYOUT_STUDY, "held_groups": owner.CASES,
                  "aligned_short_eligible_groups": owner.CASES})}
    return source, cases, keys


def archive(args, source, cases, keys):
    identity = {previous: source[name] for name, previous in owner.ANCESTRY.items()}
    source_pins, archive_pins, adapters, stock = {}, {}, {}, {}
    for fit, seed in enumerate(owner.SEEDS):
        key = str(seed)
        source_pins[key], adapters[key] = digest(f"prior-{seed}"), digest(f"endpoint-{seed}")
        rows, stock[key] = [], []
        for i, (case, label) in enumerate(zip(cases, keys, strict=True)):
            values = [[float((2 * target - 1) * (2 + w)) for target in world["expected"]]
                      for w, world in enumerate(label["worlds"])]
            if i == 0 and fit == 0:
                values[0][0] = -0.0
            stock[key].append(values)
            rows.append({"id": case["id"], "width": case["width"], "receivers": case["width"] - case["receiver"],
                         "senders": len(case["anchor"] + case["evidence"]),
                         "worlds": [{"margins": {"native_stock": pair}} for pair in values]})
        archive_pins[key] = geo.write(args.archived_band_stage / band.tape_names(seed)[0], {
            "study": band.WORKER_STUDY, "phase": "full", "seed": seed, "paired_components": owner.CASES,
            "adapter_sha256": adapters[key], "source_checkpoint_sha256": source_pins[key], **identity,
            "stock_logits_exact": True, "stock_margins_exact": True, "archived_global_margins_exact": True, "records": rows})
    original = {"study": band.LEGACY_STUDY, "seeds": list(owner.SEEDS), "references_sha256_by_seed": {
        key: {"adapter_sha256": value} for key, value in adapters.items()}}
    original_pin = geo.write(args.edge_development_receipt, original)
    development = {"study": band.STUDY, "decision": "one_band_nominated", "nominee": "9-16", "eligible_bands": ["9-16"],
                   "bands": {"9-16": {"gate": {"passes": True}}}, "audit": {"held_worlds_used_in_selection": False},
                   "sources_paired": owner.CASES, "fixed_seeds": list(owner.SEEDS), "development_receipt_sha256": original_pin,
                   "worker_tape_sha256_by_seed": archive_pins, "worker_source_checkpoint_sha256_by_seed": source_pins, **identity}
    dev_pin = geo.write(args.development_receipt, development)
    held_pin = geo.write(args.held_band_receipt, {"decision": "held_band_pass", "nominee": "9-16",
                        "development_nomination_sha256": dev_pin, "all_nine_blinded_pages_authenticated_before_owner_orientation": True})
    return development, original, original_pin, dev_pin, held_pin, stock


def fake_dose(receivers):
    rows = receivers * owner.MIRRORS * len(owner.LAYERS)
    return {"receiver_rows": rows, "nonzero_rows": rows - 1, "zero_rows": 1, "parallel_rows": 1, "failed_rows": 2,
            "rotatable_rows": rows - 4, "executed_rows": rows - 4, "dose_matched_rows": rows - 2,
            "result_norm_matched_rows": rows - 2, "both_norms_matched_rows": rows - 3}


def worker_records(cases, labels, eligibility, archive_stock):
    records = []
    for case, label, admit, stock in zip(cases, labels, eligibility, archive_stock, strict=True):
        receivers = case["width"] - case["receiver"]
        row = {"id": case["id"], "width": case["width"], "receivers": receivers, "eligible": admit["eligible"],
               "stock": stock, "exchange": None}
        if admit["eligible"]:
            row["exchange"] = [
                [{"true": stock[r] if r == d else [float((2 * target - 1) * 3) for target in world["expected"]],
                  "sham": stock[r], "post_projection": None if r == d else fake_dose(receivers)}
                 for d, world in enumerate(label["worlds"])] for r in range(owner.WORLDS)]
        records.append(row)
    return records


def seal(args):
    lines = []
    for seed in owner.SEEDS:
        label = owner.tape_name(seed)
        lines.append(f"{band.file_pin(args.stage / label, private=True)}  {label}\n")
    args.tape_manifest.write_text("".join(lines), encoding="ascii")
    args.tape_manifest.chmod(0o600)
    args.tape_manifest_sha256 = band.file_pin(args.tape_manifest, private=True)


def check_rejections(args):
    first = args.stage / owner.tape_name(owner.SEEDS[0])
    raw = first.read_bytes()

    def unchanged_roles(reason):
        with patch.object(owner, "read_orientation", side_effect=AssertionError("opened historic owner orientation too soon")):
            reject(lambda: owner.reduce(args), reason)

    first.write_bytes(raw + b" ")
    unchanged_roles("authenticated JSON input changed")
    first.write_bytes(raw)

    def replace(mutator, reason):
        obj = json.loads(raw)
        mutator(obj)
        first.write_text(json.dumps(obj), encoding="utf-8")
        seal(args)
        unchanged_roles(reason)
        first.write_bytes(raw)
        seal(args)

    replace(lambda tape: tape.update(array_index=2), "registered fit")
    replace(lambda tape: tape.update(job_id=args.job_ids[1]), "distinct Slurm job IDs")
    replace(lambda tape: tape.update(job_id="700123"), "externally specified Slurm task IDs")
    replace(lambda tape: tape["records"][0]["stock"][0].__setitem__(0, 0.0), "signed archived margin words")
    replace(lambda tape: tape["records"][0]["exchange"][0][0].update(true=[9., 9.]), "exactly replay archived stock")
    replace(lambda tape: tape["records"][-1].update(exchange=[]), "ineligible anonymous family")
    replace(lambda tape: tape["records"][0]["exchange"][0][1]["post_projection"].update(rotatable_rows=0),
            "incompatible zero, direction or matched-dose totals")

    archive_file = args.archived_band_stage / band.tape_names(owner.SEEDS[1])[0]
    old = archive_file.read_bytes()
    archive_file.write_bytes(old + b" ")
    unchanged_roles("authenticated JSON input changed")
    archive_file.write_bytes(old)

    first.chmod(0o644)
    unchanged_roles("owner-only data permissions")
    first.chmod(0o600)


def exercise(directory):
    args = Namespace(stage=directory / "workers", archived_band_stage=directory / "archive", geometry_stage=directory / "blind",
                     layout_stage=directory / "owner", overlay_stage=directory / "overlay",
                     tape_manifest=directory / "worker.sha256", protocol=owner.HERE / "PROTOCOL.md",
                     protocol_sha256=owner.PROTOCOL_PIN, development_receipt=directory / "development.safe.json",
                     edge_development_receipt=directory / "edge.safe.json", held_band_receipt=directory / "confirmation.safe.json",
                     job_ids=["700001", "700019", "700025"])
    for path in (args.stage, args.archived_band_stage, args.geometry_stage, args.layout_stage):
        path.mkdir(mode=0o700)
    source, cases, labels = fake_sources(args)
    dev, original, original_pin, dev_pin, held_pin, stock = archive(args, source, cases, labels)
    with ExitStack() as pins:
        for mod, field, pin in ((geo, "DEVELOPMENT_PIN", dev_pin), (geo, "LAYOUT_PIN", source["strict_layout_sha256"]),
                                (band, "DEVELOPMENT_PIN", original_pin), (owner, "HELD_BAND_PIN", held_pin)):
            pins.enter_context(patch.object(mod, field, pin))
        args.geometry_manifest_sha256, source = geo.freeze(args.geometry_stage, cases, [
            {"available_foil_tokens": 128, "nonanchor_overlaps_sham": False} for _ in cases], source)
        pins.enter_context(patch.object(donor, "GEOMETRY_PIN", args.geometry_manifest_sha256))
        donor_args = Namespace(**(vars(args) | {"out": args.overlay_stage}))
        manifest, roster = donor.compile_overlay(donor_args)
        _, args.overlay_manifest_sha256 = donor.write_release(args.overlay_stage, manifest, roster)
        for seed, job in zip(owner.SEEDS, args.job_ids, strict=True):
            tape = owner.fit_authority(seed, dev, original, args, source, 47)
            tape.update(job_id=job, records=worker_records(cases, labels, roster["rows"], stock[str(seed)]))
            geo.write(args.stage / owner.tape_name(seed), tape)
        seal(args)
        check_rejections(args)
        result = owner.reduce(args)
        assert result["counts"]["eligible_families"] == 47 and result["counts"]["stock_competent_eligible_families"] >= 46
        assert result["fidelity"]["passed"] is True and result["decision"]["advances"] is True
        assert result["answer_orientation_opened_after_three_blind_tapes_validated"] is True
        assert result["job_ids_matched_external_roster"] is True
        assert result["fidelity"]["global"]["parallel_rows"] == 47 * 3 * 6
        serial = json.dumps(result, allow_nan=False)
        for row in cases:
            assert row["id"] not in serial
        assert all(word not in serial for word in ('"records"', '"exchange"', '"worlds"', '"eligible"' + ': ['))

        first = args.stage / owner.tape_name(owner.SEEDS[0])
        failing = json.loads(first.read_bytes())
        for row in failing["records"]:
            for recipient in row["exchange"] or []:
                for cell in recipient:
                    audit = cell["post_projection"]
                    if audit is not None:
                        audit["rotatable_rows"] = audit["executed_rows"] = 0
                        audit["failed_rows"] = audit["nonzero_rows"] - audit["parallel_rows"]
                        for matched in ("dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows"):
                            audit[matched] = audit["nonzero_rows"]
        first.write_text(json.dumps(failing), encoding="utf-8")
        seal(args)
        stopped = owner.reduce(args)
        assert not stopped["fidelity"]["passed"] and stopped["decision"]["status"] == "technical_fidelity_failed"
        assert stopped["fidelity"]["checks"]["both_norms_matched_at_least_99_percent"] is True
        assert stopped["fidelity"]["checks"]["rotatable_at_least_95_percent"] is False
        assert stopped["margin"] is None and stopped["switch"] is None and stopped["stock"] is not None

    dose = {"nonzero_rows": 100, "both_norms_matched_rows": 99, "rotatable_rows": 95}
    boundary = dict.fromkeys(owner.DOSE_KEYS, 0) | dose
    assert owner.fidelity_report({"example": boundary})["passed"] is True
    assert owner.fidelity_report({"example": boundary | {"both_norms_matched_rows": 98}})["passed"] is False
    assert owner.fidelity_report({"example": boundary | {"rotatable_rows": 94}})["passed"] is False


def main():
    with TemporaryDirectory(prefix="invented-wikisql-donor-owner-") as temporary:
        exercise(Path(temporary))
    print("Generated donor owner authentication, signed stock words, scope, fidelity, and safe metrics passed")


if __name__ == "__main__":
    main()
