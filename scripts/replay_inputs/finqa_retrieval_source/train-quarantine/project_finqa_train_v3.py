"""FinQA owner-only replay and exclusion of one opaque malformed support shape."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PROTOCOL = "ebe06b860f4d3eb7b525322f841e8af3115697f63bf53daec1e993a0411fb6e8"
DIAGNOSTIC_STAGE = "eaa44aeedda5b806e300bf00f76484d7b882140f2b502f228d9ed9177e7f573b"
DIAGNOSTIC = "8178db43cd38f03b2fcc8b94feee897bc54e325a5c56d43e51d920536793d728"
SYNTAX = "4b62731ae300a59ce3c3db5158b978c5a94f33656f77d60a05602f779fba4579"
STUDY = "kam-finqa-native-retrieval-train-quarantine-v3"
SIGNED = re.compile(r"(text|table)_-[1-9][0-9]{0,6}\Z")
ROLES = ("fit", "tuning", "excluded-dev-overlap", "excluded-malformed-support",
         "excluded-dev-and-malformed-support")


class Stop(ValueError):
    """Count and provenance gate without a private data value."""


def need(ok, reason):
    if not ok:
        raise Stop(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def load_stage():
    parent = HERE / "parent-diagnostic-v2"
    manifest = parent / "FINQA_V2_DIAGNOSIS_STAGE.sha256"
    checked = manifest.read_bytes()
    need(digest(checked) == DIAGNOSTIC_STAGE and digest((HERE / "QUARANTINE_PROTOCOL.md").read_bytes()) == PROTOCOL,
         "quarantine-protocol-parent-pin")
    expected_files = {"REPAIR_PROTOCOL.md", "train_support_v2.py", "parent-train-v1/FINQA_TRAIN_STAGE.sha256"}
    seen = set()
    for line in checked.decode("ascii").splitlines():
        pin, name = line.split(maxsplit=1)
        path = parent / name
        need(name in expected_files and name not in seen and not path.is_symlink()
             and path.resolve().is_relative_to(parent) and digest(path.read_bytes()) == pin,
             "quarantine-diagnostic-source-member")
        seen.add(name)
    need(seen == expected_files, "quarantine-diagnostic-source-roster")
    spec = spec_from_file_location("_finqa_quarantine_diagnostic_v2", parent / "train_support_v2.py")
    need(spec is not None and spec.loader is not None, "quarantine-parent-import")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    v1, core = module.load_v1()
    return module, v1, core


def read_frozen_census(v2, v1, core, diagnosis_path, syntax_path):
    diagnostic = v1.canonical_document(core, v1.private_artifact(diagnosis_path, DIAGNOSTIC, 65_536))
    lexical = v1.canonical_document(core, v1.private_artifact(syntax_path, SYNTAX, 8192))
    need(diagnostic["study"] == v2.STUDY and diagnostic["train_capture_sha256"] == v2.TRAIN_CAPTURE
         and diagnostic["status"] == "count_only_training_source_diagnosis"
         and diagnostic["private_wires_written"] is False and diagnostic["native_predictions_opened"] is False
         and diagnostic["census"]["eligible_for_whole_component_quarantine"] is False
         and diagnostic["dev_gold_or_intervention_opened"] is False
         and diagnostic["tool_sha256"] == digest(Path(v2.__file__).read_bytes()),
         "frozen-diagnosis-scope")
    need(lexical["stage"] == "finqa-train-support-syntax-refinement-count-only"
         and lexical["base_diagnosis_sha256"] == DIAGNOSTIC and lexical["train_capture_sha256"] == v2.TRAIN_CAPTURE
         and lexical["native_values_exported"] is False and lexical["train_records"] == v1.TRAIN["rows"]
         and lexical["id_syntax_shape_counts"] == {"signed_negative_integer": 1}, "frozen-lexical-scope")
    return diagnostic["census"], lexical["id_syntax_shape_counts"]


def admit_signed_issue(v2, core, source, items, info, expected_shapes):
    """Verify the shape and retain ordinal identities privately for exclusion only."""
    direct = set()
    tags = Counter()
    for row, item in zip(source, items, strict=True):
        reasons = v2.support_reasons(item, row["qa"])
        if not reasons:
            continue
        need(set(reasons) == {"invalid_support_id_syntax"}, "out-of-scope-support-reason")
        labels = row["qa"]["gold_inds"]
        unknown = [tag for tag in labels if core.CANDIDATE_ID.fullmatch(tag) is None]
        need(len(unknown) == reasons["invalid_support_id_syntax"]
             and all(SIGNED.fullmatch(tag) is not None for tag in unknown), "out-of-scope-support-syntax")
        direct.add(item.ordinal)
        tags["signed_negative_integer"] += len(unknown)
    need(bool(direct) and len(direct) == info["direct_malformed_rows"]
         and len(direct) <= v2.DIRECT_CAP and info["added_excluded_train_rows"] <= v2.ADDED_CAP
         and dict(tags) == expected_shapes, "signed-support-count-or-cap")
    return direct, dict(tags)


def explicit_roles(v1, core, dev, train, groups, overlap, quarantine):
    excluded = quarantine | overlap
    assignment, new_group_pins = v1.split_components(core, train, groups, excluded)
    legacy, legacy_group_pins = v1.split_components(core, train, groups, overlap)
    need(new_group_pins == legacy_group_pins, "legacy-component-fingerprint-changed")
    revised = list(assignment)
    for i in excluded:
        if i in overlap:
            revised[i] = "excluded-dev-and-malformed-support" if i in quarantine else "excluded-dev-overlap"
        else:
            revised[i] = "excluded-malformed-support"
    need(all(revised[i] == legacy[i] for i in range(len(train)) if i not in excluded),
         "eligible-v1-fit-tuning-assignment-changed")
    chosen = {name: [item for item, role in zip(train, revised, strict=True) if role == name] for name in ROLES}
    residual = {}
    for relation in v1.RELATIONS:
        dv, ft, tu = ({getattr(row, relation) for row in values}
                      for values in (dev, chosen["fit"], chosen["tuning"]))
        outcome = {"dev_fit": len(dv & ft), "dev_tuning": len(dv & tu), "fit_tuning": len(ft & tu)}
        need(not any(outcome.values()), "residual-cross-role-edge")
        residual[relation] = outcome
    counts = {name: {"questions": len(rows), "reports": len({row.report for row in rows}),
                     "components": len({groups[row.ordinal] for row in rows})}
              for name, rows in chosen.items()}
    need(sum(values["questions"] for values in counts.values()) == len(train) and set(revised) <= set(ROLES),
         "train-census-denominator")
    return revised, new_group_pins, counts, residual


def project(v2, v1, core, dev, raw, role, expected_census, expected_shapes):
    source, items, train, groups, overlap, quarantine, info = v2.diagnosed(v1, core, dev, raw, role)
    need(info == expected_census, "frozen-count-only-diagnosis-mismatch")
    direct, shape_counts = admit_signed_issue(v2, core, source, items, info, expected_shapes)
    marked = {groups[i] for i in direct}
    need(quarantine == {row.ordinal for row in train if groups[row.ordinal] in marked},
         "signed-quarantine-membership-difference")
    revised, assigned, counts, residual = explicit_roles(v1, core, dev, train, groups, overlap, quarantine)
    artifacts = v1.role_files(core, source, items, train, groups, revised, assigned)
    return artifacts, {
        "diagnosis_replayed_exactly": True,
        "signed_shape_replayed_exactly": True,
        "both_graph_partitions_match": True,
        "no_support_id_replaced": True,
        "training_every_source_ordinal_in_private_ledger": len(train),
        "eligible_v1_fit_tuning_assignments_preserved": True,
        "native_train_rows": len(train),
        "native_dev_rows_unmodified": len(dev),
        "quarantine": info,
        "lexical_shape_counts": shape_counts,
        "role_counts": counts,
        "residual_cross_role_keys_by_type": residual,
    }


def run(args):
    v2, v1, core = load_stage()
    expected_count, expected_shapes = read_frozen_census(v2, v1, core, args.diagnosis, args.syntax)
    dev, raw, source_receipt = v2.identities(v1, core, args)
    common = {**source_receipt, "study": STUDY, "protocol_sha256": PROTOCOL,
              "v2_count_diagnosis_sha256": DIAGNOSTIC, "v2_lexical_diagnosis_sha256": SYNTAX,
              "v2_source_stage_sha256": DIAGNOSTIC_STAGE,
              "projector_sha256": digest(Path(__file__).read_bytes())}
    try:
        private, counts = project(v2, v1, core, dev, raw, v1.TRAIN, expected_count, expected_shapes)
    except (Stop, v2.Stop, v1.Stop, core.Stop) as error:
        safe = common | {"status": "stopped_before_quarantine_projection", "private_wires_written": False,
                         "stop": str(error)}
        v1.store_owner(core, args.output, safe, {})
    else:
        safe = common | {"status": "train_roles_verified_after_whole_component_quarantine",
                         "private_wires_written": True, "census": counts,
                         "artifacts": {name: digest(blob) for name, blob in private.items()}}
        v1.store_owner(core, args.output, safe, private)
    return core, safe


def main():
    cli = ArgumentParser(description=__doc__)
    for field in ("dev-projection", "train-input", "diagnosis", "syntax", "output"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--train-capture-sha256", required=True)
    args = cli.parse_args()
    try:
        core, safe = run(args)
    except (OSError, TypeError, ValueError, KeyError):
        raise SystemExit("owner-local-finqa-quarantine-admission-stopped") from None
    print(core.encode({"status": safe["status"], "source_safe_sha256": digest(core.encode(safe))}).decode(), end="")
    if safe["status"] != "train_roles_verified_after_whole_component_quarantine":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
