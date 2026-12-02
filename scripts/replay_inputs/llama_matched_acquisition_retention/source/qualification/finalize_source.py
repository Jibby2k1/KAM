"""Create final admitted source seal from the two immutable stage commitments."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_anchor_tapes import digest, field, require


def main(args):
    input_seal=digest(args.preadmission)
    meta=field(args.preadmission,args.expected_preseal)
    overlap=field(args.audit,args.expected_cpu_audit)
    require(meta["source_phase"]=="local-source-locked-before-anchor-audit" and
            not meta["anchor_tape_audit_passed"] and not meta["old_anchor_document_family_audit_passed"] and
            not meta["held_model_outcomes_opened"] and meta["old_group_capacity_passed"] and
            meta["exact_no_local_prior_window_collisions"],
            "Expected originally source-only preregistered stage")
    require(overlap["preadmission_data_seal_sha256"]==input_seal and
            overlap["anchor_tape_audit_passed"] and overlap["old_anchor_document_family_audit_passed"] and
            not overlap["all_513_token_overlaps_found_by_panel_and_tape"] and
            overlap["exact_positive_collision_fixture"] and not overlap["models_or_outcomes_opened"],
            "Source history overlap, audit scope, or document family resolution failed")
    meta.update(source_phase="admitted-after-exact-anchor-audit", anchor_tape_audit_passed=True,
                old_anchor_document_family_audit_passed=True,
                preadmission_source_seal_sha256=input_seal,
                anchor_cpu_audit_sha256=args.expected_cpu_audit)
    with args.output.open("x") as handle:
        json.dump(meta,handle,indent=2,sort_keys=True)
        handle.write("\n")
    print("E176 admitted source seal SHA-256",digest(args.output))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("preadmission","audit","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("expected-preseal","expected-cpu-audit"):
        p.add_argument("--"+k,required=True)
    main(p.parse_args())
