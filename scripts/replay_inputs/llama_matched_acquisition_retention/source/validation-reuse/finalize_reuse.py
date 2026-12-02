"""Create a new admitted E176 manifest while retaining the prior strict result."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_anchor_tapes import digest,field,require
from prove_reuse import EXPECTED_ANCHOR_MANIFEST,INITIAL_SEAL,ORIGINAL_OVERLAP,PUB_PROJ_SHA,STRICT_SHA,validate_strict


def main(args):
    source=field(args.original_source,INITIAL_SEAL)
    strict=field(args.original_audit,STRICT_SHA)
    validate_strict(strict)
    ext=field(args.extension,args.extension_sha)
    require(source["source_phase"]=="local-source-locked-before-anchor-audit" and
            source["anchor_tape_audit_passed"] is False and source["old_anchor_document_family_audit_passed"] is False and
            source["old_group_capacity_passed"] and source["exact_no_local_prior_window_collisions"] and
            not source["held_model_outcomes_opened"],
            "Original preadmission source seal differs")
    require(ext["phase"]=="extension-proves-protocol-declared-old-development-validation-reuse" and
            ext["strict_original_audit_sha256"]==STRICT_SHA and ext["preadmission_data_seal_sha256"]==INITIAL_SEAL and
            ext["publisher_projection_sha256"]==PUB_PROJ_SHA and
            ext["source_scope_sha256"]==digest(Path(__file__).with_name("SCOPE.md")) and
            ext["source_checker_sha256"]==digest(Path(__file__).with_name("prove_reuse.py")) and
            ext["original_anchor_manifest_sha256"]==EXPECTED_ANCHOR_MANIFEST and
            ext["original_held_document_family_guard_passed"] is True and
            ext["other_prospective_historical_token_overlap_count"]==0 and
            ext["permitted_original_validation_development_matches"]==ORIGINAL_OVERLAP and
            ext["no_model_outcomes_or_weights_read"] is True and
            ext["raw_document_positions_or_rows_exported"] is False,
            "Narrow publisher development exception has not been verified")
    source.update(source_phase="admitted-after-exact-anchor-audit",anchor_tape_audit_passed=True,
                  old_anchor_document_family_audit_passed=True,preadmission_source_seal_sha256=INITIAL_SEAL,
                  original_strict_source_audit_sha256=STRICT_SHA,anchor_cpu_audit_sha256=args.extension_sha,
                  exact_anchor_overlap_gate_scope="no matches except authenticated same-source old-development validation reuse",
                  permitted_original_validation_development_matches=ORIGINAL_OVERLAP)
    with args.output.open("x") as handle:
        json.dump(source,handle,indent=2,sort_keys=True)
        handle.write("\n")
    print("E176 admitted source seal SHA-256",digest(args.output))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("original-source","original-audit","extension","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--extension-sha",required=True)
    main(p.parse_args())
