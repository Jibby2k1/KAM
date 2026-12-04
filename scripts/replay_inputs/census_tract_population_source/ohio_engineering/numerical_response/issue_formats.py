"""Publish an outcome-disjoint Ohio role under owner-only custody."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from issue_ohio_engineering import JOB, PIN, exclusive_write, owner_dir, signed_key
from llama_tokenizer_canary import run_generated
from numerical_formats import (
    ABC, DIRECT, PREFILL, PRIOR_GRADE_SHA256, PRIOR_ISSUANCE_SHA256, PRIOR_OWNER_SHA256,
    ROLE_QUOTAS, NumericalCodec, admit_prior_reservations, assemble_formats, nominate_fresh,
)
from ohio_projection import project_ohio, require
from ohio_roles import GeometryStop

STUDY = "kam-ohio-response-format-issuance-v1"


def publish(args, source, reservation_count, selection, codec, key):
    expected_families = sum(ROLE_QUOTAS)
    members, error = None, None
    if selection.audit["source_passed"]:
        require(selection.audit["matched_position_counts"] == list(ROLE_QUOTAS)
                and len(selection.assigned) == expected_families, "fresh role loses the fixed four-position balance")
        try:
            members = assemble_formats(selection, key, codec)
        except GeometryStop as exc:
            error = exc.__class__.__name__
    else:
        error = "fresh_county_capacity"
    dest = args.out / f"formats-role-{args.job}"
    require(not os.path.lexists(dest), "fresh owner role path required")
    with TemporaryDirectory(prefix=".response-formats-", dir=args.out) as tmp:
        issue = Path(tmp) / "issued"
        issue.mkdir(mode=0o700)
        artifacts, coverage = {}, None
        if members:
            worker, owner, coverage = members
            expected_rows = 36 * expected_families
            require(len(worker["rows"]) == len(owner["rows"]) == expected_rows
                    and len(owner["source_families"]) == expected_families
                    and all(set(row) == ({"id", ABC, DIRECT, PREFILL} if coverage["prefill_available"] else {"id", ABC, DIRECT})
                            for row in worker["rows"])
                    and [row["id"] for row in worker["rows"]] == [row["id"] for row in owner["rows"]],
                    "worker or owner views no longer share exactly one matched role")
            for name in ("worker", "owner"):
                (issue / name).mkdir(mode=0o700)
            artifacts["worker_wire_sha256"] = exclusive_write(issue / "worker" / "wire.private.json", worker)
            artifacts["owner_orientation_sha256"] = exclusive_write(issue / "owner" / "orientation.private.json", owner)
        public = {"study": STUDY, "job_id": args.job, "scope": "Ohio outcome-disjoint engineering",
                  "protocol_sha256": args.protocol_sha256, "stage_sha256": args.stage_sha256,
                  "prior_issuance_sha256": PRIOR_ISSUANCE_SHA256, "prior_grade_sha256": PRIOR_GRADE_SHA256,
                  "prior_orientation_sha256": PRIOR_OWNER_SHA256, "reserved_old_counties": reservation_count,
                  "source_projection": source.audit, "geometry": selection.audit, "formats": coverage,
                  "geometry_pass": members is not None, "view_count": 36*expected_families if members else 0,
                  "failure_category": error, "artifacts": artifacts,
                  "texas_role_issued": False, "held_role_issued": False, "any_individual_records_exported": False,
                  "model_run": False, "old_prediction_tape_opened": False}
        digest = exclusive_write(issue / "issuance.safe.json", public)
        os.rename(issue, dest)
    return dest / "issuance.safe.json", digest


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("archive-dir", "acquisition", "source-receipt", "model-root", "protocol", "key", "out",
                 "previous-issuance", "previous-grade", "previous-owner"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("stage-sha256", "protocol-sha256", "key-sha256", "job"):
        cli.add_argument(f"--{name}", required=True)
    args = cli.parse_args()
    step = "sealed authorities"
    try:
        require(JOB.fullmatch(args.job) and all(PIN.fullmatch(getattr(args, k + "_sha256"))
                for k in ("stage", "protocol", "key")), "invalid role authority")
        owner_dir(args.out)
        require(sha256(args.protocol.read_bytes()).hexdigest() == args.protocol_sha256,
                "response-format prospect differs")
        key = signed_key(args.key, args.key_sha256)
        old_counties, old_key_pin = admit_prior_reservations(args.previous_issuance, args.previous_grade, args.previous_owner)
        step = "approved tokenizer"
        run_generated(args.model_root)
        codec = NumericalCodec(args.model_root)
        step = "fresh source selection"
        source = project_ohio(args.archive_dir, args.acquisition, args.source_receipt,
                              protocol_path=args.protocol, protocol_sha256=args.protocol_sha256)
        selection = nominate_fresh(source.tracts, old_counties=old_counties, old_key_sha256=old_key_pin, fresh_key=key, codec=codec)
        step = "exact three-format geometry and custody"
        path, digest = publish(args, source, len(old_counties), selection, codec, key)
        print(digest, path.name)
    except (OSError, KeyError, TypeError, UnicodeError, ValueError) as failure:
        raise SystemExit(f"Ohio response-format stop at {step} ({type(failure).__name__})") from None


if __name__ == "__main__":
    main()
