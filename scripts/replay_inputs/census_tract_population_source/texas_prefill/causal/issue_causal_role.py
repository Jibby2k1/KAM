"""Texas source-only issuance with separate discovery wire and confirmation pointers."""

from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType

import grade_ohio_stock as previous_grader
import issue_texas_prefill as previous_issuer
import qualify_causal
from qualify_causal import (
    ANSWER_IDS, PREFIX_IDS, ROLE_PER_POSITION, TOTAL_PER_POSITION, compile_roles, exact, select_role,
)


STUDY = "kam-census-texas-causal-source-issuance-v1"
ROLE_DOMAIN = "kam-census-texas-causal-source-role-v1"
PRIOR_ISSUANCE = "eecb0b2f41534de3bf7ab848167b496892d3c6c0c447cf980d0740289b9625d6"
PRIOR_OWNER = "d39a92a3f5b401e8fa35ec0a0e80ebe24b3999755d6060d086406e336c40464b"
PRIOR_JOB = "54255246"
GRADER_SHA = "a6cd534fbaa74cc7871fd48768e3021790eb429a7bac46ac0c2c281f3718a4b2"
ISSUER_SHA = "7e5d5cef6501c1cce86e148d1070b4bf000d94b67f4ffa45c018de0730d78111"
DESIGN_SHA = "3da92c6f59e460a9f58c731491f7a99aae4ca91aa4a3bb0c8cf8f64e6f286fdb"


def reserved_counties(issuance, prior_owner, roles):
    """Use exact role membership only; no predictions or worker score receipt enters."""
    exact(issuance["study"] == previous_issuer.STUDY and issuance["job_id"] == PRIOR_JOB
          and issuance["geometry_pass"] is True and issuance["model_run"] is False and issuance["view_count"] == 1728
          and issuance["geometry"]["matched_position_counts"] == list(TOTAL_PER_POSITION)
          and issuance["artifacts"]["owner_orientation_sha256"] == PRIOR_OWNER,
          "wrong previous full Texas enrollment")
    original = previous_grader.source_role
    project = FunctionType(original.__code__, original.__globals__ | {
        "STUDY": previous_issuer.OWNER_STUDY, "FAMILIES": 48, "VIEWS": 1728,
        "FOUR_POSITION_COUNTS": TOTAL_PER_POSITION, "COUNTY": roles.COUNTY, "TRACT": roles.GEOID, "OPTIONS": ANSWER_IDS,
    }, "exact_previous_texas_role_owner")
    typed = project(prior_owner)
    reservation = frozenset(row["county"] for row in prior_owner["source_families"])
    exact(len(typed) == 1728 and len(reservation) == 48, "previous full Texas role is unavailable")
    return reservation


def read_reservation(args, roles):
    previous_issuer.read_signed(Path(previous_grader.__file__), GRADER_SHA)
    issuance = previous_grader.signed_json(args.prior_role / "issuance.safe.json", PRIOR_ISSUANCE, 131072)
    owner = previous_grader.signed_json(args.prior_role / "owner" / "orientation.private.json", PRIOR_OWNER, 1048576)
    return reserved_counties(issuance, owner, roles)


def attest_stage(args):
    root = args.stage_manifest.parent.resolve()
    raw = previous_issuer.read_signed(args.stage_manifest, args.stage_sha256).decode("ascii", "strict")
    bindings = {}
    for line in raw.splitlines():
        pin, name = line.split("  ")
        exact(previous_issuer.PIN.fullmatch(pin) and Path(name).name == name
              and name not in ("", ".", "..") and name not in bindings, "invalid stage checksum entry")
        item = root / name
        exact(item.is_file() and not item.is_symlink(), "stage checksum entry is not a regular file")
        previous_issuer.read_signed(item, pin)
        bindings[name] = pin
    exact(Path(__file__).resolve().parent == Path(qualify_causal.__file__).resolve().parent == root
          and args.protocol.resolve() == root / "PROSPECT.md"
          and set(("issue_causal_role.py", "qualify_causal.py", "fixture_issue_causal.py", "PROSPECT.md")).issubset(bindings)
          and bindings["PROSPECT.md"] == args.protocol_sha256 and bindings.get("EXPERIMENT_DESIGN.md") == DESIGN_SHA,
          "stage has no exact causal source prospect and experiment design")
    previous_issuer.read_signed(Path(previous_issuer.__file__), ISSUER_SHA)


def publish(args, custody, source_projection, scope, audit, compiled):
    custody.owner_dir(args.out)
    final = args.out / f"texas-causal-source-{args.job}"
    exact(not os.path.lexists(final), "fresh owner stage required")
    with TemporaryDirectory(dir=args.out, prefix=".texas-causal-") as temporary:
        root = Path(temporary) / "sealed"
        root.mkdir(mode=0o700)
        hashes = {}
        if compiled is not None:
            wire, owner, reservation = compiled
            for name in ("discovery-worker", "discovery-owner", "confirmation-owner"):
                (root / name).mkdir(mode=0o700)
            hashes = {
                "discovery_wire_sha256": custody.exclusive_write(root / "discovery-worker" / "wire.private.json", wire),
                "discovery_orientation_sha256": custody.exclusive_write(root / "discovery-owner" / "orientation.private.json", owner),
                "confirmation_reservation_sha256": custody.exclusive_write(root / "confirmation-owner" / "reservation.private.json", reservation),
            }
        receipt = {
            "study": STUDY, "job_id": args.job, "protocol_sha256": args.protocol_sha256,
            "stage_sha256": args.stage_sha256, "scope": "Texas-only source census and sealed causal discovery/confirmation roles",
            "source_projection": source_projection, "excluded_prior_counties": scope,
            "prior_issuance_sha256": PRIOR_ISSUANCE, "prior_orientation_sha256": PRIOR_OWNER,
            "geometry": audit, "geometry_pass": compiled is not None,
            "discovery_families_by_position": list(ROLE_PER_POSITION) if compiled else [0]*4,
            "confirmation_families_by_position": list(ROLE_PER_POSITION) if compiled else [0]*4,
            "discovery_views": 864 if compiled else 0, "discovery_target_swap_pairs": 864 if compiled else 0,
            "discovery_equal_target_swap_pairs": 432 if compiled else 0,
            "confirmation_views_issued": 0, "stock_predictions_opened": False,
            "confirmation_worker_wire_written": False, "predecessor_membership_only": True,
            "model_run": False, "results_exported": False, "committed_artifacts": hashes,
            "assistant_prefix": {"fixed_label": "Answer:", "token_ids": list(PREFIX_IDS), "choice_token_ids": list(ANSWER_IDS)},
        }
        pin = custody.exclusive_write(root / "issuance.safe.json", receipt)
        os.rename(root, final)
    return final / "issuance.safe.json", pin


def run(args):
    progress = "sealed source authority"
    try:
        exact(previous_issuer.JOB.fullmatch(args.job), "use exact registered non-array CPU handle")
        attest_stage(args)
        ancestor, custody, _, numerical = previous_issuer.load_dependencies()
        roles = previous_issuer.texas_roles()
        roles.STUDY = ROLE_DOMAIN
        reserved = read_reservation(args, roles)
        key = custody.signed_key(args.key, args.key_sha256)
        progress = "exact source-only geometry"
        projection = previous_issuer.project_texas(args.archive_dir, args.acquisition, args.source_receipt, ancestor)
        codec = numerical.NumericalCodec(args.model_root)
        discovery, confirmation, audit = select_role(roles, projection, codec, key, reserved,
                                                      candidate_limit=previous_issuer.CANDIDATE_LIMIT,
                                                      max_tokens=previous_issuer.MAX_TOKENS)
        compiled = compile_roles(roles, key, discovery, confirmation) if audit["source_passed"] else None
        progress = "separate owner role publication"
        return publish(args, custody, projection.audit, len(reserved), audit, compiled)
    except (OSError, ValueError, KeyError, TypeError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Texas causal source-only issuance stopped at {progress} ({type(error).__name__}).") from None


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("archive-dir", "acquisition", "source-receipt", "prior-role", "model-root",
                 "protocol", "stage-manifest", "key", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("protocol-sha256", "stage-sha256", "key-sha256", "job"):
        parser.add_argument(f"--{name}", required=True)
    path, receipt = run(parser.parse_args())
    print(receipt, path.name)


if __name__ == "__main__":
    main()
