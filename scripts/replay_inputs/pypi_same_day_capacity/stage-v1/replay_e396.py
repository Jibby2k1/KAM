"""Offline, count-only E396 custodian entry point. No scoring path."""
from argparse import ArgumentParser
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sys

from capacity_e396 import K, MIN_PAIRS, MIN_PROJECTS, MIN_STRATA, MIN_YEARS, run_role

HERE = Path(__file__).resolve().parent
STUDY = "kam-e396-pypi-within-day-source-capacity-v1"
PROTOCOL = "2959f7cf2b093c07e23fc9efd606b6d2d3e81a2759acbf58e04eef48e52cc204"
AUTH = "owner-local-E396-confirmed-same-day-capacity-only"
E390_PIN = "14edd33709258ad89dc40b22e4b9f33128e7f8d338c39a3615692392e9c1f67b"
E390_STAGE = "116c83e8ce1dafbde6defc33e938db671e159d850d5e7adcffafdd1dfe09ae63"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(ok, label):
    if not ok:
        raise ValueError(label)


def load_e390(root):
    root = root.resolve()
    member = root/"E390_STAGE.sha256"
    raw = member.read_bytes()
    checked(sha(raw) == E390_STAGE and not member.is_symlink(), "sealed-e390-source")
    names = set()
    for line in raw.decode("ascii").splitlines():
        expected, name = line.split(maxsplit=1)
        file = root/name
        checked(re.fullmatch(r"[a-f0-9]{64}", expected) and not Path(name).is_absolute()
                and ".." not in Path(name).parts and name not in names
                and file.resolve() == file and not file.is_symlink() and sha(file.read_bytes()) == expected,
                "e390-source-tree-pin")
        names.add(name)
    sys.path.insert(0, str(root))
    result = tuple(import_module(name) for name in ("replay_e390", "method_e390"))
    checked(all(Path(module.__file__).resolve() == root/(module.__name__+".py") for module in result),
            "e390-source-import")
    return result


def public_inputs():
    checked(sha((HERE/"PROSPECTIVE_E396.md").read_bytes()) == PROTOCOL, "locked-prospect")
    raw = (HERE/"E390_PUBLIC.safe.json").read_bytes()
    checked(sha(raw) == E390_PIN, "sealed-e390-public")
    report = json.loads(raw)
    checked(report["candidate_budget"] == K and
            report["roles"]["commissioning"]["pairs"] == report["roles"]["replication"]["pairs"] == 13 and
            report["roles"]["commissioning"]["contributing_projects"] == 8 and
            report["roles"]["replication"]["contributing_projects"] == 7 and
            all(report[key] is False for key in ("per_row_exported","per_project_exported","prospective_method_fit")),
            "e390-public-denominators")
    return report


def execute(args):
    checked(args.authorize == AUTH and args.expected_protocol_sha256 == PROTOCOL, "owner-authorization")
    source = public_inputs()
    e390, frozen_method = load_e390(args.e390_stage)
    modules = e390.load_inherited(args.replication_stage,args.e388_stage)
    p, _, _, _, writer = modules
    frame = p.load_frame()
    safes = e390.safe_bytes()
    output = args.output
    checked(output.is_absolute() and output.parent.resolve() == output.parent and output.parent.is_dir()
            and not output.exists() and not output.is_symlink(), "fresh-owner-output")
    custody = e390.bind_owner(frame, modules, safes, args)
    counts = {}
    for role in ("commissioning","replication"):
        counts[role] = run_role(role,custody,source["roles"][role],modules,
                                frozen_method.assignments,e390.confirmed_only)
    eligible = counts["replication"]["strict_project_disjoint_panel"]["independent_witnessed_source_floor"]
    crowded = counts["replication"]["strict_project_disjoint_panel"]["eight_card_natural_challenge_floor"]
    report = {
        "study":STUDY,"protocol_sha256":PROTOCOL,
        "e390_count_only_sha256":E390_PIN,"e390_code_manifest_sha256":E390_STAGE,
        "e383_frame_sha256":p.FRAME_PIN,"parent_safe_receipts_sha256":e390.PIN,
        "independent_gate":{"minimum_pairs":MIN_PAIRS,"minimum_new_projects":MIN_PROJECTS,
                            "minimum_project_strata":MIN_STRATA,"minimum_utc_years":MIN_YEARS},
        "candidate_budget":K,"native_source_only":True,"comparison_executed":False,
        "prior_matched_assignments_reconstructed_without_scoring":True,"fit_or_network_used":False,
        "per_project_or_row_exported":False,
        "decision":("review-confirmed-source-capacity" if eligible and crowded else "source-capacity-stop"),
        "roles":counts,
    }
    output.mkdir(mode=0o700)
    writer.write_fresh(output/"capacity.safe.json",report)
    return sha((output/"capacity.safe.json").read_bytes())


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    for name in ("e390-stage","replication-stage","e388-stage","commissioning-private",
                 "commissioning-confirmation-private","replication-private",
                 "replication-confirmation-private","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--authorize",required=True)
    cli.add_argument("--expected-protocol-sha256",required=True)
    try:
        os.umask(0o077)
        print(execute(cli.parse_args()))
    except (TypeError,KeyError,OSError,ValueError,OverflowError):
        raise SystemExit("E396 stopped at the sealed custody or exact cohort replay gate") from None
