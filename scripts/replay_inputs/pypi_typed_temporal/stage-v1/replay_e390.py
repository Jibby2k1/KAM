"""Offline owner-only E390 custody replay and count-only temporal baseline."""
from argparse import ArgumentParser
import hashlib
import hmac
from importlib import import_module
from pathlib import Path
import os
import re
import sys

from method_e390 import K, METHODS, evaluate_role

HERE = Path(__file__).resolve().parent
STUDY = "kam-e390-pypi-typed-time-routing-v1"
PROTOCOL = "ed37948c213355a1db349124cf2384ac8803617536d6c7771b54d8b91ffd3810"
AUTH = "owner-local-E390-replay-confirmed-PyPI"
PIN = {
    "commissioning-first": "bcabe4be588e72851b386e1c87f66c1a5d6af1d77f9f51b2a6fea36e72ecfbd4",
    "commissioning-confirmed": "bb6ac6e21c94adc941331d015dd9e483779482a06eb2adcee34570107356cbbf",
    "replication-first": "d1c615fbecdef2c4ea67a87a893942cc32938c7c6a9bec28aca8c30f53a3ba97",
    "replication-confirmed": "37221a6fa5d47d7ea12a4e39768f30daccb322223c4ce0b717b37d60028fca77",
}
MANIFEST_REPLICATION = "aa26cd86787c95f4222d608f0d630827b380c160d76e700b42ce6c00c9347a99"
MANIFEST_E388 = "8b18eeae1db7e8320640c82f00350cba33e4154c9a1fd55e6f8822a34eb8f80e"
HEX = re.compile("[a-f0-9]{64}")


def check(condition, fail):
    if not condition:
        raise ValueError(fail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exact(path, pin):
    check(path.resolve() == path and not path.is_symlink(), "frozen-source-path")
    raw = path.read_bytes()
    check(sha(raw) == pin, "frozen-source-pin")
    return raw


def load_stage(root, manifest, expected):
    root = root.resolve()
    lines = exact(root/manifest, expected).decode("ascii").splitlines()
    names = set()
    for line in lines:
        pin, name = line.split(maxsplit=1)
        check(HEX.fullmatch(pin) and "/" not in name and name not in names, "invalid-source-manifest")
        names.add(name)
        exact(root/name, pin)


def load_inherited(replication, e388):
    replication, e388 = replication.resolve(), e388.resolve()
    load_stage(replication, "E383_REPLICATION_STAGE.sha256", MANIFEST_REPLICATION)
    load_stage(e388, "E388_STAGE.sha256", MANIFEST_E388)
    sys.path[:0] = [str(replication), str(e388)]
    modules = []
    for name, root in (("prospect_e383", replication), ("confirm_e387", replication),
                       ("replicate_e383", replication), ("confirm_e388", e388),
                       ("capture_e383", replication)):
        mod = import_module(name)
        check(Path(mod.__file__).resolve() == root/(name+".py"), "import-origin")
        modules.append(mod)
    return tuple(modules)


def safe_bytes():
    exact(HERE/"PROSPECTIVE_E390.md", PROTOCOL)
    return {key: exact(HERE/"parents"/(key+".safe.json"), pin) for key,pin in PIN.items()}


def replication_confirmation(confirmed_raw, owner, first, rebuilt, frame, modules):
    p, prefix, _, e388, _ = modules
    confirmed = prefix.local_json(confirmed_raw, "replication-confirmed-json")
    checks = {"study": e388.STUDY, "original_replication_safe_sha256": PIN["replication-first"],
              "frame_sha256": p.FRAME_PIN, "attempted": 9, "verified": 9,
              "original_admitted": 9, "equal_prefix_projects": 9, "halt": None,
              "dispositions": {"prefix-equal":9}, "raw_bodies_or_artifacts_retained": False,
              "per_row_exported": False, "all_cutoff_capacity_gates_reproduce": True,
              "decision": "confirmed"}
    check(all(confirmed.get(k, "missing") == v for k,v in checks.items())
          and p.canonical(first["capacity"]) == p.canonical(confirmed["capacity"]),
          "replication-confirmation-provenance")
    check(p.utc_us(first["capture_ended_utc"]) <= p.utc_us(confirmed["capture_started_utc"])
          <= p.utc_us(confirmed["capture_ended_utc"]), "replication-confirmation-chronology")
    check(type(owner) is dict and set(owner) == {"nonce_hex", "before", "after", "transport", "typed"},
          "replication-confirmation-owner-shape")
    check(type(owner["nonce_hex"]) is str and HEX.fullmatch(owner["nonce_hex"]), "replication-confirmation-nonce")
    nonce = bytes.fromhex(owner["nonce_hex"])
    for field, label, commitment in (
        ("before", b"E388-before-v1\0", "before_prefix_commitment_sha256"),
        ("after", b"E388-after-v1\0", "after_prefix_commitment_sha256"),
        ("typed", b"E388-typed-v1\0", "typed_commitment_sha256"),
        ("transport", b"E388-wire-v1\0", "wire_commitment_sha256"),
    ):
        check(type(owner[field]) is dict and len(owner[field]) == 9 and set(owner[field]) == set(rebuilt)
              and p.sha(label+nonce+p.canonical(owner[field])) == confirmed[commitment],
              "replication-confirmation-owner-commitment")
    for row in owner["transport"].values():
        prefix.valid_transport(row, frame)
    check(sum(row["body_bytes"] for row in owner["transport"].values()) == confirmed["verified_bytes"],
          "replication-confirmation-transport-bytes")
    role = frame["roles"]["replication"]
    replay = {name: prefix.rebuild(name, table, frame) for name,table in owner["typed"].items()}
    before = {name: prefix.cohort_prefix(files, states, role, frame) for name,(files,states) in rebuilt.items()}
    after = {name: prefix.cohort_prefix(files, states, role, frame) for name,(files,states) in replay.items()}
    check(p.canonical(before) == p.canonical(owner["before"]) == p.canonical(owner["after"]) == p.canonical(after),
          "replication-confirmation-exact-prefix")
    check(p.canonical(e388.with_status(p,{name: t[1] for name,t in replay.items()},frame))
          == p.canonical(first["capacity"]), "replication-confirmation-exact-census")
    return before


def bind_owner(frame, modules, safes, args):
    p, prefix, replication, e388, _ = modules
    first, first_end, initial = prefix.authenticate_parent(
        safes["commissioning-first"], prefix.read_parent_private(args.commissioning_private), frame)
    end = replication.authenticate_confirmation(
        safes["commissioning-confirmed"], PIN["commissioning-confirmed"],
        prefix.read_parent_private(args.commissioning_confirmation_private),
        first, first_end, initial, frame,
    )
    rfirst, independent = e388.baseline(
        replication, prefix, p, safes["replication-first"], prefix.read_parent_private(args.replication_private), frame)
    check(p.utc_us(rfirst["capture_started_utc"]) >= end and not set(initial) & set(independent),
         "replication-disjoint-chronology")
    exact_final = replication_confirmation(
        safes["replication-confirmed"], prefix.read_parent_private(args.replication_confirmation_private),
        rfirst, independent, frame, modules)
    old = {name: prefix.cohort_prefix(files, states, frame["roles"]["commissioning"], frame)
           for name,(files,states) in initial.items()}
    return {"commissioning": (first,initial,old), "replication": (rfirst,independent,exact_final)}


def confirmed_only(frame, role, rebuilt, bank, p):
    bounded = {}
    check(set(rebuilt) == set(bank), "confirmed-bank-complete")
    for name, (_, states) in rebuilt.items():
        bounded[name] = [s for s in states if str(s.version) in bank[name]["cohorts"]]
        check(p.qualify(states, frame["roles"][role], frame)
              == p.qualify(bounded[name], frame["roles"][role], frame), "confirmed-only-cohort-equivalence")
    return bounded


def hashed_mapping(p, nonce, role, project_pairs):
    def h(value):
        return hmac.new(nonce, p.canonical([STUDY, role, value]), hashlib.sha256).hexdigest()
    return {h(["project", name]): {"matched": [
                {side: [h([name, cutoff, version]) for cutoff,version in endpoints]
                 for side,endpoints in pair.items()} for pair in value["pairs"]],
             "controls": [h([name, i, versions]) for i,versions in enumerate(value["control_versions"])]}
             for name,value in project_pairs.items()}


def execute(args):
    check(args.authorize == AUTH and args.expected_protocol_sha256 == PROTOCOL, "owner-authorization")
    safes = safe_bytes()
    mods = load_inherited(args.replication_stage, args.e388_stage)
    p, _, _, _, writer = mods
    frame = p.load_frame()
    dest = args.output
    check(dest.is_absolute() and dest.parent.is_dir() and dest.parent.resolve() == dest.parent
          and not dest.exists() and not dest.is_symlink(), "fresh-owner-output")
    roles = bind_owner(frame, mods, safes, args)
    nonce = os.urandom(32)
    reports, maps = {}, {}
    for role, (safe, raw, bank) in roles.items():
        report, mapping = evaluate_role(role, frame, bank, confirmed_only(frame,role,raw,bank,p), safe["capacity"], p)
        reports[role], maps[role] = report, hashed_mapping(p, nonce, role, mapping)
    check(reports["commissioning"]["pairs"] == reports["replication"]["pairs"] == 13
          and reports["commissioning"]["contributing_projects"] == 8
          and reports["replication"]["contributing_projects"] == 7, "sealed-parent-denominators")
    private = {"nonce_hex": nonce.hex(), "mapping": maps}
    result = {
        "study": STUDY, "protocol_sha256": PROTOCOL, "candidate_budget": K, "methods": list(METHODS),
        "parent_safe_receipts_sha256": PIN, "source_frame_sha256": p.FRAME_PIN,
        "source_stage_manifests_sha256": {"e383-replication": MANIFEST_REPLICATION, "e388": MANIFEST_E388},
        "primary_role": "replication", "primary_contrast": "typed-time-minus-lexical-bm25",
        "primary_outcome": "project-equal-joint-endpoint-accuracy",
        "split_qualified_roles": ["commissioning", "replication"],
        "mapping_commitment_sha256": sha(b"E390-maps-v1\0"+nonce+p.canonical(maps)),
        "roles": reports, "per_row_exported": False, "per_project_exported": False,
        "prospective_method_fit": False, "network_or_gpu_used": False,
    }
    dest.mkdir(mode=0o700)
    writer.write_fresh(dest/"replay.private.json", private)
    writer.write_fresh(dest/"comparison.safe.json", result)
    return sha((dest/"comparison.safe.json").read_bytes())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("replication-stage", "e388-stage", "commissioning-private", "commissioning-confirmation-private",
                 "replication-private", "replication-confirmation-private", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--authorize", required=True)
    parser.add_argument("--expected-protocol-sha256", required=True)
    try:
        os.umask(0o077)
        print(execute(parser.parse_args()))
    except (OSError, TypeError, KeyError, ValueError, OverflowError):
        raise SystemExit("E390 stopped at a sealed custody, exact replay, or source comparability gate") from None
