"""Project authenticated archived 2Wiki inputs into an owner-local geometry capsule."""

from argparse import ArgumentParser
from hashlib import sha256
import hmac
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import stat
import sys


PROTOCOL_SHA256 = "f3c21ccd9c6b0a47253917f28826cc1237e50c1df326c4d5d004b14eff062a06"
HANDOFF_SHA256 = "ceee43bb06d01a7c8a4390c780acea67cc1299f4d0ea981c6ba3d7837ecd4210"
PREFLIGHT_SHA256 = "4e1f08d1bc80796e22131684ea1d75354bb2a7ef6e667d88bd3118dd150c691e"
SELECTION_SHA256 = "d826fb7c0a4cf3ca070ee3e02740a70746595b728d5b05d9a9d8f5f8cc0b753d"
PRECISION_SHA256 = "e585d8c98b7ad40879d6a4f84dbb493bdc9c8188d7b9d5ba0f950eb148dac9bf"
RENDER_SHA256 = "4cb98729a1d682541661cf74d511650683d42b08067e77a66c5bd3d0eafbc41d"
CONTRACT_SHA256 = "70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9"
VALIDATOR_SHA256 = "6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f"
FIT_AUTHORITY_SHA256 = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
WIRE_STUDY = "kam-2wiki-native-write-opportunity-wire-v1"
SAFE_STUDY = "kam-2wiki-native-write-opportunity-issuance-v1"
HMAC_DOMAIN = b"kam-2wiki-native-write-opportunity:family:v1:"
COUNTS = {"linked": 19, "unlinked": 148}
POLICY = "exclude_full_normalized_corpus_or_whole_issued_sentence_hits"
HEX = re.compile(r"[a-f0-9]{64}\Z")
EARLIER = (34141, 21765, 512)
MARKERS = ((12465, 425, 362, 512), (12465, 425, 426, 512))
TERMINAL = (25759, 25, 128009, 128006, 78191, 128007, 271)
WIRE_FILE = "opportunity-wire.private.json"
SAFE_FILE = "issuance.safe.json"


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def digest(value):
    return sha256(value).hexdigest()


def real_owner_folder(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "the issuer requires an owner-only ordinary directory")


def open_file(path, *, private=False):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as inp:
        info = os.fstat(inp.fileno())
        require(stat.S_ISREG(info.st_mode) and
                (not private or (info.st_uid == os.geteuid() and info.st_mode & 0o777 == 0o600)),
                "expected a regular input in the declared custody")
        return inp.read()


def pinned(path, stamp, *, private=False):
    raw = open_file(path, private=private)
    require(digest(raw) == stamp, "a sealed 2Wiki source, prospect or dependency digest differs")
    return raw


def module(path, commitment, module_name):
    body = pinned(path, commitment)
    spec = spec_from_file_location(module_name, path)
    require(spec is not None and spec.loader is not None and module_name not in sys.modules,
            "the historical exact validator is already imported or unresolved")
    obj = module_from_spec(spec)
    sys.modules[module_name] = obj
    exec(compile(body, str(path), "exec"), obj.__dict__)
    return obj


def load_archived_validator(contract, validator):
    old = module(contract, CONTRACT_SHA256, "native_contract")
    result = module(validator, VALIDATOR_SHA256, "_registered_panel_row_validator")
    require(old.PREFLIGHT_SHA256 == PREFLIGHT_SHA256 and old.SELECTION_LOCK_SHA256 == SELECTION_SHA256
            and old.PRECISION_SHA256 == PRECISION_SHA256 and old.FROZEN_COUNTS == COUNTS,
            "the historical validator does not implement the archived panel rules")
    return old, result


def validate_winner(preflight, selection, handoff):
    expected = {"exclusion_policy": POLICY, "minimum_unlinked": 8, "precision_protocol_sha256": PRECISION_SHA256,
                "preflight_sha256": PREFLIGHT_SHA256, "selection_sha_domain": "kam-2wiki-unlinked-native-forward-v1:select:",
                "study": "kam-2wiki-native-forward-selection-lock-v1"}
    require(selection == expected and preflight["study"] == "kam-2wiki-native-forward-source-preflight-v1"
            and preflight["precision_protocol_sha256"] == PRECISION_SHA256
            and preflight["original_render_receipt_sha256"] == RENDER_SHA256
            and preflight["model_executed"] is False and preflight["panel_materialized"] is False
            and preflight["private_rows_exported"] is False and preflight["rows_audited"] == 285
            and preflight["rendered_and_matched_rows"] == 194 and preflight["initial_component_ceiling"] == COUNTS,
            "the exact original source preflight and selection do not agree")
    normalized, issued = preflight["normalized_text"], preflight["issued_exact_sentence"]
    require(normalized["matched_row_count"] == 0 and normalized["coverage"]["nonempty_pattern_count"] == 1995
            and issued["matched_row_count"] == 0 and issued["coverage"]["issued_windows_scanned"] == 6144
            and issued["coverage"]["row_role_coverage"] == 582
            and issued["fit"]["authority_sha256"] == FIT_AUTHORITY_SHA256,
            "the archived corpus and issued-window coverage does not establish the recorded source exclusions")
    rule = preflight["hypothetical_exclusion_policy_capacity"][POLICY]
    wanted = {"components_with_normalized_hits": 0, "components_with_token_diagnostic_hits": 0,
              "pure_components_after_audit": COUNTS, "pure_components_before_audit": COUNTS,
              "row_exclusions": {"mixed_rows": 2}}
    require(rule == wanted and handoff["scope"] == wanted and handoff["preflight_sha256"] == PREFLIGHT_SHA256
            and handoff["selection_lock_sha256"] == SELECTION_SHA256,
            "the handoff does not descend from the exact archived pure-family winner policy")


def one_marker(tokens, marker, start, stop):
    positions = [i for i in range(start, stop - len(marker) + 1) if tuple(tokens[i:i + len(marker)]) == marker]
    require(len(positions) == 1, "source option boundary is not unique in the archived token layout")
    return positions[0]


def prove_in_article(tokens, owner_view, old):
    """Confirm all original spans before Choice and bind each to its original article."""
    require(tuple(tokens[-len(TERMINAL):]) == TERMINAL, "registered terminal Choice position changed")
    end = len(tokens) - len(TERMINAL)
    start = len(old.HEADER)
    earlier = one_marker(tokens, EARLIER, start, end)
    a, b = (one_marker(tokens, marker, start, end) for marker in MARKERS)
    require(earlier + len(EARLIER) < a and a + len(MARKERS[0]) < b and b + len(MARKERS[1]) < end,
            "the archived earlier and candidate articles are not in their original order")
    regions = ((a + len(MARKERS[0]), b), (b + len(MARKERS[1]), end))
    option = owner_view["gold_option"]
    require(type(option) is int and option in (0, 1), "archive orientation is malformed")
    for role, positions in owner_view["mask"].items():
        begin, finish = regions[1 - option if role == "foil" else option]
        require(all(begin <= i < finish for i in positions), "a native source mask does not lie wholly in its archived article")
    # No choice key or other custody-only fields leave this byte-preserving projection.
    return {"tokens": tokens, "evidence": owner_view["mask"]["gold"], "same_article": owner_view["mask"]["null"]}


def new_family_id(key, prior):
    require(type(key) is bytes and len(key) == 32 and type(prior) is str and HEX.fullmatch(prior), "invalid HMAC custody input")
    return hmac.digest(key, HMAC_DOMAIN + prior.encode("ascii"), "sha256").hex()


def project_owner_rows(old, prior_wire, prior_owner, key):
    original, projected = set(), []
    for wire, owner in zip(prior_wire["rows"], prior_owner["rows"], strict=True):
        require(wire["id"] == owner["id"] and owner["family"] not in original, "validated archive rows do not agree")
        original.add(owner["family"])
        views = [prove_in_article(tokens, annotation, old)
                 for tokens, annotation in zip(wire["presentations"], owner["orders"], strict=True)]
        if owner["cohort"] == "unlinked":
            projected.append({"id": new_family_id(key, owner["family"]), "presentations": views})
    fresh = {row["id"] for row in projected}
    require(len(original) == sum(COUNTS.values()) and len(projected) == len(fresh) == COUNTS["unlinked"]
            and not original.intersection(fresh) and fresh.isdisjoint(row["id"] for row in prior_wire["rows"]),
            "the exact 148 fresh pseudonyms do not project from 167 independent source families")
    return sorted(projected, key=lambda row: row["id"])


def build_capsule(old, validator, first, replica, historical_pin, preflight, selection, key):
    handoff, wire, widths = validator.admit_handoffs(first, replica, historical_pin)
    validate_winner(preflight, selection, handoff)
    # The sealed original owner validator checks all 167 source rows, both orientations
    # and masks, without accessing any result tape or outcome module operation.
    cohorts, _, _ = validator.owner_masks(first, replica, handoff, wire)
    require(len(widths) == 2 * sum(COUNTS.values()) and len(cohorts) == sum(COUNTS.values()),
            "owner validation failed to cover the complete parent panel")
    owner = json.loads(old.signed(first / "owner/orientation.private.json", handoff["owner_sha256"], private=True))
    rows = project_owner_rows(old, wire, owner, key)
    lineage = {"protocol_sha256": PROTOCOL_SHA256, "prior_handoff_sha256": historical_pin,
               "prior_wire_sha256": handoff["wire_sha256"], "prior_owner_sha256": handoff["owner_sha256"]}
    projected_wire = {"study": WIRE_STUDY, **lineage, "rows": rows}
    sizes = [len(view["tokens"]) for row in rows for view in row["presentations"]]
    safe = {"study": SAFE_STUDY, **lineage, "prior_source_preflight_sha256": PREFLIGHT_SHA256,
            "prior_selection_lock_sha256": SELECTION_SHA256, "prior_render_receipt_sha256": RENDER_SHA256,
            "issuer_sha256": digest(Path(__file__).read_bytes()), "fit_authority_sha256": FIT_AUTHORITY_SHA256,
            "prior_source_cases_audited": sum(COUNTS.values()), "cases": len(rows), "presentations": len(sizes),
            "width_extrema": [min(sizes), max(sizes)], "wire_sha256": digest(canonical(projected_wire)),
            "distinct_replicas_exact": True, "archive_token_words_and_mirror_order_exact": True,
            "linked_cases_emitted": 0, "worker_has_answer_orientation": False,
            "prior_case_scores_opened": False, "publisher_rows_opened": False, "model_executed": False}
    return projected_wire, safe


def save(path, content):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(canonical(content))
        out.flush()
        os.fsync(out.fileno())


def run(args):
    pinned(args.protocol, PROTOCOL_SHA256)
    real_owner_folder(args.out.parent)
    require(not os.path.lexists(args.out), "use a never-issued owner directory")
    secret = open_file(args.key, private=True)
    require(len(secret) == 32, "a fresh owner-only 32-byte HMAC key is required")
    preflight = json.loads(pinned(args.source_preflight, PREFLIGHT_SHA256))
    selection = json.loads(pinned(args.selection_lock, SELECTION_SHA256))
    old, validator = load_archived_validator(args.old_contract, args.old_validator)
    wire, manifest = build_capsule(old, validator, args.panel, args.replica, HANDOFF_SHA256, preflight, selection, secret)
    args.out.mkdir(mode=0o700)
    real_owner_folder(args.out)
    save(args.out / WIRE_FILE, wire)
    save(args.out / SAFE_FILE, manifest)
    print(digest(canonical(manifest)), SAFE_FILE)
    print(manifest["wire_sha256"], WIRE_FILE)


def main():
    os.umask(0o077)
    ap = ArgumentParser(description=__doc__)
    for option in ("protocol", "panel", "replica", "source-preflight", "selection-lock", "old-contract",
                   "old-validator", "key", "out"):
        ap.add_argument("--" + option, type=Path, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
