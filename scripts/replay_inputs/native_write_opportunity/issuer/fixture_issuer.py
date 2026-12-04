"""Invented 167-family archive fixture for the answer-stripped issuer."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import issue_capsule as issue


def reject(test, *args):
    try:
        test(*args)
    except (ValueError, KeyError, FileExistsError):
        return
    raise AssertionError("invalid generated capsule case was accepted")


def fake_hash(kind, i):
    return sha256(f"synthetic:{kind}:{i}".encode()).hexdigest()


def candidates(i, gold_option):
    positive, comparison, foil = ([50 + i, 301, 302, 303], [60 + i, 401, 402, 403], [70 + i, 501, 502, 503])
    docs = (positive + comparison, foil) if gold_option == 0 else (foil, positive + comparison)
    tokens = [128000, 128006, 882, 128007, 271, 990, *issue.EARLIER, *positive, 991]
    regions = []
    for j, span in enumerate(docs):
        tokens.extend(issue.MARKERS[j])
        start = len(tokens)
        regions.append(start)
        tokens.extend(span)
    tokens.extend(issue.TERMINAL)
    g = regions[gold_option]
    r = regions[1 - gold_option]
    return tokens, {"gold_option": gold_option, "mask": {"gold": list(range(g, g + 4)),
                                                        "null": list(range(g + 4, g + 8)),
                                                        "foil": list(range(r, r + 4))}}


def make_archives():
    common = {"precision_protocol_sha256": issue.PRECISION_SHA256, "preflight_sha256": issue.PREFLIGHT_SHA256,
              "selection_lock_sha256": issue.SELECTION_SHA256}
    rows = []
    for i in range(sum(issue.COUNTS.values())):
        normal, mirror = candidates(i, i % 2), candidates(i, 1 - i % 2)
        case_id = fake_hash("wire", i)
        roster = {"id": case_id, "family": fake_hash("family", i),
                  "cohort": "linked" if i < issue.COUNTS["linked"] else "unlinked",
                  "orders": [normal[1], mirror[1]]}
        rows.append((case_id, {"id": case_id, "presentations": [normal[0], mirror[0]]}, roster))
    rows.sort(key=lambda entry: entry[0])
    wire = {"study": "kam-2wiki-native-forward-wire-v1", **common, "option_tokens": [32, 33], "rows": [r[1] for r in rows]}
    owner = {"study": "kam-2wiki-native-forward-owner-v1", **common, "wire_sha256": issue.digest(issue.canonical(wire)),
             "rows": [r[2] for r in rows]}
    return wire, owner


def witness(wire, owner):
    common = {"preflight_sha256": issue.PREFLIGHT_SHA256, "selection_lock_sha256": issue.SELECTION_SHA256}
    selection = {"exclusion_policy": issue.POLICY, "minimum_unlinked": 8, "precision_protocol_sha256": issue.PRECISION_SHA256,
                 "preflight_sha256": issue.PREFLIGHT_SHA256, "selection_sha_domain": "kam-2wiki-unlinked-native-forward-v1:select:",
                 "study": "kam-2wiki-native-forward-selection-lock-v1"}
    scope = {"components_with_normalized_hits": 0, "components_with_token_diagnostic_hits": 0,
             "pure_components_after_audit": issue.COUNTS, "pure_components_before_audit": issue.COUNTS,
             "row_exclusions": {"mixed_rows": 2}}
    source = {"study": "kam-2wiki-native-forward-source-preflight-v1", "precision_protocol_sha256": issue.PRECISION_SHA256,
              "original_render_receipt_sha256": issue.RENDER_SHA256, "model_executed": False, "panel_materialized": False,
              "private_rows_exported": False, "rows_audited": 285, "rendered_and_matched_rows": 194,
              "initial_component_ceiling": issue.COUNTS, "hypothetical_exclusion_policy_capacity": {issue.POLICY: scope},
              "normalized_text": {"matched_row_count": 0, "coverage": {"nonempty_pattern_count": 1995}},
              "issued_exact_sentence": {"matched_row_count": 0, "coverage": {"issued_windows_scanned": 6144, "row_role_coverage": 582},
                                        "fit": {"authority_sha256": issue.FIT_AUTHORITY_SHA256}}}
    handoff = {"study": "kam-2wiki-native-forward-handoff-v1", **common, "scope": scope,
               "wire_sha256": issue.digest(issue.canonical(wire)), "owner_sha256": issue.digest(issue.canonical(owner)),
               "model_executed": False, "worker_contains_role_or_gold_labels": False}
    return source, selection, handoff


def archive(path, wire, owner, handoff):
    for dest in (path, path / "worker", path / "owner"):
        dest.mkdir(mode=0o700)
    issue.save(path / "handoff.safe.json", handoff)
    issue.save(path / "worker/wire.private.json", wire)
    issue.save(path / "owner/orientation.private.json", owner)


def tests(old, validator, directory):
    wire, owner = make_archives()
    source, selection, handoff = witness(wire, owner)
    pin = issue.digest(issue.canonical(handoff))
    a, b = directory / "original", directory / "replica"
    archive(a, wire, owner, handoff)
    archive(b, wire, owner, handoff)
    toy_key = bytes(range(32))
    result, receipt = issue.build_capsule(old, validator, a, b, pin, source, selection, toy_key)
    again, same = issue.build_capsule(old, validator, a, b, pin, source, selection, toy_key)
    assert issue.canonical(result) == issue.canonical(again) and issue.canonical(receipt) == issue.canonical(same)
    assert set(result) == {"study", "protocol_sha256", "prior_handoff_sha256", "prior_wire_sha256", "prior_owner_sha256", "rows"}
    assert result["study"] == issue.WIRE_STUDY and receipt["wire_sha256"] == issue.digest(issue.canonical(result))
    assert receipt["presentations"] == 296 and receipt["prior_source_cases_audited"] == 167
    assert receipt["linked_cases_emitted"] == 0 and receipt["prior_case_scores_opened"] is False
    assert len(result["rows"]) == 148
    assert [r["id"] for r in result["rows"]] == sorted(r["id"] for r in result["rows"])
    parent = {issue.new_family_id(toy_key, src["family"]): (old_wire, src)
              for old_wire, src in zip(wire["rows"], owner["rows"], strict=True) if src["cohort"] == "unlinked"}
    assert sorted(parent) == [r["id"] for r in result["rows"]]
    for row in result["rows"]:
        assert set(row) == {"id", "presentations"}
        old_wire, src = parent[row["id"]]
        for j, view in enumerate(row["presentations"]):
            assert set(view) == {"tokens", "evidence", "same_article"} and view["tokens"] == old_wire["presentations"][j]
            assert view["evidence"] == src["orders"][j]["mask"]["gold"]
            assert view["same_article"] == src["orders"][j]["mask"]["null"]

    rotated, _ = issue.build_capsule(old, validator, a, b, pin, source, selection, toy_key[::-1])
    assert not {r["id"] for r in rotated["rows"]} & {r["id"] for r in result["rows"]}
    reject(issue.build_capsule, old, validator, a, a, pin, source, selection, toy_key)
    reject(issue.build_capsule, old, validator, a, b, fake_hash("wrong", 1), source, selection, toy_key)
    reject(issue.new_family_id, b"tiny", owner["rows"][0]["family"])
    patched = deepcopy(selection)
    patched["exclusion_policy"] = "improper-relaxation"
    reject(issue.validate_winner, source, patched, handoff)
    patched = deepcopy(source)
    patched["issued_exact_sentence"]["matched_row_count"] = 1
    reject(issue.validate_winner, patched, selection, handoff)

    malformed = deepcopy(owner)
    for view in malformed["rows"][0]["orders"]:
        # The same evidence words occur in the earlier article in both mirrors.
        # The legacy relative-position and mirrored-word checks allow this invented
        # fixture; the new pre-Choice article-membership audit must reject it.
        view["mask"]["gold"] = [9, 10, 11, 12]
    c, d = directory / "other", directory / "other-replica"
    _, _, wrong_handoff = witness(wire, malformed)
    wrong_pin = issue.digest(issue.canonical(wrong_handoff))
    archive(c, wire, malformed, wrong_handoff)
    archive(d, wire, malformed, wrong_handoff)
    legacy_handoff, legacy_wire, _ = validator.admit_handoffs(c, d, wrong_pin)
    validator.owner_masks(c, d, legacy_handoff, legacy_wire)
    reject(issue.build_capsule, old, validator, c, d, wrong_pin, source, selection, toy_key)

    cut = deepcopy(wire["rows"][0]["presentations"][0])
    cut[-7] = 31
    reject(issue.prove_in_article, cut, owner["rows"][0]["orders"][0], old)

    (b / "owner/orientation.private.json").unlink()
    issue.save(b / "owner/orientation.private.json", malformed)
    reject(issue.build_capsule, old, validator, a, b, pin, source, selection, toy_key)

    output = directory / "output"
    output.mkdir(mode=0o700)
    issue.save(output / issue.WIRE_FILE, result)
    issue.save(output / issue.SAFE_FILE, receipt)
    assert (output / issue.WIRE_FILE).stat().st_mode & 0o777 == 0o600
    assert (output / issue.SAFE_FILE).stat().st_mode & 0o777 == 0o600
    reject(issue.save, output / issue.WIRE_FILE, rotated)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--old-contract", type=Path, required=True)
    parser.add_argument("--old-validator", type=Path, required=True)
    args = parser.parse_args()
    old, validator = issue.load_archived_validator(args.old_contract, args.old_validator)
    with TemporaryDirectory(prefix=".invented-issuance-", dir=Path(__file__).resolve().parent) as path:
        tests(old, validator, Path(path))
    print("Invented 167-family custody, archive replication, article boundaries, role stripping and HMAC checks passed.")


if __name__ == "__main__":
    main()
