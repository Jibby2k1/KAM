"""Owner-only E402 balanced-rotation projection with exact E389 source replay."""

from argparse import ArgumentParser
from itertools import product
import os
from pathlib import Path

import common_e402 as c

AUTH = "authorized-owner-E402-TimeDial-same-panel-balance-projection"


def rotated(choices, rotation):
    return tuple(choices[(j + rotation) % 4] for j in range(4))


def options_only(parent, row, choices):
    # Retain the exact E389 full instruction and both option/answer delimiters, without turns.
    original = parent.prompt(row, choices, "full-native").split("\n")
    first = len(original) - (len(parent.LETTERS) + 2)
    c.require(original[first] == "Options:" and original[-1] == "Answer:"
              and original[1] == "Dialogue:", "original_E389_template_shape_changed")
    return "\n".join([original[0], *original[first:]])


def bridge_geometry(old_geometry, new_geometry):
    expected = {old: [] for old in c.ANCESTRY.values()}
    for lane in old_geometry:
        if lane["mode"] in expected:
            expected[lane["mode"]].append({k: v for k, v in lane.items() if k != "mode"})
    actual = {old: [] for old in c.ANCESTRY.values()}
    for lane in new_geometry:
        if lane["mode"] in c.ANCESTRY:
            actual[c.ANCESTRY[lane["mode"]]].append({k: v for k, v in lane.items() if k != "mode"})
    return actual == expected


def build(parent, records, nonce, tok, old_wire, old_key):
    wire = []
    bridge = 0
    for ordinal, row, choices, key in parent.layouts(records, nonce):
        c.require(key == old_key[ordinal], "E402_canonical_key_or_ordinal_changed")
        for role, rotation in product(("full", "options"), range(4)):
            mode = f"{role}-{rotation}"
            options = rotated(choices, rotation)
            if role == "full":
                text = parent.prompt(row, options, "full-native")
            else:
                text = options_only(parent, row, options)
            if mode in c.ANCESTRY:
                old_mode = c.ANCESTRY[mode]
                old = old_wire[ordinal * len(parent.MODES) + parent.MODES.index(old_mode)]
                c.require(c.exact(old, {"ordinal": ordinal, "mode": old_mode}) and
                          text == parent.prompt(row, choices, old_mode), "E402_historical_template_changed")
                tokens = old["tokens"]
                bridge += 1
            else:
                tokens = parent.token_prefix(tok, text)
            wire.append({"ordinal": ordinal, "mode": mode, "tokens": tokens})
    return wire, bridge


def projection_artifacts(parent, raw, records, form, nonce, tok, files, prior, *, n=c.QUESTIONS):
    old_wire, old_key = parent.build(records, nonce, tok)
    old = parent.artifact_bundle(c.digest(raw), form, old_wire, old_key, nonce, files, questions=n)
    expected = (prior["source"], prior["wire"], prior["reader"], prior["key"], prior["custody"])
    c.require(tuple(map(c.digest, old)) == expected, "E389_source_wire_or_key_exact_replay_failed")
    old_receipt = c.load(old[2])
    wire, count = build(parent, records, nonce, tok, old_wire, old_key)
    geometry = c.geometry(wire, n)
    c.require(count == 2*n and bridge_geometry(old_receipt["geometry"], geometry), "E402_historical_geometry_changed")
    wire_bytes = c.encode(wire)
    binding = {"study": c.STUDY, "protocol_sha256": c.PROTOCOL, "parent_source_stage_sha256": c.PARENT_SOURCE_STAGE,
               "parent_source_receipt_sha256": prior["source"], "parent_reader_receipt_sha256": prior["reader"],
               "parent_reader_wire_sha256": prior["wire"]}
    receipt = {**binding, "source_sha256": c.digest(raw), "source_lock_sha256": c.SOURCE_LOCK,
               "source_git_blob_sha1": c.BLOB, "tokenizer_files": files, "answer_token_ids": list(parent.ANSWER_IDS),
               "rows": len(wire), "wire_sha256": c.digest(wire_bytes), "geometry": geometry,
               "answer_key_transferred": False, "parent_full_02_token_rows_equal": count,
               "parent_full_02_geometry_exact": True}
    c.validate_reader(receipt, n)
    receipt_bytes = c.encode(receipt)
    owner = {**binding, "native_questions": n, "new_reader_receipt_sha256": c.digest(receipt_bytes),
             "new_reader_wire_sha256": receipt["wire_sha256"], "parent_custody_sha256": prior["custody"],
             "parent_grade_key_sha256": prior["key"]}
    c.require(c.fields(owner, c.OWNER_FIELDS), "owner_binding_shape_changed")
    return wire_bytes, receipt_bytes, c.encode(owner)


def project(args):
    c.require(args.authorization == AUTH, "E402_owner_authorization")
    c.verify_protocol()
    parent = c.parent_projector(args.e389_source_stage)
    base = args.e389_projection
    old_receipt = c.read(base/"reader-stage"/"reader-receipt.json", args.e389_reader_sha256)
    old_custody = c.read(base/"owner-private"/"custody.private.json", args.e389_custody_sha256)
    c.require(c.fields(old_custody, c.PARENT_OWNER_FIELDS) and c.exact(old_custody, {
        "study": c.PARENT_STUDY, "protocol_sha256": c.PARENT_PROTOCOL, "source_lock_sha256": c.SOURCE_LOCK,
        "source_receipt_sha256": args.e389_source_sha256, "reader_receipt_sha256": args.e389_reader_sha256,
        "native_questions": c.QUESTIONS,
    }) and c.sha(old_custody["nonce_hex"]) and c.sha(old_custody["grade_key_sha256"]) and
        c.sha(old_custody["blind_wire_sha256"]) and
        c.exact(old_receipt, {"wire_sha256": old_custody["blind_wire_sha256"]}),
        "E389_owner_custody_changed")
    old_source = c.read(base/"source.safe.json", args.e389_source_sha256, private=False)
    raw = parent.original_bytes(args.input)
    c.require(c.exact(old_source, {"source_sha256": c.digest(raw)}), "E389_raw_source_digest_changed")
    records, form = parent.parse(raw)
    tok, files = parent.load_tokenizer(args.tokenizer, parent.check_stage())
    prior = {"source": args.e389_source_sha256, "reader": args.e389_reader_sha256,
             "custody": args.e389_custody_sha256, "wire": old_custody["blind_wire_sha256"],
             "key": old_custody["grade_key_sha256"]}
    wire, receipt, owner = projection_artifacts(parent, raw, records, form, bytes.fromhex(old_custody["nonce_hex"]),
                                                tok, files, prior)
    root = args.output
    c.require(root.is_absolute() and root.parent.resolve() == root.parent and not root.exists()
              and not root.is_symlink(), "E402_fresh_owner_output_required")
    root.mkdir(mode=0o700)
    reader, private = root/"reader-stage", root/"owner-private"
    reader.mkdir(mode=0o700)
    private.mkdir(mode=0o700)
    c.write(reader/"blind-wire.json", wire)
    receipt_pin = c.write(reader/"reader-receipt.json", receipt)
    owner_pin = c.write(private/"custody.private.json", owner)
    return {"reader_receipt_sha256": receipt_pin, "custody_sha256": owner_pin}


def main():
    cli = ArgumentParser(description=__doc__)
    for field in ("input", "tokenizer", "e389-source-stage", "e389-projection", "output"):
        cli.add_argument("--"+field, required=True, type=Path)
    for field in ("authorization", "e389-reader-sha256", "e389-source-sha256", "e389-custody-sha256"):
        cli.add_argument("--"+field, required=True)
    os.umask(0o077)
    print(c.encode(project(cli.parse_args())).decode("ascii"), end="")


if __name__ == "__main__":
    main()
