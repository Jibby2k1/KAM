"""Bind the authored witness and sham positions to the existing opaque NQ wire."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import shutil
import stat
from tempfile import mkdtemp

import issue_nq_capsule as archived
import native_contract as native
from run_upstream_stock import admit_wire


PROTOCOL_SHA256 = "56ed4673639fee17599b5f32fd38ee341977f3e6c6c88a9f8bdf53cfa66d39ae"
WIRE_SHA256 = "76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d"
ISSUER_SHA256 = "d922289253d429651043eb32ab1bf0789df8ee5912bbcb44ee81df66ff9b3e41"
STUDY = "kam-nq-source-span-transport-development-ranges-v1"
RECEIPT = "kam-nq-source-span-transport-development-range-receipt-v1"
WIDTH = {"2k-4k": 26, "4k-8k": 26}


def keyed(words):
    return sha256(json.dumps(words, separators=(",", ":")).encode("utf-8")).hexdigest()


def opaque_key(path):
    info = path.lstat()
    native.require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                   and info.st_uid == os.getuid() and info.st_nlink == 1 and info.st_size == 32,
                   "require the original privately owned indexing key")
    return path.read_bytes()


def active_scope(row, record):
    width = row["prompt_width"]
    target_index = row["receiver"]
    native.require(record["input_tokens"] == width and record["views"] == {
        "ids": row["views"]["intact"], "removed": row["views"]["removed"], "sham": row["views"]["sham"]},
        "the archived edit words do not match the exact published opaque wire lineage")
    witness, control = set(), set()
    for edit in record["edit_ranges"]:
        for key in ("removed", "sham", "donor"):
            bound = edit[key]
            native.require(0 <= bound[0] < bound[1] <= target_index < width,
                           "a registered evidence, editorial or donor interval reaches the pre-answer receiver")
        witness.update(range(*edit["removed"]))
        control.update(range(*edit["sham"]))
    left, right = [row["views"][key] for key in ("removed", "sham")]
    native.require(witness and control and not (witness & control)
                   and any(left[i] != right[i] for i in witness)
                   and any(left[i] != right[i] for i in control)
                   and all(l == r or i in witness or i in control for i, (l, r) in enumerate(zip(left, right, strict=True))),
                   "archived witness and control unions fail exact native-token replacement geometry")
    return {"id": row["id"], "prompt_width": width, "receiver": target_index,
            "edit_ranges": record["edit_ranges"]}, len(witness)


def issue(archive, rows, key, commitment):
    identified = {hmac.new(key, f"{archived.STUDY}:family:{row['id']}".encode(), sha256).hexdigest(): row
                  for row in archive}
    native.require(len(identified) == len(archive) == 56
                   and len([row for row in rows if row["id"] in identified]) == len(rows) == 52,
                   "owner key does not recover the original archive-to-wire mapping")
    bands = Counter(archived.depth(row["prompt_width"]) for row in rows)
    native.require(bands == WIDTH, "the original fixed width allocation changed")
    scope, tokens = zip(*(active_scope(row, identified[row["id"]]) for row in rows), strict=True)
    capsule = {"study": STUDY, **commitment, "rows": list(scope)}
    linked = sha256(archived.json_bytes(capsule)).hexdigest()
    receipt = {"study": RECEIPT, **commitment, "range_capsule_sha256": linked, "articles": len(rows),
               "articles_by_width": dict(bands), "span_pairs_total": sum(len(row["edit_ranges"]) for row in scope),
               "witness_tokens_total": sum(tokens), "mean_witness_tokens": sum(tokens) / len(rows),
               "development_only": True, "native_forward_run": False}
    return capsule, receipt


def write_once(output, capsule, receipt):
    native.owner_dir(output.parent)
    native.require(not os.path.lexists(output), "the span plan destination already exists")
    stage = Path(mkdtemp(prefix=".span-plan-", dir=output.parent))
    try:
        for name, value in (("development-spans.private.json", capsule), ("development-spans.safe.json", receipt)):
            path = stage / name
            with path.open("xb") as file:
                file.write(archived.json_bytes(value))
                file.flush()
                os.fsync(file.fileno())
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(sha256(archived.json_bytes(receipt)).hexdigest(), "development-spans.safe.json")


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for label in ("protocol", "wire", "archive", "key", "out"):
        parser.add_argument(f"--{label}", type=Path, required=True)
    args = parser.parse_args()
    native.signed(args.protocol, PROTOCOL_SHA256, bytes_out=False)
    native.signed(Path(archived.__file__), ISSUER_SHA256, bytes_out=False)
    native.owner_dir(args.wire.parent)
    native.owner_dir(args.key.parent)
    wire = admit_wire(native.read_json(args.wire, WIRE_SHA256, private=True), archived.PROTOCOL_SHA)
    policy = archived.Policy()
    records = archived.load_archive(args.archive, archived.SHARDS, policy, keyed)
    commitment = {"protocol_sha256": PROTOCOL_SHA256, "wire_sha256": WIRE_SHA256,
                  "archive_manifest_sha256": policy.manifest_sha256, "archive_fixture_sha256": policy.fixture_sha256}
    write_once(args.out, *issue(records, wire, opaque_key(args.key), commitment))


if __name__ == "__main__":
    main()
