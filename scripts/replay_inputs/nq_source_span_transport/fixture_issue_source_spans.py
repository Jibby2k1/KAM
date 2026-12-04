"""Invented authored ranges and native prompt words for the span issuer."""
from copy import deepcopy
from hashlib import sha256
from hmac import new
from pathlib import Path
from tempfile import TemporaryDirectory

import issue_source_spans as owner


def reject(fn, expected):
    try:
        fn()
    except ValueError as failure:
        assert expected in str(failure)
    else:
        raise AssertionError("invalid invented source geometry was admitted")


def fixture():
    indexing_key = b"n" * 32
    source, wire = [], []
    for index in range(56):
        width = 3000 if index % 2 == 0 else 4100
        original = [0, 0, 1, 1, 3, 3, 5, 5] + [0] * (width - 8)
        removed, sham = original.copy(), original.copy()
        removed[2:4], sham[4:6] = original[6:8], original[6:8]
        example_id = str(index + 11)
        ranges = [{"removed": [2, 4], "sham": [4, 6], "donor": [6, 8]}]
        source.append({"id": example_id, "input_tokens": width, "edit_ranges": ranges,
                       "views": {"ids": original, "removed": removed, "sham": sham}})
        if index < 52:
            name = new(indexing_key, f"{owner.archived.STUDY}:family:{example_id}".encode(), sha256).hexdigest()
            wire.append({"id": name, "prompt_width": width, "receiver": width - 4, "target": [30],
                         "views": {"intact": original, "removed": removed, "sham": sham}})
    wire.sort(key=lambda row: row["id"])
    capsule, receipt = owner.issue(source, wire, indexing_key, {})
    assert receipt["articles"] == receipt["span_pairs_total"] == 52
    assert receipt["witness_tokens_total"] == 104
    assert receipt["articles_by_width"] == owner.WIDTH
    assert receipt["range_capsule_sha256"] == sha256(owner.archived.json_bytes(capsule)).hexdigest()
    assert all(set(row) == {"id", "prompt_width", "receiver", "edit_ranges"} for row in capsule["rows"])
    reject(lambda: owner.issue(source, wire, b"r" * 32, {}), "archive-to-wire")
    altered = deepcopy(wire)
    altered[0]["views"]["removed"][100] = 51
    reject(lambda: owner.issue(source, altered, indexing_key, {}), "exact published opaque wire lineage")
    boundary = deepcopy(wire)
    boundary[0]["receiver"] = 6
    reject(lambda: owner.issue(source, boundary, indexing_key, {}), "reaches the pre-answer")
    with TemporaryDirectory() as parent:
        path = Path(parent) / "output"
        owner.write_once(path, capsule, receipt)
        assert (path / "development-spans.private.json").read_bytes() == owner.archived.json_bytes(capsule)
        reject(lambda: owner.write_once(path, capsule, receipt), "already exists")


if __name__ == "__main__":
    owner.os.umask(0o077)
    fixture()
    print("Invented 56-to-52 authenticated mapping, exact source ranges and immutable outputs passed.")
