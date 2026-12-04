"""Synthetic key normalization and fail-closed exact comparison checks."""

import json
from copy import deepcopy
from math import nextafter

from replay_wire import exact_replay_rows


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


new = [{"id": "invented", "geometry": {"arms": {64: 0.5, 256: 0.75}},
        "brackets": {64: 4096, 256: 8192}, "issued_words": {"low": "1234"}, "eligible": True}]
issued = json.loads(canon(new))
assert canon(new) != canon(issued)
assert exact_replay_rows(canon, new, issued)
for key, value in (("issued_words", {"low": "1235"}), ("eligible", False), ("id", "different"),
                   ("brackets", {64: 4097, 256: 8192}),
                   ("geometry", {"arms": {64: nextafter(0.5, 1.0), 256: 0.75}})):
    corrupted = deepcopy(new)
    corrupted[0][key] = value
    assert not exact_replay_rows(canon, corrupted, issued)
print("Exact JSON replay fixture passed, including single-float and word-commitment rejection.")
