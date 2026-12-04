"""Invented roster, deliberately blocked NPZ members and exact rank-coordinate checks."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import project_native_profiles as worker
from roster_projection import roster


def fail(function, detail):
    try:
        function()
    except ValueError as error:
        assert detail in str(error), str(error)
    else:
        raise AssertionError(f"expected guard: {detail}")


def generated_rows():
    metadata = (("z", "linked", 1), ("w", "unlinked", 0), ("w", "unlinked", 1), ("z", "linked", 0))
    return [{"id": ident, "expected": mirror, "ids": list(range(16 + (ordinal % 2))),
             "cohort": cohort} for ordinal, (ident, cohort, mirror) in enumerate(metadata)]


def admit_fixture():
    raw = json.dumps(
        {"excluded_task": {"text": 'DO NOT DECODE "this" ] string', "nested": [{"margins": [1.0, -2.0]}, False]},
         "retrieval": generated_rows(), "also_excluded": ["x", 21]},
        sort_keys=False).encode()
    normal_loads = json.loads

    def only_roster_strings(value):
        assert value not in (b'"DO NOT DECODE \\"this\\" ] string"', b'"nested"', b'"margins"')
        assert value.startswith(b'"') and not value.startswith(b"[")
        return normal_loads(value)

    with patch("roster_projection.json.loads", only_roster_strings):
        pairs, strata, widths = roster(raw, per_cohort=1)
    assert pairs.tolist() == [[3, 0], [1, 2]]
    assert strata.tolist() == [0, 1] and widths == [16, 17, 16, 17]
    wrong = raw.replace(b'"expected": 1', b'"expected": 2', 1)
    fail(lambda: roster(wrong, per_cohort=1), "mirror is invalid")
    wrong = raw.replace(b'"ids": [0,', b'"ids": [-1,', 1)
    fail(lambda: roster(wrong, per_cohort=1), "integer token lists")
    return pairs, strata, widths


def authored_masks(pairs, strata, widths):
    spans, null = {"study": worker.original.SPAN_STUDY, "records": []}, {"study": worker.NULL_STUDY, "records": []}
    for i, width in enumerate(widths):
        base = {"ordinal": i, "token_count": width, "token_sha256": f"{i:064x}"}
        spans["records"].append({**base, "gold": [1, 2, 3, 4], "foil": [5, 6, 7, 8]})
        null["records"].append({**base, "null": [9, 10, 11, 12] if i in pairs[0] else []})
    expected = {"linked": 1, "unlinked": 0}
    masks, selection = worker.match_masks(spans, null, widths, pairs, strata,
                                         expected=expected, original_counts={"linked": 1, "unlinked": 1})
    assert selection.tolist() == [True, False]
    changed = deepcopy(null)
    changed["records"][pairs[0][1]]["null"] = [1, 2, 3, 4]
    fail(lambda: worker.match_masks(spans, changed, widths, pairs, strata, expected=expected), "overlap")
    changed = deepcopy(null)
    changed["records"][pairs[0][1]]["null"] = []
    fail(lambda: worker.match_masks(spans, changed, widths, pairs, strata, expected=expected), "across mirrors")
    changed = deepcopy(null)
    changed["records"][pairs[0][1]]["token_sha256"] = "a" * 64
    fail(lambda: worker.match_masks(spans, changed, widths, pairs, strata, expected=expected), "token commitment")
    return masks


def projection_fixture(pairs, widths, masks):
    offsets = np.asarray([0, *np.cumsum(widths)], dtype=np.int32)
    scores = np.zeros((int(offsets[-1]), len(worker.LAYERS), worker.HEADS), dtype=np.float32)
    for mirror, i in enumerate(pairs[0]):
        values = scores[offsets[i]:offsets[i+1]]
        values[masks[i][0], 1, 2] = 2 if mirror == 0 else -1
        values[masks[i][0][0], 0, 3] = 1
        values[masks[i][1][0], 0, 3] = 1
    got = worker.project(offsets, scores, widths, pairs[:1], masks)
    expected = np.full((2, 4, 4), .5)
    expected[:, 1, 2] = [1., 0.]
    x = np.array([1., 0., 0., 0.])[:, None]
    y = np.array([1., 0., 0., 0.])[None, :]
    expected[:, 0, 3] = ((x > y) + .5 * (x == y)).mean()
    assert np.array_equal(got.reshape(2, 4, 4), expected)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "known.private.npz"
        with path.open("wb") as f:
            np.savez(f, offsets=offsets, scores=scores, top=np.array([{"skip": True}], dtype=object),
                     logits=np.array([{"skip": True}], dtype=object))
        with np.load(path, allow_pickle=False) as f:
            fail(lambda: f["logits"], "Object arrays")
            fail(lambda: f["top"], "Object arrays")
        pin = sha256(path.read_bytes()).hexdigest()
        recovered = worker.tape_fields(path, pin)
        assert np.array_equal(recovered[0], offsets) and np.array_equal(recovered[1], scores)
        fail(lambda: worker.tape_fields(path, "a" * 64), "SHA-256")
        corrupt = offsets.copy()
        corrupt[1] += 1
        fail(lambda: worker.project(corrupt, scores, widths, pairs[:1], masks), "legal packed offsets")
    return got


def projection_custody(vector):
    profiles = np.broadcast_to(vector, worker.projection_shape(1)).copy()
    strata = np.array([0], dtype=np.uint8)
    expected = {"linked": 1, "unlinked": 0}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        arguments = ({"prospect_sha256": "a" * 64}, profiles, strata)
        pin = worker.save_projection(root / "out", *arguments, expected=expected)
        copy = worker.save_projection(root / "copy", *arguments, expected=expected)
        assert pin == copy
        loaded, codes = worker.load_projection(root / "out", pin, expected=expected)
        assert np.array_equal(loaded, profiles) and np.array_equal(codes, strata)
        fail(lambda: worker.load_projection(root / "out", "b" * 64, expected=expected), "independent commitment")
        file = root / "out" / worker.PRIVATE
        file.write_bytes(file.read_bytes() + b" ")
        fail(lambda: worker.load_projection(root / "out", pin, expected=expected), "sealed manifest")


def main():
    os.umask(0o077)
    pairs, strata, widths = admit_fixture()
    masks = authored_masks(pairs, strata, widths)
    vector = projection_fixture(pairs, widths, masks)
    projection_custody(vector)
    print("Generated roster, mirrored masks, unopened prediction members, exact rank axes and sealed custody passed.")


if __name__ == "__main__":
    main()
