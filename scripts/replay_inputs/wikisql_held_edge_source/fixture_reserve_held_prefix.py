"""Verify the WikiSQL held-prefix reservation with invented families only."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import materialize_held as release
import qualify_held as frozen
import reserve_held_prefix as reserve


def reject(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("an invalid generated reservation was accepted")


def rank(root):
    return frozen.ordering("family", root)


def coverage(root, families, rows):
    ordered = sorted(families, key=rank)
    tables = {key: SimpleNamespace(table_id=key[1]) for key in families}
    questions = {key: {"generated": [("Generated question?", (0,))]} for key in families}
    with sqlite3.connect(root / "test.db"):
        pass
    for skip in (0, 1):
        # Alternate generated eligibility masks, each first reaching 48 at root 123.
        selected = set(ordered[skip:94 + skip:2] + [ordered[122]])
        accessed = []

        def fake_qualification(_db, _tokenizer, _table, _question, _program, _row, component, _counts, _key):
            accessed.append(component)
            return {"accepted"} if component in selected else None

        assert len(selected) == reserve.PRIOR_QUALIFIED
        with (patch.object(frozen, "qualification", fake_qualification),
              patch.object(frozen, "filler_atoms", return_value=()),
              patch.object(frozen, "layout_check", return_value={}),
              patch.object(frozen.w, "reconcile", return_value=None),
              patch.object(frozen.w, "supported_program", return_value=None),
              patch.object(frozen.w, "execute", return_value={0})):
            profiles, counts = frozen.qualify(root, tables, questions, families, None, bytes([skip]) * 32)
        assert len(profiles) == 48 and counts["unreserved_test_components_inspected"] == 123
        assert accessed == [row["root"] for row in rows]
        assert selected <= reserve.reserved_members(rows, rank, 123)
        assert not set(ordered[123:]).intersection(reserve.reserved_members(rows, rank, 123))


def fixture_nominees(root):
    flags = {"point_at_least_0p20": True, "simultaneous_lower_positive": True, "all_three_fixed_fits_positive": True}
    gate = {"cut": flags, "retention": flags, "passes": True, "positive_retention_minus_all_cut": True}
    receipt = {"study": reserve.NOMINEE_STUDY, "decision": "one_band_nominated", "nominee": "9-16",
               "eligible_bands": ["9-16"], "sources_paired": 48, "fixed_seeds": reserve.SEEDS,
               "protocol_sha256": reserve.NOMINEE_PROTOCOL_PIN, "public_held_gate_sha256": reserve.NOMINEE_HELD_PIN,
               "audit": {"held_worlds_used_in_selection": False}, "bands": {"9-16": {"gate": gate}}}
    path = root / "nominee.safe.json"
    pin = frozen.write(path, receipt)
    assert reserve.admit_nominee(path, pin) == "9-16"
    reject(lambda: reserve.admit_nominee(path, "0" * 64), "commitment mismatch")
    path = root / "stopped.safe.json"
    pin = frozen.write(path, receipt | {"decision": "no_band_passed", "nominee": None, "eligible_bands": []})
    reject(lambda: reserve.admit_nominee(path, pin), "positive development nominee")
    path = root / "weak.safe.json"
    gate["retention"] = flags | {"simultaneous_lower_positive": False}
    pin = frozen.write(path, receipt)
    reject(lambda: reserve.admit_nominee(path, pin), "failed its registered gate")


def fixture_capsules(root, rows):
    # A second table in a reserved component must also block its future renamed component.
    following = ("test", "zz_alias_for_fixture")
    rows[3]["members"].append(following)
    assert following in reserve.reserved_members(rows, rank, 123)
    scope = {"study": reserve.STUDY, "prior_capacity_sha256": reserve.CAPACITY_PIN}
    summary = scope | {"reserved_inspected_components": 123, "old_pool_components": 2412,
                       "old_pool_untouched_components": 2289, "prior_qualified_components_covered": 48,
                       "reserved_test_tables": 124}
    prior_coverage = reserve.reserved_members(rows, rank, 123)
    for label, capsule, error in (
        ("valid", rows, None), ("count", rows[:-1], "prefix count changed"),
        ("order", [rows[1], rows[0], *rows[2:]], "prefix ordering changed"),
    ):
        bundle = root / label
        bundle.mkdir(mode=0o700)
        capsule_pin = frozen.write(bundle / reserve.CAPSULE, scope | {"rows": capsule})
        manifest_pin = frozen.write(bundle / reserve.MANIFEST, summary | {"capsule_sha256": capsule_pin})
        if error is not None:
            reject(lambda: reserve.load_reserved_members(bundle, manifest_pin), error)
            continue
        assert reserve.load_reserved_members(bundle, manifest_pin) == prior_coverage
        reject(lambda: reserve.load_reserved_members(bundle, "0" * 64), "commitment mismatch")
        with (bundle / reserve.CAPSULE).open("ab") as content:
            content.write(b" ")
        reject(lambda: reserve.load_reserved_members(bundle, manifest_pin), "commitment mismatch")


def check():
    families = {key: [key] for key in (("test", f"fixture_{index:03d}") for index in range(155))}
    rows = reserve.original_prefix(families, rank, pool_count=155, prefix_count=123)
    reject(lambda: reserve.original_prefix(families, rank, pool_count=156, prefix_count=123), "population changed")
    reject(lambda: reserve.original_prefix(families, lambda _: "same", pool_count=155, prefix_count=123), "rank is ambiguous")
    # This published aggregate is the sole real input. No source rows or scored receipt are opened.
    receipt = release.admit_capacity(Path(__file__).with_name("capacity.safe.json"))
    reserve.check_counts(receipt)
    drifted = deepcopy(receipt)
    drifted["selected_search_counts"]["unreserved_test_components_inspected"] -= 1
    reject(lambda: reserve.check_counts(drifted), "prefix counts changed")
    with TemporaryDirectory(prefix="kam-wikisql-generated-prefix-") as temporary:
        root = Path(temporary)
        changed = root / "capacity.safe.json"
        assert frozen.write(changed, drifted) != reserve.CAPACITY_PIN
        reject(lambda: release.admit_capacity(changed), "Commitment mismatch")
        coverage(root, families, rows)
        fixture_nominees(root)
        fixture_capsules(root, rows)
    print("WikiSQL held-prefix coverage, nominee, order, count and pin fixtures passed")


if __name__ == "__main__":
    check()
