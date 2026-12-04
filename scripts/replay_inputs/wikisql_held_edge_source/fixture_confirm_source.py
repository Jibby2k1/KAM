"""Check the 48-row confirmation handoff and whole-family reservation on invented data."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import confirm_source as confirmation

frozen = confirmation.frozen
prefix = confirmation.prefix
release = confirmation.release
PROTOCOL = confirmation.CONFIRMATION_PROTOCOL_PIN
PREFIX = "a" * 64
PINS = {"protocol_sha256": PROTOCOL, "prefix_manifest_sha256": PREFIX}


def reject(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("invalid generated confirmation was accepted")


def closure_check():
    tables = [("test", f"fixture_{i:02d}") for i in range(10)]
    closure = frozen.w.Components(tables)
    for key, name in ((tables[0], "page"), (tables[1], "page"), (tables[1], "bank"), (tables[2], "bank")):
        closure.connect(("generated", name), key)
    families = {}
    for key in tables:
        families.setdefault(closure.root(key), []).append(key)
    order = lambda key: frozen.ordering("family", key)
    ranked = sorted(families, key=order)
    count = ranked.index(tables[0]) + 1
    members = frozenset(key for root in ranked[:count] for key in families[root])
    with patch.object(prefix, "ORIGINAL_POOL", len(families)), patch.object(prefix, "PREFIX_COUNT", count):
        remaining = confirmation.remove_reserved(families, members)
        assert set(remaining) == set(ranked[count:])
        assert set(tables[:3]) <= members
        reject(lambda: confirmation.remove_reserved(families, members - {tables[1]}), "reconstructed original")


def fixture_sheets():
    rows = [{"id": f"{index:064x}"} for index in range(1, confirmation.CASES + 1)]
    wire, geometry, orientation = [], [], []
    for row in rows:
        worlds = []
        for i in range(3):
            words = [128000] + [3 + i] * 78
            worlds.append([words + [26], words + [27]])
        wire.append(row | {"presentations": worlds})
        geometry.append(row | {"width": 80, "question_start": 30, "preoption": 49, "receiver": 50,
                               "evidence": [2, 5], "background": [20, 25]})
        orientation.append(row | {
            "family": sha256(("family" + row["id"]).encode()).hexdigest(),
            "worlds": [{"role": role, "expected": order}
                       for role, order in (("sham", [0, 1]), ("changed", [1, 0]), ("factual", [0, 1]))],
        })
    return tuple({"study": release.STUDY, "rows": sheet} for sheet in (wire, geometry, orientation))


def fixture_receipt():
    return confirmation.lineage(PROTOCOL, PREFIX) | {
        "status": "source-capacity-pass", "model_evaluated": False, "source_only": True,
        "qualified_independent_components": 48, "required_independent_components": 48,
        "prior_prefix_excluded_components": 123, "selected_reserved_family_overlap": 0,
    }


def check_handoff(root):
    sheets = fixture_sheets()
    manifest_pin, qualification_pin = confirmation.release_confirmation(root, sheets, fixture_receipt(), **PINS)
    bundle = root / "handoff"
    manifest = confirmation.admit_handoff(bundle, manifest_pin, **PINS)
    assert manifest["source_qualification_sha256"] == qualification_pin
    assert manifest["cases"] == 48
    assert set(manifest["files_sha256"]) == {confirmation.WORKER_WIRE, confirmation.WORKER_GEOMETRY,
                                             confirmation.OWNER_ORIENTATION}
    cases = confirmation.load_worker(bundle, manifest_pin, **PINS)
    assert len(cases) == 48 and set(cases[0]) == {"id", "width", "evidence", "background", "preoption", "receiver", "worlds"}
    ids = [row["id"] for row in cases]
    assert confirmation.load_owner(bundle, manifest_pin, ids, **PINS) == sheets[-1]["rows"]
    reject(lambda: confirmation.load_owner(bundle, manifest_pin, ids[::-1], **PINS), "invalid owner orientation")
    reject(lambda: confirmation.load_worker(bundle, "0" * 64, **PINS), "commitment mismatch")
    reject(lambda: confirmation.load_worker(bundle, manifest_pin, **(PINS | {"prefix_manifest_sha256": "f" * 64})),
           "unexpected confirmation handoff lineage")
    reject(lambda: confirmation.load_worker(bundle, manifest_pin, **(PINS | {"protocol_sha256": "f" * 64})),
           "frozen confirmation protocol")

    (bundle / "owner").rename(root / "separate-owner")
    assert confirmation.load_worker(bundle, manifest_pin, **PINS) == cases
    geometry_path = bundle / "worker" / confirmation.WORKER_GEOMETRY
    with geometry_path.open("ab") as stream:
        stream.write(b" ")
    reject(lambda: confirmation.load_worker(bundle, manifest_pin, **PINS), "commitment mismatch")
    failed = root / "failed"
    failed.mkdir(mode=0o700)
    corrupt = fixture_receipt() | {"selected_reserved_family_overlap": 1}
    reject(lambda: confirmation.release_confirmation(failed, sheets, corrupt, **PINS), "qualification did not pass")
    assert not any(failed.iterdir())
    corrupt = deepcopy(sheets)
    corrupt[2]["rows"][0]["worlds"][0]["expected"] = [1, 1]
    reject(lambda: confirmation.release_confirmation(failed, corrupt, fixture_receipt(), **PINS), "do not mirror")
    assert not any(failed.iterdir())
    with (bundle / confirmation.QUALIFICATION).open("ab") as stream:
        stream.write(b" ")
    reject(lambda: confirmation.admit_handoff(bundle, manifest_pin, **PINS), "commitment mismatch")


def check():
    closure_check()
    previous = bytes(range(32))
    independent = bytes(reversed(range(32)))
    past_pin = sha256(previous).hexdigest()
    reject(lambda: confirmation.owner_keys(previous, past_pin), "fresh independent")
    reject(lambda: confirmation.owner_keys(b"short", past_pin), "fresh independent")
    order, handles, digest = confirmation.owner_keys(independent, past_pin)
    assert len(order) == len(handles) == 32 and len({previous, independent, order, handles}) == 4
    assert digest == sha256(independent).hexdigest() and digest != past_pin
    assert frozen.file_sha(
        frozen.EDGE.parent / "wikisql_held_band_confirmation" / "CONFIRMATION_PROTOCOL.md") == PROTOCOL
    with TemporaryDirectory(prefix="kam-wikisql-generated-confirmation-") as temporary:
        root = Path(temporary)
        check_handoff(root)
    print("Validated generated 48-case confirmation, transitive exclusions, role isolation, and hash/overlap stops.")


if __name__ == "__main__":
    check()
