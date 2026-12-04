"""Generated source graph, dual blind layouts, and owner-separation fixture."""

from copy import deepcopy
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import census_maven as census
from fixture_census_maven import deny, example, jsonl
import seal_maven_panel as sealer


def created_source():
    hard = example("private-invented-hard", "Hard example", labels=("Réna", "Iñigo"), body=(
        "Before dawn Réna rehearsed. Iñigo said the panel awarded the crystal vase. "
        "Around sunset Iñigo returned. Réna said they awarded another souvenir."
    ))
    other = example("private-invented-other", "Simple example", labels=("Dávid", "Véra"),
                    triggers=("granted", "granted"), body=(
        "Old manager granted Dávid a scenic parcel. Younger officials granted Véra a small plateau."
    ))
    excluded = example("private-invented-excluded", "Excluded sample",
                       labels=("Leah", "Nile"), triggers=("adopted", "adopted"), body=(
        "Authorities adopted Leah as registrar. The assembly adopted Nile as custodian."
    ))
    return [hard, other, excluded]


def opened_source(folder):
    raw = jsonl(created_source())
    path = folder / "tiny-train.jsonl"
    path.write_bytes(raw)
    path.chmod(0o600)
    history = {"title": {census.text_digest("excluded sample")}, "body": set(), "passage": set()}
    lock = {"train_bytes": len(raw), "train_sha256": census.digest(raw)}
    expected = census.run(path, lock, history, limit=3, allow_small_fixture=True)
    source = sealer.SourceObservation()
    observed = sealer.observed_census(Path(census.__file__), source)
    exact = observed.run(path, lock, history, limit=3, allow_small_fixture=True)
    assert expected == exact and exact["components"]["adverse"]["qualified_components"] == 2
    assert exact["components"]["adverse"]["hard_geometry_components"] == 1
    assert len(source.by_document) == 3 and len(source.qualified_roots) == 2
    return source


def inspect_views(wires, owner):
    by_view = {}
    for reviewer, wire in wires.items():
        assert set(wire) == {"study", "protocol_sha256", "rows"} and wire["study"] == sealer.WIRE_STUDY
        assert len(wire["rows"]) == 8
        for row in wire["rows"]:
            assert set(row) == {"request_id", "article", "anchor", "event_type", "role", "options"}
            assert row["request_id"] not in by_view
            by_view[row["request_id"]] = (reviewer, row)
        assert "private-invented-" not in json.dumps(wire)
    assert len(by_view) == 16 and owner["study"] == sealer.OWNER_STUDY
    assert sum(case["hard_geometry"] for case in owner["cases"]) == 1
    for case in owner["cases"]:
        seen = set()
        for view in case["views"]:
            reviewer, row = by_view[view["request_id"]]
            anchor = view["anchor_index"]
            assert view["reviewer"] == reviewer and case["anchors"][anchor] == row["anchor"]
            picked = row["options"][view["correct_option_index"]]
            assert picked == case["entities"][anchor]["surface"]
            begin, end = row["anchor"]
            raw = row["article"].encode()
            assert raw[begin:end].decode() in ("awarded", "granted")
            entity_start, entity_end = case["entities"][anchor]["mention_extents"][0]
            assert raw[entity_start:entity_end].decode() == picked
            assert sealer.digest(raw) == case["article_sha256"]
            seen.add((reviewer, anchor, view["mirror"], view["correct_option_index"]))
        assert len(seen) == 8
        for reviewer in sealer.REVIEWERS:
            for idx in (0, 1):
                local = [row[-1] for row in seen if row[0] == reviewer and row[1] == idx]
                assert set(local) == {0, 1}


def check():
    with TemporaryDirectory() as location:
        folder = Path(location)
        source = opened_source(folder)
        counts = {"hard": 1, "other": 1}
        chosen = sealer.select_families(source, counts, counts)
        deny(lambda: sealer.select_families(source, counts, {"hard": 2, "other": 1}), "populations changed")
        sha = {"protocol_sha256": sealer.PROTOCOL_PIN}
        key = b"\x9d" * 32
        payloads = sealer.make_payloads(chosen, key, sha)
        inspect_views(*payloads)
        assert payloads == sealer.make_payloads(chosen, key, sha)
        rotated_key = b"\x2e" * 32
        different, _ = sealer.make_payloads(chosen, rotated_key, sha)
        assert not {r["request_id"] for r in different["llama"]["rows"]} & {
            r["request_id"] for r in payloads[0]["llama"]["rows"]
        }
        files = ("reviewer-llama/wire.private.json", "reviewer-smol/wire.private.json", "scorer/key.private.json",
                 "manifest.safe.json")
        for out in (folder / "first", folder / "second"):
            sealer.publish_owner_outputs(out, *payloads, sha)
            assert all(stat.S_IMODE((out / name).stat().st_mode) == 0o600 for name in files)
        for name in files:
            assert (folder / "first" / name).read_bytes() == (folder / "second" / name).read_bytes()
        safe = json.loads((folder / "first/manifest.safe.json").read_bytes())
        assert safe["reviewer_views"] == {"llama": 8, "smol": 8}
        assert safe["mirror_unmarked_projection_exact"] is True
        assert "private-invented" not in json.dumps(safe)

        unicode_row = created_source()[0]
        changed = deepcopy(unicode_row)
        changed["document"] += " <<EVENT>>"
        doc = census.decode_document(changed, changed["id"], changed["title"])
        assert not sealer.marker_gate(doc.body.encode(), [0, 1], [2, 3])
        deny(lambda: sealer.observed_census(Path(census.__file__), source, "d" * 64), "bytes differ")


if __name__ == "__main__":
    check()
    print("Invented census replay, UTF-8 anchors, exact mirrored packets, and owner-only custody passed.")
