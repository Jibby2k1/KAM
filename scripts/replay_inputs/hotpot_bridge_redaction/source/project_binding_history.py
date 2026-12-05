"""Project exact cached binding and latent HotpotQA inputs into private history keys."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import cohort
from compile_source import ROLE_KEYS
from issue import digest
from native_contract import owner_dir, read_json, require, write_once

ROLE = "later_binding_and_native_latent"
PINS = {
    "binding": "b3ccd15f43716a1be267313192628c8f365aed96463e4e39a22d731cdea2b309",
    "language": "4289e11f7bfe182e06f930f3efb3ffd4df4e76c046f647b968886714c5f3599e",
    "layout": "9e067a7edc5ad4ae16512c39aea17885f86105bfe487407b3949587bcb59143a",
    "latent": "6a129a75d29553df6c6812e945aa8e1ac6aa7fcd29102eda3c33f91e8e56c64c",
}
SHAPES = {"train": 768, "validation": 160, "test": 102, "hotpot-unseen-train": 512}


def text(value):
    require(type(value) is str and bool(value.strip()), "empty cached input word sequence")
    return value


def cached_question(keys, identifier, question):
    keys.update(cohort.keys_for(text(identifier), text(question), ()))
    return identifier


def cached_body(keys, title, display, delimiter_title):
    require(type(display) is str and display.startswith(delimiter_title+". "),
            "cached displayed source does not match its archived title boundary")
    start = len(delimiter_title)+2
    keys.update(cohort.token("title", value) for value in cohort.titles(text(title)))
    keys.add(cohort.token("body", cohort.words(text(display[start:]))))
    keys.add(cohort.token("display", cohort.words(display)))


def append_controlled(keys, groups, view_cells=None):
    ids, views = set(), 0
    for row in groups:
        require(len(row["keys"]) == 2, "controlled group changed its two source passages")
        for key in row["keys"]:
            ids.add(cached_question(keys, key["id"], key["question"]))
            cached_body(keys, key["title"], key["passage"], key["name"])
        surfaces = (row["views"],) if view_cells is None else tuple(row["surface"][cell] for cell in view_cells)
        for entries in surfaces:
            require(len(entries) == 4, "controlled view group lost one crossed condition")
            for view in entries:
                keys.update(cohort.keys_for(None, text(view["query"]), ()))
                views += 1
    return ids, views


def project(args):
    owner_dir(args.out)
    keys, all_ids, manifest = set(), set(), {}
    for name, pin in PINS.items():
        filename = {"binding": "binding-manifest.json", "language": "language-manifest.json",
                    "layout": "prompt-layout-manifest.json", "latent": "native-latent-route-manifest.json"}[name]
        manifest[name] = read_json(args.manifests/filename, pin)
    audit, artifact_pins = {}, set(PINS.values())
    for name, expected in SHAPES.items():
        pin = manifest["binding"]["panel_sha256"][name]
        group = read_json(args.binding/f"{name}.json", pin)
        require(len(group) == expected and len({row["id"] for row in group}) == expected,
                "native binding source cardinality changed")
        artifact_pins.add(pin)
        ids, views = append_controlled(keys, group)
        audit[name] = {"groups": len(group), "publisher_ids": len(ids), "views": views}
        all_ids.update(ids)
    for name, path in (("language", args.language), ("layout", args.layout)):
        panel = manifest[name]["panels"]["hotpot"]
        pin = panel["fixture_sha256"]
        group = read_json(path, pin)
        require([row["id"] for row in group] == panel["group_ids"], "rendered binding group IDs differ from authority")
        ids, views = append_controlled(keys, group, manifest[name]["conditions"])
        audit[name] = {"groups": len(group), "publisher_ids": len(ids), "views": views}
        all_ids.update(ids)
        artifact_pins.add(pin)
    panel = manifest["latent"]["panels"]["hotpot"]
    group = read_json(args.latent, panel["input_sha256"])
    require([row["id"] for row in group] == panel["group_ids"], "native latent groups differ from authority")
    ids, counts = set(), Counter()
    for block in group:
        for item in block["questions"]:
            ids.add(cached_question(keys, item["id"], item["question"]))
            for role in ("early_candidates", "end_candidates"):
                values = item[role]
                require(len(values) == 2, "native latent question lost a candidate")
                for passage in values:
                    keys.add(cohort.token("display", cohort.words(text(passage))))
                counts[role] += len(values)
    require(ids == set(panel["question_ids"]), "native latent source IDs differ from authority")
    artifact_pins.add(panel["input_sha256"])
    all_ids.update(ids)
    audit["latent"] = {"groups": len(group), "publisher_ids": len(ids), "displayed_candidates_by_stage": dict(counts)}
    result = {"study": ROLE_KEYS, "role": ROLE, "source_authority_sha256": sorted(artifact_pins), "keys": sorted(keys)}
    safe = {"study": "kam-hotpot-binding-history-projection-audit-v1", "status": "partial_projection",
            "verified_panel_counts": audit, "distinct_publisher_ids": len(all_ids), "exact_keys": len(keys),
            "private_projection_sha256": digest(result), "publisher_article_join_performed": False}
    write_once(args.out/"binding-history.private.json", result)
    write_once(args.out/"binding-history.safe.json", safe)
    return digest(safe)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for option in ("manifests", "binding", "language", "layout", "latent", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    try:
        print(project(parser.parse_args()), flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as error:
        raise SystemExit(f"HotpotQA historical projection stopped ({type(error).__name__}).") from None
