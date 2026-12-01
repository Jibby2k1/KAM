"""Build a private E160 token stage from manually approved, pinned publisher book assets.

The input catalog intentionally has no default path so this program cannot open older
experiment panels by accident. The output must be built by a designated source preparer.
"""
from argparse import ArgumentParser
from base64 import b64encode
from collections import Counter
from hashlib import file_digest, md5, sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parent
PG_SPLIT = {"fit": "train", "development": "validation", "held": "test"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def text_hash(body):
    text = unicodedata.normalize("NFKC", body.decode("utf-8", errors="replace")).casefold()
    return sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()


def domain_key(domain, *parts):
    return sha256(("\x1f".join([domain, *map(str, parts)])).encode()).hexdigest()


def safe_asset(root, relative):
    path = (root / relative).resolve(strict=True)
    assert path.is_file() and path.is_relative_to(root.resolve())
    return path


def catalog_part(catalog, role, root, tokenizer, width, count, domain):
    candidates = sorted(catalog[role], key=lambda row: (len({r["study"] for r in row["prior"]}),
                                                          domain_key(domain, "book", row["object_name"])))
    source_split = PG_SPLIT[role]
    cap = 3 if role == "fit" else 1
    assert len({r["object_name"] for r in candidates}) == len(candidates)
    book_rows = []
    for row in candidates:
        declared = row["object_name"]
        assert re.fullmatch(fr"{source_split}/[-_A-Za-z0-9]+\.txt", declared)
        assert row["publisher_uri"] == f"https://storage.googleapis.com/deepmind-gutenberg/{declared}"
        p = safe_asset(root, row["local_path"])
        body = p.read_bytes()
        assert len(body) == row["publisher_size_bytes"]
        assert b64encode(md5(body, usedforsecurity=False).digest()).decode() == row["publisher_md5_b64"]
        raw_sha256 = sha256(body).hexdigest()
        locked = {item["raw_sha256"] for item in row["prior"] if item["raw_sha256"] is not None}
        assert not locked or locked == {raw_sha256}
        normalized = text_hash(body)
        tokens = tokenizer.encode(body.decode("utf-8", errors="replace"), add_special_tokens=False,
                                  verbose=False)
        reserved = [entry["span"] for entry in row["prior"]]
        offsets = sorted((point for point in range(0, len(tokens) - width + 1, width)
                          if all(point + width <= lo or hi <= point for lo, hi in reserved)),
                         key=lambda point: domain_key(domain, "window", declared, point))
        windows = [(point, np.asarray(tokens[point:point + width], dtype="<u4")) for point in offsets[:cap]]
        if windows:
            book_rows.append((declared, raw_sha256, normalized, windows,
                              len({r["study"] for r in row["prior"]})))
    book_identities = {x[0]: x for x in book_rows}
    assert len(book_identities) == len(book_rows)
    if role != "fit":
        chosen = [(key, raw, norm, spans[0], reuse) for key, raw, norm, spans, reuse in book_rows[:count]]
    else:
        chosen = [(key, raw, norm, spans[i], reuse) for i in range(cap)
                  for key, raw, norm, spans, reuse in book_rows if len(spans) > i][:count]
    if len(chosen) != count:
        raise ValueError(f"{role}: only {len(chosen)}/{count} eligible after verified interval exclusions")
    return selected_rows(chosen, domain)


def selected_rows(chosen, domain):
    arr = np.stack([v[3][1] for v in chosen])
    origins = {row[0] for row in chosen}
    rawbook = {row[1] for row in chosen}
    normalized = {row[2] for row in chosen}
    assert len(origins) == len(rawbook) == len(normalized)
    sizes = Counter(str(row[0]) for row in chosen)
    book_count = len(origins)
    item_commitment = domain_key(domain, "roster", *(domain_key(domain, key, span[0], sha256(span[1]).hexdigest())
                                               for key, _, _, span, _ in chosen))
    reused = {row[0]: row[4] for row in chosen}
    return {"prior_book_study_count": dict(Counter(reused.values())), "array": arr, "objects": origins, "raw_book_hashes": rawbook, "normalized_book_hashes": normalized,
            "ordered_roster_sha256": item_commitment, "distinct_books": book_count,
            "max_windows_per_book": max(sizes.values())}


def start_positions(n, width, count, domain, label):
    all_starts = range(0, n - width + 1, width)
    picked = sorted(all_starts, key=lambda i: domain_key(domain, label, i))[:count]
    assert len(picked) == count
    return np.asarray(picked, dtype="<i8")


def anchor_arrays(model, spec):
    registered = read(ROOT / "anchors.json")["anchors"]
    pins = {value["registered_training"]["token_manifest_sha256"] for value in registered.values()}
    path = model / "token-manifest.json"
    assert len(pins) == 1 and sha(path) in pins
    meta = read(path)
    selected = {}
    for name in ("wiki-train", "code-train", "math-train", "wiki-test", "code-test"):
        file = model / f"{name}.u32"
        assert sha(file) == meta[name]["sha256"]
        values = np.memmap(file, dtype="<u4", mode="r")
        assert len(values) == meta[name]["tokens"]
        selected[name] = values
    return selected, sha(path)


def occupied_token_windows(sets, old):
    width = sets[0].shape[1]
    indexed = {}
    for name, sequence in old.items():
        indexed[name] = {int(v): np.flatnonzero(sequence[:len(sequence) - width + 1] == v)
                         for v in np.unique(np.concatenate([x[:, 0] for x in sets]))}
    collisions = 0
    for arr in sets:
        for row in arr:
            first = int(row[0])
            for name, sequence in old.items():
                off = indexed[name][first]
                off = off[(sequence[off + 1] == row[1]) & (sequence[off + 2] == row[2])]
                collisions += sum(np.array_equal(sequence[i:i + width], row) for i in off)
    return collisions


def serialize(dest, name, values):
    p = dest / f"{name}.npy"
    with p.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)
    p.chmod(0o600)
    return sha(p)


def stage(args):
    from transformers import AutoTokenizer

    spec = read(ROOT / "protocol.json")
    provenance = read(args.catalog)
    catalog = provenance["catalog"]
    assert set(catalog) == set(PG_SPLIT)
    width = spec["width"] + 1
    domain = spec["source_domain"]
    reg = read(ROOT / "anchors.json")["anchors"]
    historical = next(iter(reg.values()))["registered_training"]["model_fingerprints"]
    pins = {name: h for h, name in (line.split() for line in historical.splitlines())}
    for name in ("config.json", "tokenizer.json"):
        assert sha(args.tokenizer / name) == pins[name]
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    results = {role: catalog_part(catalog, role, args.assets, tok, width, spec["panels"][role], domain)
               for role in PG_SPLIT}
    assert results["fit"]["distinct_books"] >= spec["minimum_training_books"]
    for field in ("objects", "raw_book_hashes", "normalized_book_hashes"):
        all_rows = [v for r in results.values() for v in r[field]]
        assert len(set(all_rows)) == len(all_rows)
    sets = [value["array"] for value in results.values()]
    ids = [sha256(row).hexdigest() for bank in sets for row in bank]
    assert len(ids) == len(set(ids))
    args.fit.mkdir(mode=0o700)
    args.held.mkdir(mode=0o700)
    panel_pins = {}
    for role, item in results.items():
        folder = args.fit if role in ("fit", "development") else args.held
        panel_pins[role] = {k: item[k] for k in ("distinct_books", "max_windows_per_book", "ordered_roster_sha256", "prior_book_study_count")}
        panel_pins[role].update({"rows": len(item["array"]), "sha256": serialize(folder, role, item["array"])})
    manifest = {"protocol_sha256": sha(ROOT / "protocol.json"), "panels": panel_pins,
                "publisher_catalog_sha256": sha(args.catalog),
                "prior_span_manifest_sha256": provenance["prior_span_manifest_sha256"],
                "prior_verified_token_interval_overlaps": 0,
                "fit_development_held_books_pairwise_disjoint": True, "cross_split_exact_windows": 0,
                "cross_split_normalized_books": 0, "anchor_tape_audit_pending": True,
                "model_outputs_or_fits": 0, "natural_rows_exported_to_public": 0}
    for path in (args.held, args.fit):
        with (path / "source-preparation.json").open("x") as f:
            json.dump(manifest, f, sort_keys=True, indent=2)
            f.write("\n")


def audit_anchor(args):
    spec = read(ROOT / "protocol.json")
    path = args.fit / "source-preparation.json"
    seal = read(path)
    assert sha(path) == sha(args.held / "source-preparation.json")
    assert seal["protocol_sha256"] == sha(ROOT / "protocol.json") and seal["anchor_tape_audit_pending"]
    assert set(seal["panels"]) == set(PG_SPLIT)
    anchor, archive = anchor_arrays(args.model, spec)
    width = spec["width"] + 1
    bank = []
    for role, panel in seal["panels"].items():
        folder = args.held if role == "held" else args.fit
        file = folder / f"{role}.npy"
        assert sha(file) == panel["sha256"]
        values = np.load(file, allow_pickle=False)
        assert values.dtype == np.dtype("<u4") and values.shape == (spec["panels"][role], width)
        bank.append(values)
    retention = []
    for name in ("wiki-test", "code-test"):
        source = anchor[name]
        kept = start_positions(len(source), width, 16, spec["source_domain"], name)
        retention.extend(np.stack([source[i:i + width] for i in kept]))
    retained = np.stack(retention).astype("<u4")
    all_hashes = [sha256(row).hexdigest() for values in (*bank, retained) for row in values]
    assert len(all_hashes) == len(set(all_hashes))
    overlaps = occupied_token_windows([*bank, retained], {k: v for k, v in anchor.items() if k.endswith("-train")})
    assert overlaps == 0
    result = {"checked": True, "stage_source_preparation_sha256": sha(path),
              "anchor_token_manifest_sha256": archive, "anchor_tapes": 3,
              "observed_prepared_windows": sum(len(x) for x in bank), "retention_windows": len(retained),
              "source_window_overlap_with_anchor_fit": overlaps, "exact_cross_panel_window_collisions": 0}
    if args.check_only:
        print(json.dumps(result, sort_keys=True))
        return
    rows = serialize(args.held, "retention", retained)
    seal["panels"]["retention"] = {"rows": len(retained), "distinct_books": 0, "sha256": rows,
                                   "source": "fixed Wiki and code test token tapes, sixteen each"}
    seal.update({"anchor_tape_audit_pending": False, "anchor_token_manifest_sha256": archive,
                 "source_window_overlap_with_anchor_fit": overlaps,
                 "source_overlap_scope": "exact 513-token subwindow overlap against full pinned wiki/code/math train tapes"})
    for folder in (args.fit, args.held):
        with (folder / "data-seal.json").open("x") as file:
            json.dump(seal, file, sort_keys=True, indent=2)
            file.write("\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="phase", required=True)
    local = sub.add_parser("prepare-source")
    final = sub.add_parser("audit-anchor")
    for parser, keys in ((local, ("catalog", "assets", "tokenizer", "fit", "held")),
                         (final, ("model", "fit", "held"))):
        for arg in keys:
            parser.add_argument(f"--{arg}", type=Path, required=True)
    final.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    {"prepare-source": stage, "audit-anchor": audit_anchor}[args.phase](args)
