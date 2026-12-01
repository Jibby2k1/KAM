"""Count exact table and article split crossings in the pinned TabFact release."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha1, sha256
import json
from pathlib import Path
from unicodedata import normalize
from urllib.parse import unquote, urlsplit


RELEASE = "2ab782ba42b5808076ac91fec846473aa5315a79"
METADATA_BLOBS = {
    "train_id.json": "ce7e310c0b3be136aae56718a993df31776fc85e",
    "val_id.json": "3320ea74bf9e078ec8125ca6fc973673a4f8a631",
    "test_id.json": "4b07ec053e54647ffb4cc7795e51911c12089e5f",
    "small_test_id.json": "054349c31ee2998d733d759b390a720b5ab9188b",
    "table_to_page.json": "b365bc8c2d8436bd13e66cc19820476262d07b45",
}


def source(metadata, name):
    raw = (metadata / name).read_bytes()
    git_blob = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if git_blob != METADATA_BLOBS[name]:
        raise ValueError(f"Unexpected Git blob for {name}")
    return json.loads(raw), {"sha256": sha256(raw).hexdigest(), "git_blob": git_blob, "bytes": len(raw)}


def article_key(info):
    if not isinstance(info, list) or len(info) != 2 or not all(isinstance(x, str) and x for x in info):
        raise ValueError("Malformed publisher table-to-page item")
    url = urlsplit(info[1])
    if (url.scheme != "https" or url.netloc != "en.wikipedia.org" or not url.path.startswith("/wiki/")
            or url.query or url.fragment):
        raise ValueError("Unexpected article URL geometry")
    title = unquote(url.path.removeprefix("/wiki/"), errors="strict")
    key = " ".join(normalize("NFC", title).replace("_", " ").split())
    if not key:
        raise ValueError("Empty canonical article key")
    return key


def split_ids(name, rows):
    if not isinstance(rows, list) or any(not isinstance(row, str) or not row for row in rows):
        raise ValueError(f"Malformed ID list in {name}")
    if len(rows) != len(set(rows)):
        raise ValueError(f"Duplicate table ID in {name}")
    return set(rows)


def audit(metadata, protocol):
    values, receipts = {}, {}
    for name in METADATA_BLOBS:
        values[name], receipts[name] = source(metadata, name)
    splits = {name: split_ids(name, values[f"{name}_id.json"]) for name in ("train", "val", "test", "small_test")}
    all_keys = {table: article_key(info) for table, info in values["table_to_page.json"].items()}
    split_keys = {split: {t: all_keys[t] for t in tables if t in all_keys} for split, tables in splits.items()}
    small = splits["small_test"]
    small_keys = split_keys["small_test"]
    known_articles = set(small_keys.values())
    crossings = {}
    for split in ("train", "val"):
        overlap = known_articles & set(split_keys[split].values())
        crossings[split] = {
            "same_table_ids": len(small & splits[split]),
            "known_article_keys": len(overlap),
            "small_test_tables_on_overlapping_articles": sum(key in overlap for key in small_keys.values()),
        }
    sizes = Counter(Counter(small_keys.values()).values())
    known_missing = {name: len(rows) - len(split_keys[name]) for name, rows in splits.items()}
    all_inside = small <= splits["test"]
    row_floor = len(known_articles) >= 250
    pass_gate = all_inside and row_floor and not any(known_missing.values()) and not any(
        entry["same_table_ids"] or entry["known_article_keys"] for entry in crossings.values()
    )
    return {
        "author_release": RELEASE,
        "protocol_sha256": sha256(protocol.read_bytes()).hexdigest(),
        "publisher_metadata": receipts,
        "author_split_table_counts": {name: len(tables) for name, tables in splits.items()},
        "missing_article_keys": known_missing,
        "small_is_subset_of_test": all_inside,
        "known_small_article_keys": len(known_articles),
        "known_small_article_component_sizes": dict(sorted(sizes.items())),
        "small_articles_clear_precontent_floor": row_floor,
        "confirmed_cross_split_overlap": crossings,
        "body_or_label_rows_opened": False,
        "metadata_gate_passed": pass_gate,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.metadata, args.protocol)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
