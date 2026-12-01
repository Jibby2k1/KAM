"""Join named prior PG-19 source manifests and a cached publisher object catalog.

This command resolves paths using only names and published sizes. It reads no book
bodies, model artifacts, scoring outputs, or benchmark answer fields.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


MANIFESTS = {
    "sparse_fit": "kam-sparse-adaptation-nov28/outcomes/sparse-train-manifest.json",
    "long_sparse": "kam-long-sparse-nov28/manifest.json",
    "attention_transfer": "kam-attention-transfer-nov28/outcomes/transfer-manifest.json",
    "live_factorial": "kam-live-token-factorial-nov28/eval/input-manifest.json",
    "live_scale": "kam-day-nov30/selector-scale/pg19/scale-input-lock.json",
    "route_distill": "kam-route-distill-nov28/outcomes/routing-input-manifest.json",
}
SOURCE = {
    "fit": ("kam-sparse-adaptation-nov28/training-books.json", "objects"),
    "development": ("kam-route-distill-nov28/pg19-validation.json", "items"),
    "held": ("kam-omitted-summary-nov28/pg19-test-index.json", "items"),
}
CACHE_DIR = (
    "kam-sparse-adaptation-nov28/pg19", "kam-route-distill-nov28/pg19",
    "kam-day-nov30/selector-scale/pg19", "kam-long-sparse-nov28/pg19",
    "kam-omitted-summary-nov28", "kam-attention-transfer-nov28/pg19",
    "kam-live-token-factorial-nov28/eval/pg19",
)


def reserve(archive):
    windows = defaultdict(list)
    pins, counts = {}, {}
    functions = {
      "sparse_fit": lambda v: [(x["id"], x.get("source_sha256"), s, v["width"] + 1)
                               for x in v["books"] for s in x["starts"]],
      "long_sparse": lambda v: [(x["id"], x.get("source_sha256"), i*(v["context"]+1), v["context"]+1)
                                 for x in v["pg19"] for i in x["blocks"]],
      "attention_transfer": lambda v: [(x["id"], x.get("source_sha256"), x["start"], 8193)
                                        for x in v["pg19"]],
      "live_factorial": lambda v: [(x["id"], x.get("sha256"), i*513, 513)
                                    for x in v["pg19"] for i in x["blocks"]],
      "live_scale": lambda v: [(x["id"], None, s, count + 1)
                                for p, panel in v["partitions"].items()
                                for count in [v["train_context"] if p == "train" else v["score_context"]]
                                for x in panel["books"] for s in x["starts"]],
      "route_distill": lambda v: [(x["id"], x.get("source_sha256"), i*v["context"], v["context"])
                                    for cells in v["groups"].values() for x in cells for i in x["blocks"]],
    }
    for study, path in MANIFESTS.items():
        f = archive / path
        pin = sha(f)
        intervals = functions[study](read(f))
        keys = {row[0] for row in intervals}
        pins[study] = pin
        counts[study] = {"books": len(keys), "intervals": len(intervals)}
        for book, raw, start, span in intervals:
            assert start >= 0 and span > 0
            windows[str(book)].append({"study": study, "span": [start, start+span], "raw_sha256": raw})
    return windows, pins, counts


def candidates(root):
    priority = {}
    for n, parent in enumerate(CACHE_DIR):
        for f in (root / parent).glob("**/*.txt"):
            if f.is_file():
                priority.setdefault(f.name, []).append((n, f))
    return priority


def make(args):
    windows, pins, counts = reserve(args.archive)
    possible = candidates(args.archive)
    catalog = {}
    metadata = {}
    for role, (name, field) in SOURCE.items():
        f = args.archive / name
        items = read(f)[field]
        metadata[role] = sha(f)
        catalog[role] = []
        for item in items:
            key = item["name"]
            matching = sorted((i, str(p.relative_to(args.archive))) for i,p in possible[Path(key).name]
                              if p.stat().st_size == int(item["size"]))
            assert matching
            _, local = matching[0]
            catalog[role].append({"object_name": key, "local_path": local,
                                 "publisher_uri": f"https://storage.googleapis.com/deepmind-gutenberg/{key}",
                                 "publisher_size_bytes": int(item["size"]), "publisher_md5_b64": item["md5Hash"],
                                 "prior": windows.get(Path(key).stem, [])})
    private = {"author_indexes_sha256": metadata, "prior_span_manifest_sha256": pins, "catalog": catalog}
    count = {"source_shape": {k: len(v) for k,v in catalog.items()}, "reserved_span_sources": counts,
             "publisher_index_sha256": metadata, "prior_span_manifest_sha256": pins,
             "score_files_read": 0, "publisher_book_bodies_read": 0, "raw_identifiers_exported": 0,
             "metadata_scope": "publisher index and six known source-window manifests"}
    for path, value in ((args.catalog, private), (args.receipt, count)):
        with path.open("x") as f:
            json.dump(value, f, sort_keys=True, indent=2)
            f.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("archive", "catalog", "receipt"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    make(parser.parse_args())
