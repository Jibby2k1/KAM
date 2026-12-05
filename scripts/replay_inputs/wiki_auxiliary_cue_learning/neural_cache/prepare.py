"""Pin exact source panels and build private prefix-only cache replay arrays."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ordinary import features, fixture, select_publisher
from qualify import blob_hash


def prepare(tape, ordinary, out):
    fixture()
    tape_bytes = (tape / "tape.safe.json").read_bytes()
    desc = json.loads(tape_bytes)
    cache_receipt = json.loads((ordinary / "ordinary-cache.safe.json").read_text())
    assert cache_receipt["gate"] and cache_receipt["source"]["tape_sha256"] == blob_hash(tape_bytes)
    fresh = ordinary / "ordinary-private.npz"
    assert cache_receipt["source"]["wire_sha256"] == blob_hash(fresh.read_bytes())
    with np.load(fresh, allow_pickle=False) as raw:
        new = {k: raw[k] for k in ("rows", "groups")}
    parts = {x: dict(zip(("rows", "groups"), select_publisher(tape, desc, x), strict=True))
             for x in ("validation", "test")}
    parts["fresh"] = new
    meta = {}
    for name, row in parts.items():
        x, g = row["rows"], row["groups"]
        p, control, f, al = features(x)
        if name != "validation":
            baseline = cache_receipt["roles"]["fresh" if name == "fresh" else "publisher"]
            _, rev = np.unique(g, return_inverse=True)
            assert len(rev) * p.shape[1] == baseline["all"]["targets"]
            np.testing.assert_array_equal(np.bincount(rev) * p.shape[1], baseline["all"]["targets_per_article"])
            assert int(np.count_nonzero(f)) == baseline["cache_active"]["targets"]
            assert int(np.count_nonzero(p)) == baseline["cache_can_supply"]["targets"]
        path = out / f"{name}-private.npz"
        np.savez_compressed(path, rows=x, groups=g, p=p, control=control, cells=f, alpha=al)
        meta[name] = {"sha256": blob_hash(path.read_bytes()), "targets": p.size, "articles": len(np.unique(g))}
    receipt = {"tape_sha256": blob_hash(tape_bytes), "ordinary_cache_sha256": blob_hash((ordinary / "ordinary-cache.safe.json").read_bytes()),
               "sources": meta, "count_weights": [0.] + [cache_receipt["fit"]["cells"][str(k)]["weight"] for k in range(1, 25)]}
    (out / "panels.safe.json").write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("tape", "ordinary", "out"):
        p.add_argument(key, type=Path)
    prepare(**vars(p.parse_args()))
