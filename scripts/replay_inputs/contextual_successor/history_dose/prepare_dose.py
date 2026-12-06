"""Materialize position-preserving historical context edits and their receipt."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PANELS = ("minutes2023", "darwin", "mill")
DOSES = (2, 4, 6, 12, 24)
ARMS = ("full", *(f"key{k}" for k in DOSES), "query6", "both6", "foreign", "within")
DONORS = {"minutes2023": ("vanloon", "washington"), "darwin": ("england",), "mill": ("england",)}
WIDTH = 32
KEEP = 6


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, digest):
    if sha(path) != digest:
        raise ValueError(f"changed input {path.name}")
    with np.load(path) as data:
        return dict(data)


def shortened(prefixes, keep):
    altered = prefixes.copy()
    altered[:, :-keep] = -1
    return altered


def layout(fresh, donor, rng):
    tokens = fresh["window"]
    data = {"query": tokens[fresh["query"]], "old": tokens[fresh["keys"]],
            "within": tokens[fresh["sham"]]}
    for k in DOSES:
        data[f"old{k}"] = shortened(data["old"], k)
    data["query6"] = shortened(data["query"], KEEP)
    data["foreign"] = data["old"].copy()
    complete = data["old"][:, 0] >= 0
    offsets = rng.integers(0, len(donor), size=complete.sum())
    data["foreign"][complete, :-KEEP] = donor[offsets, :-KEEP]
    np.testing.assert_array_equal(data["foreign"][:, -KEEP:], data["old"][:, -KEEP:])
    np.testing.assert_array_equal(data["foreign"][~complete],data["old"][~complete])
    np.testing.assert_array_equal(data["within"][:, -KEEP:], data["old"][:, -KEEP:])
    sizes = [len(v) for v in data.values()]
    tokens, inv = np.unique(np.concatenate(list(data.values())),axis=0,return_inverse=True)
    indices = dict(zip(data, np.split(inv, np.cumsum(sizes)[:-1])))
    q = indices["query"]
    q6 = indices["query6"]
    k = indices["old"]
    k6 = indices["old6"]
    qid = {"full": q, **{f"key{x}": q for x in DOSES}, "query6": q6, "both6": q6,
           "foreign": q, "within": q}
    kid = {"full": k, **{f"key{x}": indices[f"old{x}"] for x in DOSES},
           "query6": k, "both6": k6, "foreign": indices["foreign"], "within": indices["within"]}
    assert tuple(qid)==tuple(kid)==ARMS
    touches = np.any(data["foreign"] != data["old"], axis=1)
    return dict(tokens=tokens, q=np.stack(list(qid.values())), k=np.stack(list(kid.values())),
                mask=fresh["candidate"], row=fresh["row"], step=fresh["step"],
                touches=touches, names=np.asarray(ARMS))


def prepare(parent, out):
    fresh = parent/"fresh"
    manifest = json.loads((fresh/"landmark-receipt.json").read_text())
    prior = json.loads((parent/"landmark-receipt.json").read_text())
    lock = json.loads((out/"LOCK.json").read_text())
    assert lock["protocol"]==sha(out/"PROTOCOL.md") and lock["prepare"]==sha(Path(__file__))
    assert lock["prior_landmarks"]==sha(parent/"landmark-receipt.json")
    assert lock["fresh_landmarks"]==sha(fresh/"landmark-receipt.json")
    report = {"protocol":lock["protocol"],"lock":sha(out/"LOCK.json"),"domains":{}}
    for i,name in enumerate(PANELS):
        item = read(fresh/f"landmarks-{name}.npz",manifest["domains"][name]["sha256"])
        available = []
        for d in DONORS[name]:
            other = read(parent/f"landmarks-{d}.npz",prior["domains"][d]["sha256"])
            rows = other["window"][np.unique(other["keys"])]
            available.append(rows[rows[:,0]>=0])
        donor = np.unique(np.concatenate(available),axis=0)
        payload = layout(item, donor, np.random.default_rng(284391+i))
        f = out/f"input-{name}.npz"
        np.savez_compressed(f,**payload)
        report["domains"][name]={"sha256":sha(f),"unique_prefixes":len(payload["tokens"]),
                                 "foreign_key_fraction_changed":float(payload["touches"].mean()),
                                 "donor_prefixes":len(donor),"source":manifest["domains"][name]["sha256"]}
    (out/"input-receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    prepare(a.parent,a.out)
