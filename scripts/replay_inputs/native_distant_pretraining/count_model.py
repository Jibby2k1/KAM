"""Validation-selected short byte count predictor on the exact same source."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

MAX_ORDER = 5
STRENGTH = 16.0


def code_tape(rows):
    prev = rows[:, 1:].astype(np.uint64)
    yield prev
    for order in range(1, MAX_ORDER+1):
        suffix = prev if order == 1 else prev[:, 1:]
        older = rows[:, :rows.shape[1]-order].astype(np.uint64)
        prev = (older << (8*order)) | suffix
        yield prev


def count_model(rows):
    tapes = code_tape(rows)
    unconditional = np.bincount(next(tapes).astype(np.int32).ravel(), minlength=256).astype(float) + .5
    base = unconditional / unconditional.sum()
    tables = []
    for codes in tapes:
        keys, counts = np.unique(codes, return_counts=True)
        contexts, starts = np.unique(keys >> 8, return_index=True)
        totals = np.add.reduceat(counts, starts)
        tables.append((keys, counts, contexts, totals))
    return base, tables


def lookup(keys, counts, wanted):
    found = keys.searchsorted(wanted.ravel()).reshape(wanted.shape)
    safe = np.minimum(found, len(keys)-1)
    return np.where((found < len(keys)) & (keys[safe] == wanted), counts[safe], 0)


def likelihood(params, rows):
    base, tables = params
    codes = code_tape(rows)
    prob = base[next(codes)]
    yield -np.log(prob)
    for o, (table, counts, contexts, totals) in enumerate(tables, 1):
        code = next(codes)
        hits = lookup(table, counts, code)
        support = lookup(contexts, totals, code >> 8)
        value = prob[:, o-1:]
        assert (hits <= support).all()
        value[:] = (hits + STRENGTH * value) / (support + STRENGTH)
        yield -np.log(prob)


def data(tape, role, manifest):
    path = tape/f"{role}-bytes.npy"
    assert sha256(path.read_bytes()).hexdigest() == manifest[role]["byte_array_sha256"]
    return np.load(path, allow_pickle=False)


def main(tape, cues, out):
    receipt = (tape/"tape.safe.json").read_bytes()
    manifest = json.loads(receipt)
    cue_seal = json.loads((cues/"cue.safe.json").read_text())
    assert sha256(receipt).hexdigest() == cue_seal["tape_sha256"]
    fitted = count_model(data(tape,"train",manifest))
    validation = [float(v.mean()) for v in likelihood(fitted,data(tape,"validation",manifest))]
    selected = int(np.argmin(validation))
    fitted = fitted[0],fitted[1][:selected]
    test = float(list(likelihood(fitted,data(tape,"test",manifest)))[-1].mean())
    report = {"tape_sha256":sha256(receipt).hexdigest(),"smoothing_strength":STRENGTH,
              "validation_nll_by_order":validation,"selected_order":selected,"test_nll":test}
    for role in ("validation","test"):
        file = cues/f"{role}.npz"
        assert sha256(file.read_bytes()).hexdigest() == cue_seal["roles"][role]["wire_sha256"]
        with np.load(file,allow_pickle=False) as wire:
            mask = np.arange(128)[None,:] >= 128-wire["lengths"][:,None]
            scored = [list(likelihood(fitted,wire[name]))[-1][mask] for name in ("clean","cue","sham")]
            assert np.array_equal(scored[0],scored[1]) and np.array_equal(scored[0],scored[2])
            if mask.any():
                report[f"{role}_cue_nll_per_byte"] = float(scored[0].mean())
    out.write_text(json.dumps(report,sort_keys=True,allow_nan=False)+"\n")


def fixture():
    x = np.tile(np.array([0,1,2,3,4,5,6,7,8],dtype=np.uint8),(64,1))
    params = count_model(x)
    vals = [m for m in likelihood(params,x)]
    assert len(vals)==MAX_ORDER+1 and all(v.shape==(64,8) and np.isfinite(v).all() for v in vals)
    assert vals[1].mean() < vals[0].mean()
    assert list(code_tape(x))[2][0,0]==(0<<16|1<<8|2)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path,nargs="?")
    p.add_argument("cues",type=Path,nargs="?")
    p.add_argument("out",type=Path,nargs="?")
    a=p.parse_args()
    fixture()
    if a.tape is not None:
        main(a.tape,a.cues,a.out)
