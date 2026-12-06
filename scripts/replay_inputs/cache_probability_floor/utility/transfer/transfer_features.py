"""Build only source-locked holdout features using the frozen count model."""
import argparse
from pathlib import Path

from features import save_features
from native_count import raw, train
from native_tape import sha, write
from signed import read
from strong_features import wire


def featurize(native, tape, out):
    model_receipt = native / "run" / "count-fit.json"
    weights = read(model_receipt)
    original = sha(native / "tape" / "receipt.json")
    assert weights["tape"] == read(tape / "receipt.json")["original"] == original
    model = train(raw(native / "tape", "train")[0])
    roles = {}
    out.mkdir(mode=0o700, exist_ok=True)
    for role in ("book", "fr"):
        rows, bank, groups = wire(tape, role)
        for offset in (0, 1, 3):
            key = f"{role}-{offset}"
            roles[key] = save_features(out, key, rows, bank, groups, model, weights, offset)
    write(out / "transfer-features.json", dict(count=sha(model_receipt),
          source=sha(tape / "receipt.json"), roles=roles))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "tape", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    featurize(a.native, a.tape, a.out)
