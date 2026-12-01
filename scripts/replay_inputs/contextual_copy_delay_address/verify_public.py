"""Verify the public lag study bundle and regenerate its generated bodies."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true", help="Regenerate body files in memory with the pinned NumPy")
    data = parser.parse_args().data
    receipt = HERE / "receipts"
    manifest = load(HERE / "publication-manifest.json")
    files = {str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file()}
    assert files == set(manifest["sha256"]) | {"publication-manifest.json"}
    for path, expected in manifest["sha256"].items():
        assert file_hash(HERE / path) == expected, path
    plan = load(HERE / "protocol.json")
    assert file_hash(HERE / "DESIGN.md") == plan["design_sha256"]
    subprocess.run([sys.executable, "-B", str(HERE / "verify_aggregate.py"), str(receipt)], check=True)
    seal = load(receipt / "input-seal.json")
    if data:
        import numpy as np
        assert np.__version__ == seal["numpy"], np.__version__
        d = plan["data"]
        seen = set()
        for stage, p in seal["arrays"].items():
            rng = np.random.default_rng(np.random.SeedSequence(
                [d["rng_domain"], d[stage]["seed"], d[stage]["stream"], d["content_width"]]))
            body = rng.integers(0, 8, size=(d["bodies_per_bank"],d["content_width"]),dtype=np.uint8)
            body[:, 0] = d["marker"]
            encoded = BytesIO()
            np.save(encoded, body, allow_pickle=False)
            assert sha256(encoded.getvalue()).hexdigest() == p["file_sha256"]
            assert sha256(body.tobytes()).hexdigest() == p["body_sha256"]
            generated = {v.tobytes() for v in body}
            assert len(generated) == len(body) and seen.isdisjoint(generated)
            seen.update(generated)
        print("Regenerated both independent 512-body files byte for byte.")
    choices = load(receipt / "calibration" / "rivals.json")
    novel = seal["withheld_lags"]
    for arm in plan["arm_scope"]["primary"], plan["arm_scope"]["descriptive"]:
        counts = []
        for seed in plan["arm_scope"]["seeds"]:
            rows = choices[f"{arm}-{seed}"]
            counts.append(sum((d-4) % 8 == (rows[str(d)]["known_delay"]-4) % 8 for d in novel))
        assert counts == [8, 8, 8]
        print(f"Descriptive same-low-digit rival count for {arm}: {sum(counts)}/24.")
    print("Verified the E126 publication payload.")


if __name__ == "__main__":
    main()
