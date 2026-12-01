"""Check hashes of the read-only E160 origin snapshots, with no tensor loading."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def hash_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def main(path):
    manifest = ROOT / "anchors.json"
    rows = json.loads(manifest.read_bytes())["anchors"]
    assert len(rows) == 6
    for row in rows.values():
        before = path / row["snapshot_relative_path"]
        assert hash_file(before) == row["snapshot_sha256"]
    print(json.dumps({"snapshots_matched": len(rows), "anchor_manifest_sha256": hash_file(manifest),
                      "loaded_model_tensors": 0, "reran_gpu_jobs": 0}, sort_keys=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    main(p.parse_args().parent)
