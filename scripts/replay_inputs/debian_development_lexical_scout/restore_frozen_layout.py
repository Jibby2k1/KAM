#!/usr/bin/env python3
"""Recover the exact frozen source and lock with an existing authorized path-layout file."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_ROOTS = ("REPO", "ARCHIVE", "MATERIAL", "REPLAY", "SIDECAR")
ALL_ROOTS = {*SOURCE_ROOTS, "RESEARCH_PARENT"}


def restore(layout, output):
    assert set(layout) == ALL_ROOTS
    assert all(isinstance(raw, str) and Path(raw).is_absolute() for raw in layout.values())
    manifest = json.loads((ROOT / "publication-manifest.json").read_bytes())
    source = (ROOT / "scout-source.py").read_bytes()
    for name in SOURCE_ROOTS:
        placeholder = json.dumps(f"__KAM_LAYOUT_{name}__").encode("ascii")
        assert source.count(placeholder) == 1
        source = source.replace(placeholder, json.dumps(layout[name], ensure_ascii=False).encode("utf-8"))
    lock = json.loads((ROOT / "run-lock-public.json").read_bytes())
    dependencies = {}
    for field, checksum in lock["dependencies"].items():
        name, relative = field.split("/", 1)
        path = Path(relative)
        assert path.parts and ".." not in path.parts and not path.is_absolute()
        dependencies[str(Path(layout[name]) / path)] = checksum
    lock["dependencies"] = dependencies
    packed_lock = json.dumps(lock, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"
    assert sha256(source).hexdigest() == manifest["frozen_original_source_sha256"]
    assert sha256(packed_lock).hexdigest() == manifest["frozen_original_run_lock_sha256"]
    os.umask(0o077)
    output.mkdir(mode=0o700)
    for name, payload in (("scout.py", source), ("run-lock.json", packed_lock)):
        with (output / name).open("xb") as stream:
            stream.write(payload)
    print("Exact frozen source and lock verified.")


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    restore(json.loads(args.layout.read_bytes()), args.output)
