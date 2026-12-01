#!/usr/bin/env python3
"""Replay from the precommitted official object digests with bounded acquisition."""
import argparse

from acquire import BASE, DATASET, ROOT, Download, digest
from verify import read_pin, verify


def replay(offline, independent):
    design = read_pin("design.json")
    truth = read_pin("native-receipt.json")
    pinned = read_pin("pre-native-lock.json")
    original_aggregate = (ROOT / "aggregate.json").read_bytes()
    for name, sha in pinned["inputs"].items():
        if digest((ROOT / name).read_bytes()) != sha:
            raise ValueError("locked metadata or code differed")
    if truth["pre_native_lock_sha256"] != digest((ROOT / "pre-native-lock.json").read_bytes()):
        raise ValueError("bad source/pin join")
    native = truth["objects"]
    expected = {
        f"v{edition[3]}.{fmt}" for block in design["blocks"] for edition in block["editions"]
        for fmt in ("csv", "xlsx")
    }
    if {obj["name"] for obj in native} != expected or len(native) != 24:
        raise ValueError("bad receipt roster")
    folder = ROOT / "native-private"
    folder.mkdir(mode=0o700, exist_ok=True)
    unknown = {p.name for p in folder.iterdir()} - expected
    if unknown:
        raise ValueError("unexpected file in native source directory")
    remaining = design["transfer_hard_cap_bytes"] - truth["metadata_bytes"] - sum(
        path.stat().st_size for path in folder.iterdir()
    )
    downloader = Download(remaining)
    for obj in native:
        path = folder / obj["name"]
        version, fmt = path.name.split(".")
        if obj["url"] != BASE + "/file?uri=" + DATASET + f"/current/previous/{version}/mgdp.{fmt}":
            raise ValueError("receipt has an unlocked source URL")
        if offline and not path.is_file():
            raise ValueError("offline replay is missing a committed source file")
        data = downloader.get(obj["url"], path, min(
            design["native_per_object_hard_cap_bytes"], obj["bytes"] + 1
        ))
        if (len(data), digest(data)) != (obj["bytes"], obj["sha256"]):
            raise ValueError("source byte digest differs from archive commitment")
    verify()
    if original_aggregate != (ROOT / "aggregate.json").read_bytes():
        raise ValueError("committed aggregate did not reproduce bit-for-bit")
    if independent:
        from independent_capacity import main
        original_check = (ROOT / "independent-capacity.json").read_bytes()
        main()
        regenerated = read_pin("independent-capacity.json")
        # The supplied numeric counts and model-certificates are version-invariant.
        # Version pin describes the original runtime and may differ in the replay.
        from json import loads
        original = loads(original_check)
        if {k: v for k, v in original.items() if k != "scipy_version"} != {
            k: v for k, v in regenerated.items() if k != "scipy_version"
        }:
            raise ValueError("independent capacity audit changed")
        (ROOT / "independent-capacity.json").write_bytes(original_check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--independent", action="store_true")
    options = parser.parse_args()
    replay(options.offline, options.independent)
