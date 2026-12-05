"""Verify the independently authenticated six-job technical gate before evaluation source access."""
from argparse import ArgumentParser
from pathlib import Path

import scoring_role as custody


SCORE = "8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118"
ENGINEERING_JOB = 54278340
MATERIAL = "0f4b9e2d1bea72a14aec58a6ae4d94d80421fc84c08a2c27d2d4cea643e4dfb8"
RELEASE = "74f6b3d3b4bb27e955a44a0c493d52fc015ad073c7e4bf185a036ffd528d7ce3"
TARGETS = "5550153e3ad2c55f885a24f4ef751b3db123c5176343c3eaa76137bd6fce82f7"
SUBMITTED = ("54278759", "54278761", "54278763", "54278765", "54278767", "54278769")


def admit(path, pin, result_root, verifier=custody.admit_engineering):
    registry = custody.read_json(path, pin, limit=64*1024)
    custody.require(custody.exact(registry, custody.ENGINEERING_KEYS)
                    and registry["engineering_materialization_sha256"] == MATERIAL
                    and registry["engineering_source_release_sha256"] == RELEASE
                    and registry["engineering_target_packet_sha256"] == TARGETS
                    and type(registry["jobs"]) is list
                    and tuple(entry["job_id"] for entry in registry["jobs"]) == SUBMITTED,
                    "the exact complete earlier engineering release is required")
    receipts = verifier(registry, SCORE, result_root)
    custody.require(len(receipts) == 6 and all(custody.pin(item) for item in receipts)
                    and len(set(receipts)) == 6, "all six safe technical receipts must authenticate")
    return registry


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer-root", type=Path, required=True)
    parser.add_argument("--registry-sha256", required=True)
    args = parser.parse_args()
    root = args.scorer_root
    registry = root / "logs" / f"engineering-control-{ENGINEERING_JOB}" / "engineering-registry.safe.json"
    try:
        admit(registry, args.registry_sha256, root / "results")
    except (OSError, ValueError, TypeError, KeyError, IndexError) as problem:
        raise SystemExit(f"Evaluation opens after completed engineering ({type(problem).__name__}).") from None
    print(args.registry_sha256, "engineering-registry.safe.json")


if __name__ == "__main__":
    main()
