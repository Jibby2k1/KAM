"""Recompute E146 source-only and independent-case counts from authorized files."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from qualify import audit, check, hash_bytes
from verify_cases import audit_cases

PACKAGE = Path(__file__).resolve().parent


def encoded(report):
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()


def replay(archives, checkout):
    sealed_capacity = PACKAGE / "receipts" / "capacity.json"
    sealed_case = PACKAGE / "receipts" / "selected-case-readback.json"
    with TemporaryDirectory(prefix="e146-offline-") as directory:
        scratch = Path(directory)
        (scratch / "private").symlink_to(archives, target_is_directory=True)
        (scratch / "receipts").mkdir(mode=0o700)
        (scratch / "receipts" / "capacity.json").symlink_to(sealed_capacity)
        capacity, _ = audit(archives, checkout)
        check(encoded(capacity) == sealed_capacity.read_bytes(), "original capacity digest differs on replay")
        cases = audit_cases(scratch, checkout)
        check(encoded(cases) == sealed_case.read_bytes(), "independent case receipt differs on replay")
    print(json.dumps({"status": "E146 source and case receipts are byte-identical",
                      "capacity_sha256": hash_bytes(sealed_capacity.read_bytes()),
                      "independent_case_sha256": hash_bytes(sealed_case.read_bytes())}, sort_keys=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--reservation-checkout", type=Path, required=True)
    args = parser.parse_args()
    try:
        replay(args.archive_dir.resolve(), args.reservation_checkout.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit("Offline E146 replay failed with " + type(error).__name__) from None


if __name__ == "__main__":
    main()
