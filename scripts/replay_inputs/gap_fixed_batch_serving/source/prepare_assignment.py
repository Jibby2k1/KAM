"""Derive just reader-visible directions from the frozen E209 blind roster."""
from argparse import ArgumentParser
from pathlib import Path

from common import checked, digest, require, write
from release_e209 import design, verify_receipt

ROLE_SOURCE_PIN = "852e73985bb582b08377477746985248a92fe311606a99e289b8c620c4835868"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--blind-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config, lock, _ = design()
    receipt = verify_receipt(args.receipt, ROLE_SOURCE_PIN, "held", config, lock)
    roster = checked(args.blind_source, receipt["qualified_blind_source_sha256"])
    require(roster["role"] == "held" and roster["study"] == lock["source_study"], "unexpected blind role")
    rows = roster["records"]
    require(len(rows) == receipt["rows"] and all(
        set(r) == {"id", "snippet", "spans", "fixed_one_pass_order"} for r in rows
    ), "unexpected blind assignment schema")
    options = {"forward": 0, "mirror": 1}
    directions = [options[row["fixed_one_pass_order"]] for row in rows]
    require(directions.count(0) == directions.count(1) == 192, "frozen assignment balance changed")
    write(args.output, {
        "study": "kam-e226-gap-serving-latency-v1", "role": "held",
        "e209_source": ROLE_SOURCE_PIN, "e209_wire": receipt["reader_wire_sha256"],
        "e209_blind_source": digest(args.blind_source), "rows": receipt["rows"],
        "orders": directions, "label_or_text_fields": False,
    }, sync=True)
    print("E226 neutral directions", digest(args.output))


if __name__ == "__main__":
    main()
