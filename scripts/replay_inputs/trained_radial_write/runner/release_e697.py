"""Build the frozen source locally and emit only numerics for GPU scoring."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

import cohort_e697 as source
from wire_e697 import encoded, need, read_wire, room, save_array, write_wire


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("commissioning", "assessment"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commissioning-source", type=Path)
    parser.add_argument("--commissioning-source-sha256")
    parser.add_argument("--commissioning-physical", type=Path)
    parser.add_argument("--commissioning-physical-sha256")
    parser.add_argument("--program-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    room(args.output)
    need(not any(args.output.iterdir()), "e697-fresh-source-worker")
    if args.role == "assessment":
        card = read_wire(args.commissioning_physical, args.commissioning_physical_sha256)
        need(card["study"] == source.STUDY and card["role"] == "commissioning"
             and card["status"] == "engineering-qualified" and card["program_sha256"] == args.program_sha256
             and card["source_card_sha256"] == args.commissioning_source_sha256
             and card["held_model_calls"] == 0 and card["task_labels_accessed"] is False,
             "e697-positive-independent-engineering-receipt")
    else:
        need(args.commissioning_physical is None and args.commissioning_physical_sha256 is None,
             "e697-commissioning-no-held-dependency")
    tape = source.build(args.repo, args.role, commissioning_receipt=args.commissioning_source,
                        commissioning_sha256=args.commissioning_source_sha256)
    raw = np.ascontiguousarray(tape.raw.numpy(), dtype="<f4")
    query = np.ascontiguousarray(tape.query.numpy(), dtype="<i8")
    source_pin = sha256(encoded(tape.safe)).hexdigest()
    if args.role == "commissioning":
        write_wire(args.output / "source.safe.json", tape.safe)
    worker = {
        "study": source.STUDY, "role": args.role, "program_sha256": args.program_sha256,
        "source_card_sha256": source_pin, "families": len(raw), "labels_emitted": False,
        "commissioning_source_sha256": args.commissioning_source_sha256,
        "commissioning_physical_sha256": args.commissioning_physical_sha256,
        "raw_sha256": save_array(args.output / "raw.local.npy", raw),
        "query_sha256": save_array(args.output / "query.local.npy", query),
    }
    print(write_wire(args.output / "worker.safe.json", worker))


if __name__ == "__main__":
    main()
