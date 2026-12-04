"""Commit all 12 exact Natural Questions engineering states before confirmation is opened."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path

import native_contract as native
import run_fresh_span as worker


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    worker.shared_arguments(cli)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--state", nargs=5, action="append", required=True,
                     metavar=("SEED", "ARM", "AGE", "EXEC_SHA", "JOB"))
    args = cli.parse_args()
    native.owner_dir(args.out.parent)
    _, materials, common = worker.read_shared(args)
    refs = {}
    for seed, arm, age, digest, job in args.state:
        key = worker.state_label(worker.state_from_cli(seed, arm, age))
        worker.require(key not in refs, "duplicate engineering state")
        refs[key] = {"execution_sha256": digest, "job_id": job}
    gate = worker.engineering_roster(args.output_root, refs, common, materials["engineering"],
                                     native.fit_authority(args.fit_authority))
    native.write_once(args.out, gate)
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
