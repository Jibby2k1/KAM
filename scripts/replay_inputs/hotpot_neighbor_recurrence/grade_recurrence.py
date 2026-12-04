"""Write the registered aggregate neighborhood result from a sealed owner projection."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path

import numpy as np

import native_contract
import project_native_profiles as projection
import trajectory_recurrence as recurrence


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--projection", type=Path, required=True)
    cli.add_argument("--projection-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--protocol-sha256", required=True)
    args = cli.parse_args()
    projection.original.owner_directory(args.out.parent)
    projection.original.signed(args.protocol, args.protocol_sha256)
    profiles, strata = projection.load_projection(args.projection, args.projection_sha256)
    result = recurrence.analyze(profiles, np.take(projection.COHORTS, strata),
                                seeds=projection.SEEDS, arms=projection.ARMS, ages=projection.AGES)
    native_contract.write_once(args.out, {**result, "scope": "archived_hotpotqa_development",
                                          "protocol_sha256": args.protocol_sha256,
                                          "projection_receipt_sha256": args.projection_sha256,
                                          "native_outcomes_opened": False,
                                          "individual_family_values_exported": False,
                                          "new_inference_run": False})
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
