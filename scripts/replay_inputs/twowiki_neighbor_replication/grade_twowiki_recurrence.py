"""Release the registered 2Wiki rank-profile recurrence aggregate."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import os
from pathlib import Path

import numpy as np

import native_contract as contract
import project_twowiki_profiles as projection
import replicate_recurrence as analysis
import trajectory_recurrence as base


PROTOCOL = "1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c"


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--projection", type=Path, required=True)
    cli.add_argument("--projection-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    analysis.require(sha256(args.protocol.read_bytes()).hexdigest() == PROTOCOL, "frozen replication protocol bytes differ")
    contract.owner_dir(args.out.parent)
    profiles, strata = projection.load_projection(args.projection, args.projection_sha256, protocol_sha256=PROTOCOL)
    analysis.require(np.all(np.isin(strata, (0, 1))), "invalid derived cohort codes")
    labels = np.take(("linked", "unlinked"), strata)
    result = analysis.analyze(profiles, labels, seeds=base.SEEDS, arms=base.ARMS, ages=base.AGES)
    contract.write_once(args.out, {**result, "scope": "independently_sourced_2wiki_archived_panel",
                                  "protocol_sha256": PROTOCOL, "projection_receipt_sha256": args.projection_sha256,
                                  "new_inference_run": False, "score_or_profile_rows_exported": False,
                                  "model_outcomes_opened": False})
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
