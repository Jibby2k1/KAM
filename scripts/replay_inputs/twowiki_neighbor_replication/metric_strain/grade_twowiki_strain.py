"""Replay the exact held-family strain estimator on the independent unlinked source."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

import numpy as np

import metric_strain as base
import native_contract as contract
import project_twowiki_profiles as projection


RECURRENCE = "d87b6495e8148a0f437cfd19e53ad02037be58f69717d077b8e28f38e870b606"
RECURRENCE_PROTOCOL = "1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c"
PROJECTION = "05e0cfbc34dd32225f3860732e3a630ad7d4025ce219e0f250e24ce8fec858ea"
FOLD_SEED, FAMILIES = 901291, 148


def analyze(profiles, strata):
    base.require(profiles.shape == (3, 2, 4, 167, 32) and profiles.dtype == np.float64
                 and np.isfinite(profiles).all() and np.all((profiles >= 0) & (profiles <= 1)),
                 "2Wiki projection must contain the full bounded roster")
    unlinked = np.flatnonzero(strata == 1)
    base.require(strata.shape == (167,) and strata.dtype == np.uint8
                 and len(unlinked) == FAMILIES and (strata == 0).sum() == 19,
                 "the exact linked and unlinked source counts are required")
    pool = profiles[..., unlinked, :]
    rng = np.random.Generator(np.random.PCG64(FOLD_SEED))
    folds = tuple(np.sort(fold) for fold in np.split(rng.permutation(FAMILIES), 2))
    fits = {}
    for index, seed in enumerate(base.SEEDS):
        evaluations = {
            arm: {name: base.transition(pool[index, a, t], pool[index, a, t + 1], folds)
                  for t, name in enumerate(base.TRANSITIONS)}
            for a, arm in enumerate(base.ARMS)
        }
        fits[str(seed)] = {"arms": evaluations, "matched_contrasts": {
            name: base.contrast(evaluations[base.ARMS[0]][name], evaluations[base.ARMS[1]][name])
            for name in base.TRANSITIONS
        }}
    classes = [fit["arms"][arm][base.PRIMARY_TRANSITION]["classification"]
               for fit in fits.values() for arm in base.ARMS]
    return {"study": "kam-twowiki-held-family-metric-strain-v1", "primary_transition": base.PRIMARY_TRANSITION,
            "descriptive_transitions": list(base.TRANSITIONS[:-1]), "by_fit": fits, "families": FAMILIES,
            "fit_seeds": list(base.SEEDS), "arms": list(base.ARMS), "ages": list(base.AGES),
            "late_primary_classes": sorted(classes), "shared_similarity_transfer": classes.count(base.NEAR_SIMILARITY) == 6,
            "fold_pcg64_seed": FOLD_SEED, "families_per_fold": [len(fold) for fold in folds],
            "motion_rms_minimum": base.MOTION_MINIMUM, "pair_spread_rms_minimum": base.SPREAD_MINIMUM,
            "held_strain_maximum": base.STRAIN_MAXIMUM}


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("protocol", "recurrence", "projection", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--protocol-sha256", required=True)
    args = cli.parse_args()
    contract.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    prior = json.loads(contract.signed(args.recurrence, RECURRENCE))
    base.require(prior["projection_receipt_sha256"] == PROJECTION and prior["protocol_sha256"] == RECURRENCE_PROTOCOL
                 and prior["cohorts"]["unlinked"]["decision"]["status"] == "shared-stabilization-replicated",
                 "the positive, separately frozen 2Wiki recurrence must be verified")
    contract.owner_dir(args.out.parent)
    profiles, strata = projection.load_projection(args.projection, PROJECTION, protocol_sha256=RECURRENCE_PROTOCOL)
    result = analyze(profiles, strata)
    contract.write_once(args.out, {**result, "scope": "fixed_2wiki_unlinked_qualified_source",
                                  "protocol_sha256": args.protocol_sha256, "prior_recurrence_sha256": RECURRENCE,
                                  "projection_receipt_sha256": PROJECTION, "model_run": False,
                                  "raw_scores_or_family_profiles_exported": False})
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
