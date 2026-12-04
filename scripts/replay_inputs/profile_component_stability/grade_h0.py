"""Compare exact finite component geometry on the two paired held profile sources."""
from argparse import ArgumentParser
from hashlib import file_digest
from math import isclose
import os
from pathlib import Path

import numpy as np

import h0_geometry as topology
import metric_strain as prior
import native_contract as contract
from owner_profiles import held_geometry, load_frozen_profiles


STUDY = "kam-held-evidence-profile-component-stability-v1"
PROTOCOL_SHA256 = "8b69030a5af2f64367fccea6e1c9757663a3536cfd475fcdb85296e64180405b"
FAMILIES = {"hotpot": 138, "twowiki": 148}
SEEDS, ARMS, AGES, TRANSITIONS = prior.SEEDS, prior.ARMS, prior.AGES, prior.TRANSITIONS
require = prior.require


def analyze_panel(panel, expected):
    require(panel.profiles.shape == (3, 2, 4, expected, 32)
            and panel.profiles.dtype == np.float64 and np.isfinite(panel.profiles).all()
            and panel.scales.shape == panel.held_max_pair_errors.shape == (3, 2, 3, 2), "unexpected frozen panel inventory")
    folds = tuple(np.asarray(fold) for fold in panel.folds)
    require(len(folds) == 2 and all(fold.dtype.kind in ("u", "i") and fold.shape == (expected // 2,)
                                     and (np.diff(fold) > 0).all() for fold in folds)
            and np.array_equal(np.sort(np.concatenate(folds)), np.arange(expected)), "held folds must reproduce the exact paired partition")
    result = {}
    for f, seed in enumerate(SEEDS):
        result[str(seed)] = {}
        for a, arm in enumerate(ARMS):
            history = {}
            for t, name in enumerate(TRANSITIONS):
                details = []
                for fold_index, held in enumerate(folds):
                    early_matrix, late_matrix, scale, base_max = held_geometry(panel, f, a, t, fold_index)
                    measured = topology.analyze(early_matrix, late_matrix, scale)
                    reported_max = measured["uniform_edge_bound"]["max_absolute_distance_change"]
                    require(isclose(reported_max, base_max, rel_tol=0.0, abs_tol=1e-15),
                            "original held uniform distance discrepancy does not reproduce")
                    details.append({"fit_fold": 1 - fold_index, "held_fold": fold_index, "families": len(held),
                                    "fit_scale": scale, "original_held_uniform_pair_error": base_max,
                                    "original_held_strain": float(panel.per_fold_held_strain[f, a, t, fold_index]),
                                    "geometry": measured})
                history[name] = {"original_whole_profile_motion_rms": float(panel.whole_motion_rms[f, a, t]),
                                 "original_pooled_held_strain": float(panel.pooled_held_strain[f, a, t]),
                                 "folds": details}
            result[str(seed)][arm] = history
    return result


def analyze_panels(panels):
    require(set(panels) == set(FAMILIES), "the two frozen geometry sources are required together")
    studies = {source: {"families": count, "folds": 2, "coordinate_count": 32,
                        "frozen_scope": panels[source].safe_scope(), "fit_transitions": analyze_panel(panels[source], count)}
               for source, count in FAMILIES.items()}
    return {"study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "ages": list(AGES), "arms": list(ARMS),
            "fit_seeds": list(SEEDS), "transitions": list(TRANSITIONS), "separate_labelled_and_count_geometry": True,
            "model_inference_run": False, "profiles_or_unit_path_data_exported": False,
            "comparisons_reported": 2 * len(SEEDS) * len(ARMS) * len(TRANSITIONS) * 2, "sources": studies}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("hotpot-projection", "twowiki-projection", "authority", "protocol", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    require(args.protocol_sha256 == PROTOCOL_SHA256, "the fixed comparison protocol SHA-256 differs")
    contract.signed(args.protocol, PROTOCOL_SHA256, bytes_out=False)
    contract.owner_dir(args.out.parent)
    require(not os.path.lexists(args.out), "the component comparison can be written once")
    panels = load_frozen_profiles(args.hotpot_projection, args.twowiki_projection, args.authority)
    contract.write_once(args.out, analyze_panels(panels))
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name, flush=True)


if __name__ == "__main__":
    main()
