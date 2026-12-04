"""Write a single safe coordinate-alignment aggregate from admitted profile archives."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
import re

import numpy as np

import coordinate_procrustes as alignment
from owner_profiles import load_frozen_profiles
from stage_contract import owner_dir, require, verify_stage


STUDY = "kam-held-evidence-profile-coordinate-procrustes-v1"
FAMILIES = {"hotpot": 138, "twowiki": 148}
SEEDS = (731201, 731211, 731221)
AGES = (64, 128, 192, 256)
ARCHIVE_SCOPES = {
    "hotpot": "archived_hotpotqa_development_68_linked_70_unlinked",
    "twowiki": "fixed_independent_2wiki_unlinked",
}


def analyze_panels(panels, *, stage_sha256, protocol_sha256, protocol_entries):
    require(set(panels) == set(FAMILIES), "both committed profile archives are required")
    sources = {}
    for name, panel in panels.items():
        require(panel.profiles.shape == (3, 2, 4, FAMILIES[name], 32) and panel.profiles.dtype == np.float64
                and tuple(panel.seeds) == SEEDS and tuple(panel.ages) == AGES and tuple(panel.arms) == alignment.GEOMETRY_ARMS
                and tuple(map(len, panel.folds)) == (FAMILIES[name] // 2,) * 2
                and panel.scope == ARCHIVE_SCOPES[name], "frozen profile inventory differs")
        result = alignment.analyze_frozen(panel)
        require(len(result["cells"]) == 36 and result["late_screen"]["total_cells"] == 12,
                "every originally eligible held fit, arm, checkpoint and fold cell is required")
        sources[name] = result
    return {"study": STUDY, "stage_sha256": stage_sha256, "protocol_sha256": protocol_sha256,
            "analysis_sha256": protocol_entries["coordinate_procrustes.py"],
            "loader_sha256": protocol_entries["owner_profiles.py"], "comparisons_reported": 72,
            "model_inference_run": False, "model_outputs_or_labels_opened": False,
            "individual_profiles_or_rotations_exported": False, "gpu_requested": False, "sources": sources}


def grade(stage, stage_pin, protocol_pin, hotpot_proj, twowiki_proj, out):
    entries = verify_stage(stage, stage_pin, protocol_pin)
    # Canonical stage contracts encode and write JSON with one-time owner custody.
    import native_contract
    owner_dir(out.parent)
    require(out.name == "held-coordinate-procrustes.safe.json" and not os.path.lexists(out),
            "a fresh safe aggregate path is required")
    panels = load_frozen_profiles(hotpot_proj, twowiki_proj, stage / "authority")
    safe = analyze_panels(panels, stage_sha256=stage_pin, protocol_sha256=protocol_pin,
                          protocol_entries=entries)
    native_contract.write_once(out, safe)
    with out.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("stage", "hotpot-projection", "twowiki-projection", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    require(bool(re.fullmatch(r"release-[0-9]+", args.out.parent.name)) and args.out.parent.parent == args.stage,
            "output must be in the dedicated job release directory")
    result = grade(args.stage, args.stage_sha256, args.protocol_sha256, args.hotpot_projection,
                   args.twowiki_projection, args.out)
    print(result, args.out.name, flush=True)


if __name__ == "__main__":
    main()
