"""Check the archived FewRel splits, selections, metrics and experiment boundaries."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(path.read_bytes())


def hash_bytes(data):
    return sha256(data).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    for name, expected in load(here / "manifest.json").items():
        assert hash_bytes((repo / name).read_bytes()) == expected
    protocol = load(here / "protocol.json")
    seal = load(here / "selection-seal.json")
    split = load(here / "source-split-commitments.json")
    phase = split["source_disjointness_checked"]
    assert phase["source_rows"] == phase["unique_normalized_fingerprints"] == 2906
    assert phase["unique_entity_codes"] == 5812
    master = repo / "results/general_benchmarks_evidence_loss"
    selection = json.loads(gzip.decompress((master / "ld05-fewrel-role-transfer-selection.json.gz").read_bytes()))
    assert len(selection) == 3
    for fold in protocol["split"]:
        family = fold["test"]
        path = f"held-out-{family}/selection.json"
        raw = selection[path]
        assert hash_bytes(raw.encode()) == seal["folds"][family]["selection_sha256"]
        report = json.loads(raw)
        assert report["split"] == fold and len(report["development_grid"]) == 24
        for arm, choice in report["choices"].items():
            candidates = [row for row in report["development_grid"] if row["arm"] == arm]
            winner = min(candidates, key=lambda row: (
                -mean(item["pair_em"] for item in row["seeds"].values()),
                mean(item["nll"] for item in row["seeds"].values()), row["rate"], row["epoch"]))
            assert (choice["rate"], choice["epoch"]) == (winner["rate"], winner["epoch"])
            assert choice["development"] == winner["seeds"]
    raw = load(master / "ld05-fewrel-role-transfer.json")
    assert raw["seal_sha256"] == hash_bytes((here / "selection-seal.json").read_bytes())
    assert raw["matched_parameter_count"] == seal["parameters"] == 26353
    assert not raw["passes"]
    effects = {}
    for family, test in raw["fold_summary"].items():
        declared = split["family_roster"][family]["pairs"]
        for row in test["training_folds"].values():
            for seeds in row.values():
                assert len(seeds) == seal["seed_count"] == 5
                assert all(case["anonymized"]["pairs"] == declared for case in seeds.values())
        if family != "kinship":
            cells = test["training_folds"][family]
            effects[family] = mean(cells["silu_both"][s]["anonymized"]["pair_em"]
                                   -cells["affine"][s]["anonymized"]["pair_em"] for s in cells["affine"])
    assert abs(mean(effects.values()) - raw["primary_pair_em_difference"]) < 1e-8
    calibration = load(master / "ld05-fewrel-role-transfer-calibration.json")
    assert calibration["strict_rank_signs_preserved"] and calibration["primary_seal_sha256"] == raw["seal_sha256"]
    cells = calibration["aggregate"]
    assert cells["affine"]["cell_means"]["raw"]["nll"] > cells["silu_both"]["cell_means"]["raw"]["nll"]
    assert cells["affine"]["cell_means"]["calibrated"]["nll"] < cells["silu_both"]["cell_means"]["calibrated"]["nll"]
    print("Verified FewRel source commitments, 360 development checkpoints, matched metrics and calibration guard.")


if __name__ == "__main__":
    main()
