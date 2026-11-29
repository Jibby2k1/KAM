#!/usr/bin/env python3
"""Replay shared-route device, speed and accuracy gates."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from summarize_kam_distant_ablation import margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference

PROTOCOL = "kam-protected-shared-route-v1"
MODES = ("tile32", "tile64", "flash")
SHAPES = ("1x4096", "1x8192", "4x4096", "4x8192")


def timing(work, sources):
    schedule = read(work / "sparse-kernel-calibration.json")
    prior = read(work / f"train-{SEEDS[0]}-protected-evidence.json")
    times, audit, hashes = {}, {}, {}
    for shape in SHAPES:
        path = work / f"shared-route-timing-{shape}.json"
        d = read(path)
        assert (d["protocol"], d["shape"], d["config"], d["adapter_sha256"]) == (
            PROTOCOL, shape, schedule["selected"][shape], prior["adapter_sha256"])
        assert d["config_sha256"] == sources["sparse-kernel-calibration.json"]
        assert d["fixture_sha256"] == sources["transfer-manifest.json"]
        hashes[path.stem] = digest(path)
        audit[shape] = d["audit"]
        assert set(d["audit"]) == {"random", "tied", "ragged", "few_blocks"}
        assert all(min(counts.values()) > 0 for counts in d["audit"].values())
        table = {}
        for kind, cells in d["timing"].items():
            assert set(cells) == set(MODES if kind == "full_prefill" else MODES[:2])
            repeats = 21 if kind == "full_prefill" else 31
            table[kind] = {}
            for mode, raw in cells.items():
                a, b = (np.asarray(raw[key]) for key in ("wall_ms", "cuda_ms"))
                assert len(a) == len(b) == repeats and (a>0).all() and (b>0).all()
                table[kind][mode] = {"wall_p50": float(np.median(a)), "wall_p95": float(np.quantile(a, .95)),
                    "cuda_p50": float(np.median(b)), "incremental_bytes": raw["incremental_allocated_bytes"]}
        times[shape] = table
    return times, audit, hashes


def score(work, source_names):
    transfer = read(work / "transfer-manifest.json")
    hot = read(work / "replication-manifest.json")
    native = read(work / "musique-lexical-challenge-train-v2" / "manifest.json")
    books = [r["id"] for r in transfer["pg19"]]
    expected_hashes = {Path(name).name: sha for name, sha in source_names.items()}
    raw, hashes = [], {}
    for seed in SEEDS:
        path = work / f"shared-route-quality-{seed}.json"
        d = read(path)
        assert (d["protocol"], d["seed"], d["objective"], d["manifest_sha256"]) == (
            PROTOCOL, seed, "evidence", expected_hashes)
        assert d["adapter_sha256"] == read(work / f"train-{seed}-protected-evidence.json")["adapter_sha256"]
        hashes[path.stem] = digest(path)
        raw.append(d["outcomes"])
    outcomes = {}
    for width in ("4096", "8192"):
        questions = {"musique": native["fixture"][width]["questions"]}
        if width == "8192":
            questions["fresh_hotpot"] = hot["questions"]
        lang = {}
        for mode in MODES:
            all_rows = [cell[width][mode]["pg19"] for cell in raw]
            assert all([b["id"] for b in r] == books for r in all_rows)
            nll = np.asarray([[b["nll"] for b in r] for r in all_rows])
            assert np.isfinite(nll).all()
            lang[mode] = float(np.exp(nll.mean()))
        report = {"pg19_perplexity": lang}
        for label, rows in questions.items():
            assert len(rows) == (128 if label == "musique" else 256)
            expected = [(r["id"], r["family"], order) for r in rows for order in (0,1)]
            groups = np.asarray([r["family"] for r in rows])
            linked = np.asarray([r["anchored_foil"] for r in rows], dtype=bool)
            margins = {m: np.stack([margin_panel(cell[width][m][label], expected, exact=True) for cell in raw])
                       for m in MODES}
            report[label] = {}
            for cohort, keep in (("all", np.ones_like(linked)), ("linked", linked), ("unlinked", ~linked)):
                clipped = {m: ms[:, keep] > 0 for m, ms in margins.items()}
                effects = {m: family_difference(clipped["tile64"], clipped[m], groups[keep])
                           for m in ("tile32", "flash")}
                report[label][cohort] = {"accuracy": {m: float(v.mean()) for m,v in clipped.items()},
                                        "shared_minus": effects, "n": int(keep.sum())}
        outcomes[width] = report
    return outcomes, hashes


def summarize(work):
    manifests = ("sparse-kernel-calibration.json", "transfer-manifest.json", "replication-manifest.json",
                 "musique-lexical-challenge-train-v2/manifest.json")
    hashes = dict((n, digest(work / n)) for n in manifests)
    time_table, audit, time_raw = timing(work, hashes)
    outcomes, quality_raw = score(work, hashes)
    best = time_table["4x8192"]["full_prefill"]
    speed = 1-best["tile64"]["wall_p50"]/best["tile32"]["wall_p50"]
    scores = outcomes["8192"]
    lower = {label: scores[label]["all"]["shared_minus"]["tile32"]["paired_family_bootstrap95_given_seeds"][0]
             for label in ("musique","fresh_hotpot")}
    ppl = scores["pg19_perplexity"]
    ratio = ppl["tile64"]/ppl["tile32"]-1
    return {"protocol": PROTOCOL, "fidelity": audit, "timing": time_table, "outcomes": outcomes,
            "fractional_wall_saving_4x8k": speed, "speed_gate": speed >= .01, "accuracy_lower_bounds": lower,
            "fractional_ppl_increase": ratio, "quality_gate": min(lower.values()) > -.03 and ratio <= .01,
            "raw_sha256": time_raw | quality_raw}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
