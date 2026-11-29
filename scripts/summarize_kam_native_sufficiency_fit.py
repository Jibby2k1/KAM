#!/usr/bin/env python3
"""Score paired native answerability and language-model preservation."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES, WIDTHS
from prepare_kam_native_sufficiency_fit import DEPTHS, PROTOCOL
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_musique_answerability import answerability
from summarize_kam_pretrained_endpoint_selection import family_difference


OBJECTIVES = ("control", "sufficiency")
MATCHED = ("source_checkpoint_sha256", "warm_adapter_sha256", "warm_parameter_sha256", "fit_fixture_sha256",
           "fit_exposure_sha256", "input_gate_sha256", "teacher_sha256", "exposure_sha256", "training_manifest_sha256")


def tie_diagnostics(margins):
    ties = margins == 0
    return {"ties": int(ties.sum()), "decisions": int(margins.size),
            "tie_credit_accuracy": float(((margins > 0) + .5*ties).mean()),
            "median_absolute_mirror_margin": float(np.median(np.abs(margins)))}


def summarize(work):
    folder = work / "native-sufficiency-broad"
    gate = folder / "input-audit.json"
    spec = read(gate)
    test_path, fit_path = (folder / label / "manifest.json" for label in ("test", "fit"))
    test, base = map(read, (test_path, fit_path))
    assert spec["protocol"] == PROTOCOL and spec["passed"]
    assert (spec["test_manifest_sha256"], spec["fit_manifest_sha256"]) == tuple(map(digest, (test_path, fit_path)))
    pg_path = work / "transfer-manifest.json"
    books = [r["id"] for r in read(pg_path)["pg19"]]
    a, b = (m["cases"] for m in (test, base))
    for key in ("id", "family"):
        assert {r[key] for r in a}.isdisjoint(r[key] for r in b)
    def visible(rows):
        return {d for r in rows for d in (*r["native_document_ids"]["present"], *r["native_document_ids"]["missing"],
                                          *r["supplemental_ids"])}
    assert visible(a).isdisjoint(visible(b))
    assert len(a) == 2*spec["pairs_per_depth"]["test"] and len(b) == 128
    expect = [(r["id"]+"@"+label, r["family"], o) for r in a for label in CLASSES for o in (0, 1)]
    family, depth, terminal = (np.array([r[k] for r in a]) for k in ("family", "depth", "terminal_missing"))
    raw, hashes = {}, {}
    for seed in SEEDS:
        name = f"{seed}-protected-evidence"
        warm = read(work / f"train-{name}.json")
        reference = None
        for objective, weight in zip(OBJECTIVES, (0., .25), strict=True):
            tag = f"{seed}-{objective}"
            train = work / f"native-sufficiency-train-{tag}.json"
            path = work / f"native-sufficiency-eval-{tag}.json"
            fit, data = map(read, (train, path))
            assert (fit["protocol"], fit["seed"], fit["objective"], fit["sufficiency_weight"]) == (PROTOCOL, seed, objective, weight)
            assert fit["adapter_sha256"] == data["adapter_sha256"]
            assert (data["fit_receipt_sha256"], data["test_fixture_sha256"], data["pg19_fixture_sha256"]) == tuple(
                map(digest, (train, test_path, pg_path)))
            assert fit["warm_adapter_sha256"] == warm["adapter_sha256"] and fit["warm_parameter_sha256"] == warm["parameter_sha256"]
            assert fit["input_gate_sha256"] == digest(gate) and fit["fit_fixture_sha256"] == digest(fit_path)
            assert [r["step"] for r in fit["history"]] == [1, 3, 8, 16, 32, 64, 96, 128]
            assert all(fit[k] == data[k] for k in MATCHED)
            if reference is None:
                reference = fit
            else:
                assert all(fit[k] == reference[k] for k in MATCHED)
                assert fit["parameter_sha256"] != reference["parameter_sha256"]
            raw[seed, objective] = data["outcomes"]
            hashes.update({p.stem: digest(p) for p in (train, path)})
            if seed == SEEDS[0]:
                pilot = work / f"native-sufficiency-train-{tag}-pilot.json"
                sample = read(pilot)
                assert all(sample[k] == fit[k] for k in MATCHED)
                assert [r["step"] for r in sample["history"]] == [1, 2, 3]
                assert {r["width"] for r in sample["history"]} == set(WIDTHS)
                hashes[pilot.stem] = digest(pilot)

    result = {}
    cohorts = {"all": np.ones(len(a), dtype=bool), "earlier_missing": ~terminal, "terminal_missing": terminal}
    cohorts.update({f"{d}-hop": depth == d for d in DEPTHS})
    for width in map(str, WIDTHS):
        result[width] = {}
        for mode in ("protected", "flash"):
            collected = {obj: [raw[seed, obj][width][mode] for seed in SEEDS] for obj in OBJECTIVES}
            margins = {obj: np.stack([margin_panel(panel["answerability"], expect, exact=True).reshape(len(a), 2)
                for panel in rows]) for obj, rows in collected.items()}
            loss = {obj: np.logaddexp(0, -np.asarray([[(-1 if s["expected"] == 0 else 1)*s["margin"]
                for s in row["answerability"]] for row in rows])).reshape(len(SEEDS), len(a),4).mean(-1)
                for obj, rows in collected.items()}
            language = {}
            for obj, rows in collected.items():
                assert all([v["id"] for v in row["pg19"]] == books for row in rows)
                scores = np.asarray([[[n for n in v["nll"]] for v in row["pg19"]] for row in rows])
                assert np.isfinite(scores).all()
                language[obj] = float(np.exp(scores.mean()))
            for label, keep in cohorts.items():
                if not keep.any():
                    continue
                off, on = (margins[obj][:, keep] for obj in OBJECTIVES)
                correct = (on > 0).astype(np.int8) - (off > 0).astype(np.int8)
                family_ids = family[keep]
                diff = {"balanced_accuracy": continuous_interval(correct.mean(-1), family_ids),
                    "correct_rejection": continuous_interval(correct[..., 1], family_ids),
                    "both_versions_correct": family_difference((on > 0).all(-1), (off > 0).all(-1), family_ids),
                    "choice_nll": continuous_interval((loss["sufficiency"]-loss["control"])[:, keep], family_ids)}
                result[width].setdefault(mode, {})[label] = {"questions": int(keep.sum()),
                    "control": answerability(off) | {"choice_nll": float(loss["control"][:, keep].mean())},
                    "sufficiency": answerability(on) | {"choice_nll": float(loss["sufficiency"][:, keep].mean())},
                    "exploratory_tie_diagnostics": {"control": tie_diagnostics(off), "sufficiency": tie_diagnostics(on)},
                    "paired_effects": diff, "pg19_perplexity": language}
    primary = result["8192"]["protected"]["all"]["paired_effects"]
    acc = primary["balanced_accuracy"]
    return {"protocol": PROTOCOL, "raw_sha256": hashes, "fit_questions": len(b), "test_questions": len(a),
            "test_question_families": len(set(family)), "input_audit_sha256": digest(gate), "outcomes": result,
            "primary_pass": (acc["mean_delta"] >= .05 and acc["paired_family_bootstrap95_given_seeds"][0] > 0
                             and sum(d > 0 for d in acc["by_seed"]) >= 2),
            "correct_rejection_positive": primary["correct_rejection"]["paired_family_bootstrap95_given_seeds"][0] > 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
