#!/usr/bin/env python3
"""Replay the evidence-removal, 2Wiki transfer, and length-drift diagnostics."""
import argparse
import math
from pathlib import Path

import numpy as np

from audit_kam_natural_data import stable
from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_evidence_loss import ARMS, OBJECTIVES, WIDTHS
from summarize_kam_evidence_pins import retrieval_summary
from summarize_kam_pretrained_endpoint_selection import family_difference

CORPORA = ("musique", "hotpot")
PROTOCOLS = {"intervention": "kam-evidence-loss-intervention-v1", "transfer": "kam-evidence-loss-twowiki-v1"}


def records(work, prefix, protocol):
    result = {objective: [] for objective in OBJECTIVES}
    hashes = {}
    for seed in SEEDS:
        for objective in OBJECTIVES:
            stem = f"{seed}-protected-{objective}"
            f = work / f"{prefix}-eval-{stem}.json"
            core = work / f"eval-{stem}.json"
            row, baseline = map(read, (f, core))
            assert (row["protocol"], row["seed"], row["objective"], row["core_eval_sha256"]) == (
                protocol, seed, objective, digest(core))
            assert row["adapter_sha256"] == baseline["updated_adapter_sha256"] and row["gpu"] == baseline["gpu"]
            result[objective].append((row, baseline))
            hashes[f.stem] = digest(f)
    return result, hashes


def labels(cases):
    return [(r["id"], r["family"], order) for r in cases for order in (0, 1)]


def select(rows, wanted):
    lookup = {(r["id"], r["family"], r["expected"]): r for r in rows}
    assert len(lookup) == len(rows)
    return [lookup[k] for k in wanted]


def intervention(work):
    rows, hashes = records(work, "intervention", PROTOCOLS["intervention"])
    outcomes = {}
    for corpus in CORPORA:
        path = work / f"intervention-{corpus}-manifest.json"
        fixture = read(path)
        assert fixture["protocol"] == PROTOCOLS["intervention"] and fixture["corpus"] == corpus
        cases = fixture["questions"]
        assert len(cases) == len({r["id"] for r in cases}) == 48
        assert sum(r["anchored_foil"] for r in cases) == 24
        expected = labels(cases)
        families = [r["family"] for r in cases]
        widths = {}
        for width in WIDTHS:
            widths[width] = {}
            for inference in ARMS:
                panels = {}
                for treatment, pairs in rows.items():
                    scores = {"earlier": [], "background": [], "original": []}
                    for result, baseline in pairs:
                        assert result["fixtures"][corpus] == digest(path)
                        assert baseline["eval_manifest_sha256"][CORPORA.index(corpus)] == fixture["original_manifest_sha256"]
                        edits = result["outcomes"][corpus][width][inference]
                        for mode in ("earlier", "background"):
                            scores[mode].append(margin_panel(edits[mode], expected, exact=True))
                        original = baseline["outcomes"][width][inference][corpus]
                        scores["original"].append(margin_panel(select(original, expected), expected, exact=True))
                    panels |= {f"{treatment}-{mode}": np.stack(value) for mode, value in scores.items()}
                contrasts = tuple((f"evidence-{m}", f"control-{m}") for m in ("earlier", "background", "original"))
                ablation = tuple(f"{a}-{b}" for a in ("evidence", "control") for b in ("background", "earlier"))
                x, y, p, q = (panels[k] for k in ablation)
                margin_effect = continuous_interval((x - y) - (p - q), families)
                a, b, c, d = ((item > 0).astype(int) for item in (x, y, p, q))
                accuracy_effect = family_difference(a - b, c - d, families)
                widths[width][inference] = {"retrieval": retrieval_summary(panels, cases, contrasts, interaction=ablation),
                    "sensitivity_gain": {"margin": margin_effect, "accuracy": accuracy_effect}}
        outcomes[corpus] = {"manifest_sha256": digest(path), "widths": widths}
    return {"protocol": PROTOCOLS["intervention"], "raw_sha256": hashes, "outcomes": outcomes}


def transfer(work):
    rows, hashes = records(work, "twowiki", PROTOCOLS["transfer"])
    path = work / "twowiki-manifest.json"
    spec = read(path)
    assert spec["protocol"] == PROTOCOLS["transfer"]
    outcomes, decisions = {}, {}
    questions = None
    for width in WIDTHS:
        test = spec["fixture"][width]["questions"]
        aligned = [(q["id"], q["family"], q["anchored_foil"]) for q in test]
        assert questions is None or aligned == questions
        questions = aligned
        assert len(test) == len({r["id"] for r in test}) == 128 and sum(r["anchored_foil"] for r in test) == 64
        panel = {}
        for kind, records_ in rows.items():
            margins = []
            for report, _ in records_:
                assert report["inference"] == "protected" and report["fixture_sha256"] == digest(path)
                margins.append(margin_panel(report["outcomes"][width], labels(test), exact=True))
            panel[kind] = np.stack(margins)
        outcomes[width] = retrieval_summary(panel, test, (("evidence", "control"),))
        decisions[width] = (panel["evidence"] > 0).astype(np.int8) - (panel["control"] > 0).astype(np.int8)
    families = np.array([f for _, f, _ in questions])
    linked = np.array([a for _, _, a in questions], dtype=bool)
    shift = {cohort: family_difference(decisions["8192"][:, keep], decisions["4096"][:, keep], families[keep])
             for cohort, keep in (("all", np.ones_like(linked)), ("linked", linked), ("unlinked", ~linked))}
    return {"protocol": PROTOCOLS["transfer"], "manifest_sha256": digest(path), "raw_sha256": hashes,
            "outcomes": outcomes, "effect_shift_8k_minus_4k": shift}


def drift(work, *, signed=False):
    results = {}
    hashes = {}
    for corpus, prefix in zip(CORPORA, ("transfer", "hotpot"), strict=True):
        fixture = work / f"{prefix}-manifest.json"
        data = read(fixture)
        hashes[fixture.stem] = digest(fixture)
        cases = data["fixture"]["4096"]["questions"]
        assert [r["id"] for r in cases] == [r["id"] for r in data["fixture"]["8192"]["questions"]]
        families = np.array([r["family"] for r in cases])
        groups = sorted(set(families), key=lambda f: stable(f"kam-length-bound-v1:{corpus}:{f}"))
        calibration = groups[::2]
        target = ~np.isin(families, calibration)
        out = {}
        for mode in ARMS:
            for objective in OBJECTIVES:
                fit = f"{mode}-{objective}"
                paths = [work / f"eval-{s}-{fit}.json" for s in SEEDS]
                source = [read(path)["outcomes"] for path in paths]
                if signed:
                    hashes.update({p.stem: digest(p) for p in paths if p.stem not in hashes})
                for infer in ARMS:
                    expected = labels(cases)
                    tensor = []
                    for width in WIDTHS:
                        matrix = []
                        for run in source:
                            r = run[width][infer][corpus]
                            assert [(x["id"], x["family"], x["expected"]) for x in r] == expected
                            matrix.append([x["margin"] for x in r])
                        tensor.append(np.asarray(matrix).reshape(len(SEEDS), len(cases), 2))
                    near, far = tensor
                    if signed:
                        out[f"{fit}_{infer}"] = signed_drift(near, far, families, calibration, target)
                        continue
                    change = np.abs(far - near).max(axis=(0, 2))
                    group_values = sorted(float(change[families == g].max()) for g in calibration)
                    idx = math.ceil(.95 * (len(group_values) + 1)) - 1
                    assert idx < len(group_values)
                    bound = group_values[idx]
                    m0, m1 = near[:, target, 1] - near[:, target, 0], far[:, target, 1] - far[:, target, 0]
                    accept = np.abs(m0) > 2 * bound
                    errors = ((m0 > 0) != (m1 > 0)) & accept
                    out[f"{fit}_{infer}"] = {"single_order_drift_bound": bound, "audit_questions": int(target.sum()),
                        "audit_bound_coverage": float((change[target] <= bound).mean()), "certified": int(accept.sum()),
                        "presentations_audited": int(accept.size), "certified_sign_flips": int(errors.sum()),
                        "uncertified_sign_flips": int((((m0 > 0) != (m1 > 0)) & ~accept).sum())}
        results[corpus] = {"calibration_families": len(calibration), "conditions": out}
    if signed:
        return {"protocol": "kam-signed-length-drift-v1", "nominal_calibration_quantile": .95,
                "raw_sha256": hashes, "outcomes": results}
    return {"protocol": "kam-length-bound-v1", "nominal_calibration_quantile": .95, "outcomes": results}


def signed_drift(near, far, families, calibration, target):
    m0, m1 = (x[:, :, 1]-x[:, :, 0] for x in (near, far))
    distance = np.abs(m0)
    direction = np.sign(m0)
    erosion = direction * (m0-m1)
    assert np.isfinite(erosion).all()
    values = sorted(float(erosion[:, families == g].max()) for g in calibration)
    index = math.ceil(.95 * (len(values) + 1)) - 1
    assert index < len(values)
    bound = values[index]
    accepted = (distance[:, target] > bound) & (direction[:, target] != 0)
    within = erosion[:, target] <= bound
    changed = direction[:, target] != np.sign(m1[:, target])
    assert not (accepted & within & changed).any()
    group_coverage = [bool((erosion[:, families == f] <= bound).all()) for f in set(families[target])]
    return {"drift_bound": bound, "audit_questions": int(target.sum()), "accepted": int(accepted.sum()),
            "decisions_audited": int(accepted.size), "decisions_changed": int(changed.sum()),
            "accepted_changed": int((accepted & changed).sum()), "audit_family_max_coverage": float(np.mean(group_coverage)),
            "audit_family_covered": sum(group_coverage), "audit_families": len(group_coverage),
            "case_seed_bound_coverage": float(within.mean())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("intervention", "transfer", "drift", "signed-drift"))
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if a.analysis in ("drift", "signed-drift"):
        report = drift(a.work, signed=a.analysis == "signed-drift")
    else:
        report = {"intervention": intervention, "transfer": transfer}[a.analysis](a.work)
    write_json(a.output, report)
