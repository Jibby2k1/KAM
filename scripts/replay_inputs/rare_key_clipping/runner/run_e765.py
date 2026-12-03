"""Matched-RMS clipping intervention with stock memory membership."""
import numpy as np
import torch

import run_e753 as base
from native_e716 import QUERY, _native_banks, _probability, component_scores
from operator_e753 import need, normalized
from physical_e735 import capture_e735, compare_membership
from write_geometry_e729 import affine_chart

ARMS = ("energy_residual", "clipped_and_reprojected")
FIELDS = ("odd_centered_terminal", "even_centered_terminal", "odd_write", "peak_rare_mass",
          "peak_rare_mass_change", "max_abs_score_direction", "peak_log_tilt", "energy_cosine",
          "membership_changed_live")
EXPECTED_LOCK = .7925027839715022


def prepare(capture):
    banks, scores, angles = [], [], []
    for bank, mass in _native_banks(capture):
        raw = component_scores(bank)
        need(raw.components[1] is not None and raw.key_affine_rank is not None, "energy-and-rank")
        chart = affine_chart(bank.keys, bank.p, raw.key_affine_rank)
        p = bank.p / bank.p.sum()
        root = np.sqrt(p)
        u = root[:, None] * chart.scores
        original = normalized(raw.components[1], p)
        clipped = np.clip(original, -4., 4.)
        capped = (clipped - p @ clipped) * root
        adjusted = normalized((capped - u @ (u.T @ capped)) / root, p)
        directions = np.stack((original, adjusted))
        need(np.max(np.abs((directions**2) @ p - 1)) < 1e-8
             and np.max(np.abs(u.T @ (root[:, None] * directions.T))) < 2e-7,
             "matched-rms-and-non-affine-chart")
        banks.append((bank,mass,p < .1 / len(p)))
        scores.append(directions)
        angles.append((1., float((p * original) @ adjusted)))
    return banks, np.stack(scores), np.array(angles)


def packet(model, tokens, dose):
    snapshot = capture_e735(model, tokens)
    capture = snapshot.native
    stock = capture.stock
    banks, directions, cosine = prepare(capture)
    result = np.empty((1, len(ARMS), len(FIELDS), base.BATCH))
    tangent = np.zeros((len(ARMS),base.BATCH))
    projection = capture.head_projection.detach().cpu().numpy()
    for arm in range(len(ARMS)):
        endpoints = []
        for sign in (-1,1):
            diagnostics, deltas = [], []
            for (bank, mass, rare), h in zip(banks, directions[:,arm], strict=True):
                probability = _probability(bank.score + sign*dose*h)
                deltas.append(mass*((probability-bank.p) @ bank.values))
                baseline = bank.p[rare].sum()
                diagnostics.append((probability[rare].sum(), abs(probability[rare].sum()-baseline),
                                    np.max(np.log(probability) - bank.score)))
            deltas = np.stack(deltas)
            words = (stock.issued_head.double() + torch.from_numpy(deltas).to(tokens.device)).float()
            _, locked, _, no_change = compare_membership(snapshot, words)
            logit = locked.logits[:, QUERY].double() - stock.logits[:, QUERY].double()
            logit = logit - logit.mean(dim=-1, keepdim=True)
            write = (locked.attention_output[:, QUERY].double()
                     - stock.attention_output[:, QUERY].double())
            endpoints.append((logit, write, np.array(diagnostics), no_change))
        (minus_l,minus_w,minus_meta,minus_same),(plus_l,plus_w,plus_meta,plus_same) = endpoints
        rare, rare_change, tilt = np.maximum(minus_meta,plus_meta).T
        result[0,arm] = np.stack(((plus_l-minus_l).norm(dim=-1).cpu().numpy()/(2*dose),
                                  (plus_l+minus_l).norm(dim=-1).cpu().numpy()/(2*dose),
                                  (plus_w-minus_w).norm(dim=-1).cpu().numpy()/(2*dose),
                                  rare,rare_change,np.abs(directions[:,arm]).max(axis=-1),tilt,
                                  cosine[:,arm],~(plus_same & minus_same)))
        for i,((bank,mass,_),h) in enumerate(zip(banks,directions[:,arm],strict=True)):
            tangent[arm,i] = np.linalg.norm(mass * (projection @ ((bank.p * h) @ bank.values)))
    need(np.isfinite(result).all(), "finite-clipping-response")
    return tangent,result


def describe(tangent,data):
    array = data[0]
    need(abs(array[0,0].mean()-EXPECTED_LOCK) < 1e-11,"original-fitted-locked-response")
    indices = np.random.Generator(np.random.PCG64(765551)).integers(0,base.GROUPS,
                                                                 size=(20_000,base.GROUPS))
    difference = (array[1] - array[0]).mean(axis=1)
    intervals = {}
    for name, row in zip(FIELDS,difference,strict=True):
        draws = row[indices].mean(axis=1)
        intervals[name] = {"mean":float(row.mean()),
                           "interval":np.quantile(draws,[.025,.975],method="inverted_cdf").tolist()}
    stats = {}
    for arm, values in zip(ARMS,array[:,0],strict=True):
        sample = np.sort(values.ravel())
        stats[arm] = {"median_odd_norm":float(np.median(sample)),
                      "top_five_odd_norm_share":float(sample[-5:].sum()/sample.sum())}
    return {"matched_clipping_minus_original":intervals,"upper_tail":stats}


if __name__ == "__main__":
    inherited_run = base.run

    def run(args):
        report = inherited_run(args)
        report["status"] = "complete-pooled-rare-key-clipping"
        report["analysis"] = report.pop("paired_whole_article_ratio_intervals")
        report["e757_membership_aggregate_sha256"] = (
            "733a29c281da4fca1d731186e0caabb892fd202961e96465248f39d352b40a2b")
        return report

    base.STUDY = "kam-e765-rare-key-clipping-v1"
    base.PROTOCOL = "4b6b4f6d781c546ee1ac1cf04f557c928ac5f857617989e1a2debf79effefa2e"
    base.ARMS = ARMS
    base.DOSES = ("trained_absolute",)
    base.FIELDS = FIELDS
    base.native_packet = packet
    base.describe = describe
    base.run = run
    raise SystemExit(base.main())
