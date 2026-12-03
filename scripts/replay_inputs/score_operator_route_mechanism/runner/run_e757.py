"""Paired stock-membership replay of the E753 fitted-dose physical contrast."""
import numpy as np
import torch

import run_e753 as base
from native_e716 import QUERY, _native_banks, _probability, component_scores
from operator_e753 import ARMS, need, principal_roles
from physical_e735 import capture_e735, compare_membership
from write_geometry_e729 import affine_chart

EXPECTED_LIVE = np.array([1.4394496251779367, .5511955082067379, .8216825075510958])
FIELDS = ("live_odd", "locked_odd", "intervention_odd", "live_even", "locked_even",
          "membership_changed", "live_odd_squared", "locked_odd_squared",
          "intervention_odd_squared", "interaction_squared")


def packet(model, tokens, dose):
    snapshot = capture_e735(model, tokens)
    capture = snapshot.native
    stock = capture.stock
    projection = capture.head_projection.detach().cpu().numpy()
    directions = []
    tangents = []
    for bank, mass in _native_banks(capture):
        component = component_scores(bank)
        need(component.components[1] is not None and component.key_affine_rank is not None,
             "membership-input-energy-and-rank")
        chart = affine_chart(bank.keys, bank.p, component.key_affine_rank)
        score, tangent = principal_roles(bank.keys, bank.p, bank.values, projection, mass,
                                         chart, component.components[1])
        directions.append((score, bank, mass))
        tangents.append(tangent)
    result = np.empty((1, len(ARMS), len(FIELDS), base.BATCH))
    for arm in range(len(ARMS)):
        signed = []
        for sign in (-1, 1):
            deltas = np.stack([mass * ((_probability(bank.score + sign*dose*score[arm]) - bank.p)
                                       @ bank.values) for score, bank, mass in directions])
            head_words = (stock.issued_head.double() + torch.from_numpy(deltas).to(tokens.device)).float()
            live, locked, _, unchanged = compare_membership(snapshot, head_words)
            logits = [current.logits[:, QUERY].double() - stock.logits[:, QUERY].double()
                      for current in (live, locked)]
            centered = [array - array.mean(dim=-1, keepdim=True) for array in logits]
            signed.append((*centered, ~unchanged))
        (minus_live, minus_lock, minus_r), (plus_live, plus_lock, plus_r) = signed
        live = (plus_live - minus_live) / (2*dose)
        lock = (plus_lock - minus_lock) / (2*dose)
        change = live - lock
        live_square, lock_square, change_square = [value.square().sum(dim=-1)
                                                  for value in (live, lock, change)]
        interaction = 2 * (lock * change).sum(dim=-1)
        need(torch.allclose(live_square, lock_square + change_square + interaction,
                            rtol=1e-12, atol=1e-12), "odd-vector-squared-decomposition")
        even_live = (plus_live + minus_live).norm(dim=-1)/(2*dose)
        even_lock = (plus_lock + minus_lock).norm(dim=-1)/(2*dose)
        measures = (live_square.sqrt(), lock_square.sqrt(), change_square.sqrt(), even_live, even_lock,
                    torch.from_numpy(plus_r | minus_r).to(tokens.device, dtype=torch.float64),
                    live_square, lock_square, change_square, interaction)
        result[0, arm] = torch.stack(measures).cpu().numpy()
    return np.stack(tangents, axis=1), result


def compare(tangent, data):
    values = data[0]
    got = values[:, 0].mean(axis=(1,2))
    need(np.allclose(got, EXPECTED_LIVE, rtol=1e-11, atol=1e-11), "e753-live-parent-reproduction")
    dense = [i for i, spec in enumerate(base.MODELS) if spec[1] == "T-WIDE"]
    routed = [i for i, spec in enumerate(base.MODELS) if spec[1] == "T-KAM-F"]
    need(len(dense) == len(routed) == 3 and (values[:, 5, dense] == 0).all()
         and (values[:, 2, dense] == 0).all() and (values[:, 2][values[:, 5] == 0] == 0).all(),
         "unchanged-and-no-memory-lock-zero")
    indices = np.random.Generator(np.random.PCG64(757403)).integers(0,base.GROUPS,size=(20_000,base.GROUPS))
    reports = {}
    for name, idx in (("all", list(range(6))), ("routed", routed), ("no_memory", dense)):
        delta = values[2] - values[1]
        arms = {"live_energy_excess":delta[0, idx], "locked_energy_excess":delta[1, idx],
                "membership_interaction":(delta[0] - delta[1])[idx]}
        reports[name] = {}
        for outcome, matrix in arms.items():
            item = matrix.mean(axis=0)
            reports[name][outcome] = {"mean":float(item.mean()),
                                      "interval":np.quantile(item[indices].mean(axis=1),[.025,.975],
                                                            method="inverted_cdf").tolist()}
    tails = {}
    for a, name in enumerate(ARMS):
        tails[name] = {}
        for lane, field in (("live",0),("locked",1)):
            samples = np.sort(values[a,field].ravel())
            tails[name][lane] = {
                "median": float(np.median(samples)),
                "p99": float(np.quantile(samples,.99,method="inverted_cdf")),
                "top_five_share": float(samples[-5:].sum()/samples.sum()),
            }
    return {"contrasts_by_roster":reports,"upper_tail_by_arm":tails,
            "parent_live_mean_reproduced":True,"no_memory_and_unswitched_zero_exact":True}


if __name__ == "__main__":
    inherited_run = base.run

    def run(args):
        report = inherited_run(args)
        report["membership_analysis"] = report.pop("paired_whole_article_ratio_intervals")
        report["status"] = "complete-pooled-fitted-dose-route-mechanism"
        report["parent_e753_aggregate_sha256"] = (
            "65291b25cdaa7782778a023d1698f4003f0297d977add588d96a3fbca53566ee")
        return report

    base.STUDY = "kam-e757-fitted-dose-route-mechanism-v1"
    base.PROTOCOL = "58473e9a6120e9aff9311a3bc1f00f38bcaf574d2d3e15670391a2b0bc338e11"
    base.DOSES = ("trained_absolute",)
    base.FIELDS = FIELDS
    base.native_packet = packet
    base.describe = compare
    base.run = run
    raise SystemExit(base.main())
