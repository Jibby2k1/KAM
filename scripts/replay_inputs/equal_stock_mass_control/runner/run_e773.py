"""Same-stock-mass group comparison using a fractional top-stock boundary."""
import numpy as np
import torch

import run_e753 as base
import run_e769 as parent
from native_e716 import QUERY, _native_banks
from operator_e753 import need
from physical_e735 import capture_e735, compare_membership

ARMS = ("ordinary_energy", "rare_group_mass_locked", "equal_mass_high_stock_locked")
EXPECTED = np.array([.7925027839715022,.16698051495907232])
FIELDS = parent.FIELDS
original = parent.hold_group


def control(bank, dose, sign):
    q, rare_r, (live_g, stock_g), present, err = original(bank,dose,sign)
    if not present:
        return q,rare_r,q,(live_g,stock_g,0.),present,err
    stock = bank.p
    order = np.argsort(-stock,kind="stable")
    previous = np.concatenate(([0.],np.cumsum(stock[order])[:-1]))
    shares = np.empty_like(stock)
    shares[order] = np.clip((stock_g-previous)/stock[order],0.,1.)
    mass = float(stock @ shares)
    complement = 1 - shares
    live = float(q @ shares)
    live_other = float(q @ complement)
    need(abs(mass-stock_g)<2e-13 and live>0 and live_other>0,"exact-matched-stock-mass")
    cond_group,cond_other = q*shares/live,q*complement/live_other
    high_r = mass*cond_group+float(stock @ complement)*cond_other
    expected = (live-mass) * ((cond_group-cond_other) @ bank.values)
    gap = np.max(np.abs((q-high_r) @ bank.values-expected))
    need(gap < 1e-12*max(1.,np.max(np.abs(bank.values)))
         and abs(high_r.sum()-1)<2e-13,"fractional-group-write-identity")
    return q,rare_r,high_r,(live_g,stock_g,mass),present,max(err,float(gap))


def packet(model, tokens, dose):
    snapshot = capture_e735(model,tokens)
    capture = snapshot.native
    stock = capture.stock
    banks = list(_native_banks(capture))
    results = np.empty((1,len(ARMS),len(FIELDS),base.BATCH))
    errors = np.zeros((len(ARMS),base.BATCH))
    measures = [[] for _ in ARMS]
    for sign in (-1,1):
        views = [control(bank,dose,sign) for bank,_ in banks]
        valid = np.asarray([v[4] for v in views],dtype=bool)
        for arm in range(len(ARMS)):
            delta = np.stack([mass*((view[arm]-bank.p) @ bank.values)
                              for view,(bank,mass) in zip(views,banks,strict=True)])
            words = (stock.issued_head.double()+torch.from_numpy(delta).to(tokens.device)).float()
            _, locked, _, _ = compare_membership(snapshot,words)
            logits = locked.logits[:,QUERY].double()-stock.logits[:,QUERY].double()
            logits = logits-logits.mean(dim=-1,keepdim=True)
            w = locked.attention_output[:,QUERY].double()-stock.attention_output[:,QUERY].double()
            measures[arm].append((logits,w,np.asarray([v[3][arm] for v in views])))
            errors[arm] = np.maximum(errors[arm], [v[5] for v in views])
    for arm, ((a_l,a_w,a_m),(b_l,b_w,b_m)) in enumerate(measures):
        results[0,arm] = np.stack(((b_l-a_l).norm(dim=-1).cpu().numpy()/(2*dose),
                                   (b_l+a_l).norm(dim=-1).cpu().numpy()/(2*dose),
                                   (b_w-a_w).norm(dim=-1).cpu().numpy()/(2*dose),
                                   (b_w+a_w).norm(dim=-1).cpu().numpy()/(2*dose),
                                   np.maximum(a_m,b_m),valid))
    need(np.isfinite(results).all(), "finite-mass-lock-execution")
    return errors,results


def compare(errors,data):
    responses = data[0,:,0]
    got = responses[:2].mean(axis=(1,2))
    need(np.allclose(got,EXPECTED,rtol=1e-11,atol=1e-11),"repeat-e769-declared-parent")
    sample = np.random.Generator(np.random.PCG64(773917)).integers(0,base.GROUPS,
                                                                 size=(20_000,base.GROUPS))
    stock, rare, high = responses.mean(axis=1)
    contrasts = {"high_minus_rare_pinned_odd_slope": (high-rare).mean(),
                 "high_fractional_reduction_from_ordinary": 1-high.mean()/stock.mean()}
    draws = [(high[sample]-rare[sample]).mean(axis=1),
             1-high[sample].mean(axis=1)/stock[sample].mean(axis=1)]
    summary = {label:{"mean":float(point),
                      "interval":np.quantile(draw,[.025,.975],method="inverted_cdf").tolist()}
               for (label,point),draw in zip(contrasts.items(),draws,strict=True)}
    summary["matched_mass_control_differs"] = (
        summary["high_minus_rare_pinned_odd_slope"]["interval"][0] > 0.)
    summary["max_pre_ov_group_identity_error"] = float(errors.max())
    return summary


if __name__ == "__main__":
    inherited_run = base.run

    def run(args):
        report = inherited_run(args)
        report["status"] = "complete-pooled-equal-stock-group-control"
        report["analysis"] = report.pop("paired_whole_article_ratio_intervals")
        report.pop("tangent_norm_mean")
        report.pop("tangent_by_checkpoint")
        report["e769_group_aggregate_sha256"] = (
            "a9970644f821b32dff508d50ddda3ccb877c9be4a8be77e4be6da700a8e75249")
        return report

    base.STUDY = "kam-e773-equal-stock-mass-control-v1"
    base.PROTOCOL = "7e0172b6f835125f473a67bc66be77e16026d8d80c868a907c59210ce6297cc3"
    base.ARMS = ARMS
    base.DOSES = ("trained_absolute",)
    base.FIELDS = FIELDS
    base.native_packet = packet
    base.describe = compare
    base.run = run
    raise SystemExit(base.main())
