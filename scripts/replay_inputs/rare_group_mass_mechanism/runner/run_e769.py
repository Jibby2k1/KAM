"""Owner-local probability mass intervention with exact within-group controls."""
import numpy as np
import torch

import run_e753 as base
from native_e716 import QUERY, _native_banks, _probability, component_scores
from operator_e753 import need, normalized
from physical_e735 import capture_e735, compare_membership

ARMS = ("ordinary_energy", "rare_group_mass_locked")
FIELDS = ("odd_centered_terminal","even_centered_terminal","odd_write",
          "even_write","peak_rare_mass","rare_group_present")
EXPECTED_LOCK = .7925027839715022


def hold_group(bank, dose, sign):
    p = bank.p
    raw = component_scores(bank)
    need(raw.components[1] is not None, "energy-direction-defined")
    energy = normalized(raw.components[1], p/p.sum())
    q = _probability(bank.score + sign*dose*energy)
    rare = p < .1/len(p)
    stock_mass, live_mass = p[rare].sum(),q[rare].sum()
    if not rare.any():
        return q,q,(0.,0.),False,0.
    major = ~rare
    need(stock_mass > 0 and p[major].sum() > 0 and live_mass > 0 and q[major].sum() > 0,
         "nondegenerate-group-masses")
    r = np.empty_like(q)
    q_g = q[rare]/live_mass
    q_c = q[major]/q[major].sum()
    r[rare] = stock_mass * q_g
    r[major] = p[major].sum() * q_c
    need(abs(r.sum()-1) < 2e-13 and abs(r[rare].sum()-stock_mass) < 2e-13
         and np.max(np.abs(r[rare]/r[rare].sum()-q_g)) < 2e-13
         and np.max(np.abs(r[major]/r[major].sum()-q_c)) < 2e-13, "group-conditional-invariance")
    write = (q-r) @ bank.values
    identity = (live_mass-stock_mass) * (q_g @ bank.values[rare] - q_c @ bank.values[major])
    error = np.max(np.abs(write-identity))
    need(error < 1e-12 * max(1.,np.max(np.abs(bank.values))), "group-write-decomposition")
    return q,r,(float(live_mass),float(stock_mass)),True,float(error)


def packet(model, tokens, dose):
    snapshot = capture_e735(model,tokens)
    capture = snapshot.native
    stock = capture.stock
    banks = list(_native_banks(capture))
    results = np.empty((1,len(ARMS),len(FIELDS),base.BATCH))
    errors = np.zeros((len(ARMS),base.BATCH))
    measures = [[],[]]
    for sign in (-1,1):
        views = [hold_group(bank,dose,sign) for bank,_ in banks]
        valid = np.asarray([v[3] for v in views],dtype=bool)
        for arm in range(len(ARMS)):
            delta = np.stack([mass*((view[arm]-bank.p) @ bank.values)
                              for view,(bank,mass) in zip(views,banks,strict=True)])
            words = (stock.issued_head.double()+torch.from_numpy(delta).to(tokens.device)).float()
            _, locked, _, _ = compare_membership(snapshot,words)
            logits = locked.logits[:,QUERY].double()-stock.logits[:,QUERY].double()
            logits = logits-logits.mean(dim=-1,keepdim=True)
            w = locked.attention_output[:,QUERY].double()-stock.attention_output[:,QUERY].double()
            measures[arm].append((logits,w,np.asarray([v[2][arm] for v in views])))
            errors[arm] = np.maximum(errors[arm], [v[4] for v in views])
    for arm, ((a_l,a_w,a_m),(b_l,b_w,b_m)) in enumerate(measures):
        results[0,arm] = np.stack(((b_l-a_l).norm(dim=-1).cpu().numpy()/(2*dose),
                                   (b_l+a_l).norm(dim=-1).cpu().numpy()/(2*dose),
                                   (b_w-a_w).norm(dim=-1).cpu().numpy()/(2*dose),
                                   (b_w+a_w).norm(dim=-1).cpu().numpy()/(2*dose),
                                   np.maximum(a_m,b_m),valid))
    need(np.isfinite(results).all(), "finite-mass-lock-execution")
    return errors,results


def compare(errors,data):
    array = data[0]
    need(abs(array[0,0].mean()-EXPECTED_LOCK)<1e-11,"repeat-original-density-lock")
    x,y = array[:,0].mean(axis=1)
    sample = np.random.Generator(np.random.PCG64(769805)).integers(0,base.GROUPS,
                                                                 size=(20_000,base.GROUPS))
    draws = 1-y[sample].mean(axis=1)/x[sample].mean(axis=1)
    interval = np.quantile(draws,[.025,.975],method="inverted_cdf").tolist()
    pooled = {"reduction_mean":float(1-y.mean()/x.mean()),"interval":interval,
              "passes_25_percent_registered_floor":bool(interval[0] > .25)}
    tails = {}
    for name, view in zip(ARMS,array[:,0],strict=True):
        values = np.sort(view.ravel())
        tails[name] = {"median":float(np.median(values)),
                       "top_five_share":float(values[-5:].sum()/values.sum())}
    return {"primary_odd_terminal_fractional_reduction":pooled,"upper_tail":tails,
            "max_pre_ov_group_identity_error":float(errors.max())}


if __name__ == "__main__":
    inherited_run = base.run

    def run(args):
        report = inherited_run(args)
        report["status"] = "complete-pooled-rare-group-mass-intervention"
        report["analysis"] = report.pop("paired_whole_article_ratio_intervals")
        report.pop("tangent_norm_mean")
        report.pop("tangent_by_checkpoint")
        report["e757_membership_aggregate_sha256"] = (
            "733a29c281da4fca1d731186e0caabb892fd202961e96465248f39d352b40a2b")
        return report

    base.STUDY = "kam-e769-rare-group-mass-intervention-v1"
    base.PROTOCOL = "6222978938bbbcef899d94322437c7542bd1579ccc32608a85754512fbb0c772"
    base.ARMS = ARMS
    base.DOSES = ("trained_absolute",)
    base.FIELDS = FIELDS
    base.native_packet = packet
    base.describe = compare
    base.run = run
    raise SystemExit(base.main())
