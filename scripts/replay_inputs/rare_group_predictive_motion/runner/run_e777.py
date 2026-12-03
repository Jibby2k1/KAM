"""Measure predictive movement with the same local rare-group intervention."""
import numpy as np
import torch

import run_e753 as base
from native_e716 import QUERY, _native_banks
from operator_e753 import need
from physical_e735 import capture_e735, compare_membership
from run_e769 import hold_group

ARMS = ("ordinary_energy", "rare_group_mass_locked")
FIELDS = ("forward_kl", "total_variation", "top_token_flip", "odd_logit_crosscheck")
PARENT_ODD = np.array([.7925027839715022,.16698051495907232])


def packet(model,tokens,dose):
    snapshot = capture_e735(model,tokens)
    stock = snapshot.native.stock
    banks = list(_native_banks(snapshot.native))
    z0 = stock.logits[:,QUERY].double()
    lp = z0.log_softmax(dim=-1)
    p = lp.exp()
    signed = [[],[]]
    for sign in (-1,1):
        rows = [hold_group(bank,dose,sign) for bank,_ in banks]
        for arm in range(len(ARMS)):
            delta = np.stack([mass*((item[arm]-bank.p) @ bank.values)
                              for item,(bank,mass) in zip(rows,banks,strict=True)])
            words = (stock.issued_head.double()+torch.from_numpy(delta).to(tokens.device)).float()
            _, edited, _, _ = compare_membership(snapshot,words)
            z1 = edited.logits[:,QUERY].double()
            lq = z1.log_softmax(dim=-1)
            d = z1-z0
            kl = (p*(lp-lq)).sum(dim=-1)
            identity = torch.logsumexp(lp+d,dim=-1)-(p*d).sum(dim=-1)
            need(bool((kl >= -1e-12).all()) and torch.allclose(kl,identity,atol=1e-11,rtol=1e-11),
                 "finite-predictive-kl-identity")
            tv = .5*(lq.exp()-p).abs().sum(dim=-1)
            flip = (z1.argmax(dim=-1) != z0.argmax(dim=-1)).double()
            signed[arm].append((kl.clamp_min(0),tv,flip,d-d.mean(dim=-1,keepdim=True)))
    packet = np.empty((1,len(ARMS),len(FIELDS),base.BATCH))
    for arm, (minus,plus) in enumerate(signed):
        mean = [(a+b)/2 for a,b in zip(minus[:3],plus[:3],strict=True)]
        odd = (plus[3]-minus[3]).norm(dim=-1)/(2*dose)
        packet[0,arm] = torch.stack((*mean,odd)).cpu().numpy()
    return np.zeros((len(ARMS),base.BATCH)),packet


def compare(_, data):
    measured = data[0]
    need(np.allclose(measured[:,3].mean(axis=(1,2)),PARENT_ODD,rtol=1e-11,atol=1e-11),
         "reproduce-e769-odd-response")
    x,y = measured[:,0].mean(axis=1)
    sample = np.random.Generator(np.random.PCG64(777645)).integers(0,base.GROUPS,
                                                                 size=(20_000,base.GROUPS))
    draws = 1-y[sample].mean(axis=1)/x[sample].mean(axis=1)
    interval = np.quantile(draws,[.025,.975],method="inverted_cdf").tolist()
    top5 = {}
    for key, arm in zip(ARMS,measured[:,0],strict=True):
        values = np.sort(arm.ravel())
        top5[key] = float(values[-5:].sum()/values.sum())
    return {"kl_reduction_estimate":float(1-y.mean()/x.mean()),"paired_interval":interval,
            "passes_25_percent_registered_floor":bool(interval[0]>.25),"top_five_kl_share":top5}


if __name__ == "__main__":
    inherited_run = base.run

    def run(args):
        report = inherited_run(args)
        report["status"] = "complete-pooled-predictive-redistribution"
        report["analysis"] = report.pop("paired_whole_article_ratio_intervals")
        report.pop("tangent_norm_mean")
        report.pop("tangent_by_checkpoint")
        report["e769_group_aggregate_sha256"] = (
            "a9970644f821b32dff508d50ddda3ccb877c9be4a8be77e4be6da700a8e75249")
        return report

    base.STUDY = "kam-e777-rare-group-predictive-redistribution-v1"
    base.PROTOCOL = "c45bbaa801e383ce1317c32b9fd58ca0e76f4fe53cdd657f2e70d245dfb86bd1"
    base.ARMS = ARMS
    base.DOSES = ("trained_absolute",)
    base.FIELDS = FIELDS
    base.native_packet = packet
    base.describe = compare
    base.run = run
    raise SystemExit(base.main())
