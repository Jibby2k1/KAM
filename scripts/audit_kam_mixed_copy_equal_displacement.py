#!/usr/bin/env python3
"""Confirm the copy subspace effect at identical per-input displacement across models."""

import argparse
from pathlib import Path

import numpy as np
import torch

from analyze_kam_mixed_representations import collect, probe_fit
from kam.transformer.positional_controls import TranslatedSinusoid
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import OPTIONS, PANEL, SEEDS, STEPS, WIDTH, bundle_hash, extract, file_hash, generate, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld02-copy-equal-displacement-v1"
ARMS = ("K1", "T1")
WIDTHS = (48, 80)
RANDOM_BASES = 4


def population(stage, width):
    origin, split = {"development": (790019, 1991), "test": (790021, 2039)}[stage]
    x,y = generate(origin, split, PANEL, width)[1]
    assert [extract(row,1) for row in x] == y.tolist()
    return torch.tensor(x,dtype=torch.long), y, bundle_hash(x,y)


@torch.inference_mode()
def output(net, h, target):
    x = torch.as_tensor(h,dtype=net.lm_head.weight.dtype)
    y = torch.as_tensor(target,dtype=torch.long)
    z = net.lm_head(net.final_norm(x))[:, :OPTIONS].log_softmax(-1)
    return -z[torch.arange(len(y)),y].double().numpy(), (z.argmax(-1)==y).numpy()


def vector_in(z, basis):
    return (z@basis)@basis.T


def resized(delta, target):
    n = np.linalg.norm(delta,axis=1)
    assert np.min(n)>0
    out = delta*(target/n)[:,None]
    np.testing.assert_allclose(np.linalg.norm(out,axis=1),target,rtol=1e-12,atol=1e-12)
    return out


def load(fits,seed,arm, width):
    path = fits/f"{arm}-{seed}"
    receipt = read(path/"outcome.json")
    parent = fits/"manifest.json"
    assert receipt["manifest_sha256"] == file_hash(parent)
    saved = path/f"{STEPS}.pt"
    assert file_hash(saved) == receipt["trace"][str(STEPS)]["checkpoint_sha256"]
    checkpoint = torch.load(saved,map_location="cpu",weights_only=True)
    net = model(seed,arm,"cpu")
    net.load_state_dict(checkpoint["model"])
    if width > WIDTH:
        phase = TranslatedSinusoid(net.config.d_model, minimum=WIDTH-width, maximum=width+16)
        assert torch.equal(net.position.table, phase.table[width-WIDTH:width-WIDTH+len(net.position.table)])
        phase.offset=WIDTH-width
        net.position=phase
    return net, file_hash(saved)


def run(fits, work, summary):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    root = read(fits/"manifest.json")
    out = {}
    widths = {}
    work.mkdir(parents=True,exist_ok=True)
    seen = {v for p in root["heldout_hashes"].values() for panel in p.values() for v in panel.values()}
    cases = {}
    for w in WIDTHS:
        cases[w] = {part:population(part,w) for part in ("development","test")}
        widths[str(w)] = {part: row[-1] for part,row in cases[w].items()}
    signatures = [v for x in widths.values() for v in x.values()]
    assert len(set(signatures)) == len(signatures) and not set(signatures).intersection(seen)
    for seed in SEEDS:
        by_seed = {}
        for width, cohort in cases.items():
            dev, yd, _ = cohort["development"]
            test, yt, _ = cohort["test"]
            fits_by_arm = {}
            for arm in ARMS:
                net, identity = load(fits,seed,arm,width)
                z = collect(net,dev)[0]["1-memory"]
                h, logits = collect(net,test)
                held = h["1-memory"]
                baseline, right = output(net,held,yt)
                np.testing.assert_allclose(baseline,-logits[np.arange(len(yt)),yt],rtol=2e-5,atol=2e-5)
                c,coef,_ = probe_fit(z,np.eye(OPTIONS)[yd])
                basis = np.linalg.svd(coef,full_matrices=False)[0][:,:OPTIONS-1]
                p = vector_in(held-c,basis)
                fits_by_arm[arm] = (net,identity,held,held-c,p,baseline,right)
            magnitude = np.min([np.linalg.norm(r[4],axis=1) for r in fits_by_arm.values()],axis=0)
            prng = np.random.default_rng(seed+width+2353)
            directions = [np.linalg.qr(prng.standard_normal((fits_by_arm["K1"][2].shape[1],OPTIONS-1)))[0]
                          for _ in range(RANDOM_BASES)]
            result = {"mean_common_displacement":float(magnitude.mean()), "minimum_common_displacement":float(magnitude.min())}
            for arm, (net,identity,held,centered,probe,baseline,right) in fits_by_arm.items():
                ablation, _ = output(net,held-resized(probe,magnitude),yt)
                neutral = np.stack([output(net,held-resized(vector_in(centered,r),magnitude),yt)[0] for r in directions])
                result[arm] = {
                    "pointwise_probe_minus_random":(ablation-neutral.mean(0)).tolist(),
                    "random_average_nll":float(neutral.mean()),"probe_nll":float(ablation.mean()),
                    "intact_nll":float(baseline.mean()),"intact_accuracy":float(right.mean()),"checkpoint_sha256":identity,
                }
            by_seed[str(width)] = result
        receipt = work/f"ld-copy-equal-{seed}.json"
        write_json(receipt,{"protocol":PROTOCOL,"seed":seed,"panels":widths,"result":by_seed,
                            "source_sha256":file_hash(Path(__file__)),"fit_manifest_sha256":file_hash(fits/"manifest.json")})
        out[seed] = (receipt,by_seed)

    draw = np.random.default_rng(790183).integers(PANEL,size=(10000,PANEL))
    def estimate(x):
        return {"delta":float(x.mean()),"ci95":np.quantile(x.mean(0)[draw].mean(1),[.025,.975]).tolist(),
                "per_seed":x.mean(1).tolist()}
    both = {}
    for width in map(str,WIDTHS):
        selected = [r[width] for _,r in out.values()]
        arm = {a:np.array([item[a]["pointwise_probe_minus_random"] for item in selected]) for a in ARMS}
        both[width] = {a:estimate(x) for a,x in arm.items()}
        both[width]["K1_minus_T1"] = estimate(arm["K1"]-arm["T1"])
        both[width]["intact_accuracy"] = {a:[item[a]["intact_accuracy"] for item in selected] for a in ARMS}
        both[width]["common_mean_l2"] = [r["mean_common_displacement"] for r in selected]
    write_json(summary,{"protocol":PROTOCOL,"heldout":widths,"results":both,
                        "raw_sha256":{p.stem:file_hash(p) for p,_ in out.values()},"role":"fresh copy-panel replay",
                        "width_80_uses_same_inputs_with_aligned_position_origin":True,
                        "same_l2_per_example_across_arms_verified":True,"four_random_directions_per_seed":True,
                        "device":"CPU", "interval_conditional_on_original_three_seed_pairs":True})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("fits","work","summary"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    run(a.fits,a.work,a.summary)
