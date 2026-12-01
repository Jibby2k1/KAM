#!/usr/bin/env python3
"""Diagnose a held-out delayed-copy failure using position-only interventions."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from kam.transformer.positional_controls import TranslatedSinusoid
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ARMS,LONG_WIDTH,OPTIONS,PANEL,SEEDS,STEPS,WIDTH,build_panel,extract,file_hash,model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld04-mixed-copy-phase-transfer-v1"
WIDTH_DELTA=LONG_WIDTH-WIDTH


@torch.inference_mode()
def accuracy(net, x, y):
    features = torch.cat([net(batch)[:,-1,:OPTIONS].log_softmax(-1) for batch in x.split(64)])
    hit = features.argmax(1).cpu().numpy()==y
    loss = -features.cpu().numpy()[np.arange(len(y)),y]
    return hit,loss


def run(fits, output):
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(1)
    source = fits/"manifest.json"
    lock = read(source)
    device = torch.device("cuda")
    short, long = [build_panel("test",w,lock,device)[0][1] for w in (WIDTH,LONG_WIDTH)]
    xs,ys = short
    xl,yl = long
    tail = torch.cat((xl[:,:1],xl[:,-(WIDTH-1):]),1)
    for x,y in ((xs,ys),(xl,yl),(tail,yl)):
        assert [extract(t,1) for t in x.cpu().numpy()] == y.tolist()
    choices = {"native-48":short,"shifted-48":short,"native-80":long,
               "aligned-80":long,"preserved-marker-tail-48":(tail,yl)}
    parent, rows = {},{}
    start=perf_counter()
    for arm in ARMS:
        rows[arm] = {}
        for seed in SEEDS:
            run_dir = fits/f"{arm}-{seed}"
            file = run_dir/"outcome.json"
            archived = read(file)
            ckpt = run_dir/f"{STEPS}.pt"
            assert archived["manifest_sha256"]==file_hash(source)
            assert file_hash(ckpt)==archived["trace"][str(STEPS)]["checkpoint_sha256"]
            parent[f"{arm}-{seed}"]=file_hash(file)
            net = model(seed,arm,device)
            net.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["model"])
            native = net.position
            offset = TranslatedSinusoid(net.config.d_model,minimum=-WIDTH_DELTA,maximum=LONG_WIDTH+WIDTH_DELTA).to(device)
            assert torch.equal(native.table,offset.table[WIDTH_DELTA:WIDTH_DELTA+LONG_WIDTH])
            result={}
            for name,(x,y) in choices.items():
                if name in ("shifted-48","aligned-80"):
                    offset.offset=WIDTH_DELTA if name=="shifted-48" else -WIDTH_DELTA
                    net.position=offset
                else:
                    net.position=native
                valid, loss = accuracy(net,x,y)
                if name.startswith("native"):
                    before = archived["test"][str(x.size(1))]["delayed-copy"]
                    assert np.array_equal(valid,before["right"])
                    assert np.allclose(loss,before["loss"],rtol=2e-6,atol=2e-6)
                result[name] = {"accuracy":float(valid.mean()),"nll":float(loss.mean()),"right":valid.tolist()}
            rows[arm][str(seed)]=result
    seconds=perf_counter()-start
    rng = np.random.default_rng(661821)
    draw = rng.integers(PANEL,size=(10000,PANEL))
    comparisons = {}
    for arm,outcomes in rows.items():
        contrasts=(("aligned-80","native-80"),("preserved-marker-tail-48","native-80"),("shifted-48","native-48"))
        data = {}
        for a,b in contrasts:
            paired = np.asarray([np.asarray(out[a]["right"],dtype=float)-out[b]["right"] for out in outcomes.values()])
            results = {"delta":float(paired.mean()),"interval":np.quantile(paired.mean(0)[draw].mean(1),[.025,.975]).tolist(),
                       "by_seed":paired.mean(1).tolist()}
            data[a+"_minus_"+b] = results
        comparisons[arm]=data
    write_json(output,{"protocol":PROTOCOL,"source_sha256":file_hash(Path(__file__)),"parent_sha256":file_hash(source),
                       "fit_receipts_sha256":parent,"test_rows":PANEL,"exact_source_token_preserved":True,
                       "recorded_native_predictions_agree":True,"results":rows,"comparisons":comparisons,
                       "gpu":torch.cuda.get_device_name(),"seconds":seconds})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fits",type=Path)
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    run(a.fits,a.output)
