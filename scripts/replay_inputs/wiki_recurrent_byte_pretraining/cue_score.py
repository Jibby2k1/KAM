"""Replay matched older-cue interventions and state transplants by held article."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from byte_model import AGES, ARCH, FRONTS, SEEDS, WIDTH, suffix_logits
from driver import load_model, token_losses
from raw_base import amp, atomic_json

VIEWS = ("clean", "cue", "sham")
PATCH_NAMES = ("restore", "restore_earlier", "remove", "remove_earlier")
PROBE_AGES = (256,1024,4096)


def tensor(x, device):
    return torch.from_numpy(x).to(device).long()


def measured(net, rows, k, device, *, capture=False, patch=None):
    front = net.token_embedding
    front.capture, front.patch = capture, patch
    try:
        with amp(device):
            logits = net(rows[:, :-1])[:, -k:]
        losses = token_losses(logits, rows[:, -k:])
        states = front.contribution[:, -k:].clone() if capture else None
        return losses, states
    finally:
        front.capture, front.patch, front.contribution = False, None, None


def short_loss(net, rows, k, device):
    x = rows[:, :-1].unfold(1, 16, 1)[:, -k:]
    positions = torch.arange(WIDTH-k+1, WIDTH+1, device=device)[:, None] + torch.arange(-16,0,device=device)
    with amp(device):
        d = suffix_logits(net, x.reshape(-1,16), positions.expand(x.shape).reshape(-1,16))[:, -1]
    return token_losses(d.reshape(len(rows), k, -1), rows[:, -k:])


@torch.inference_mode()
def measure(net, wire, device, front, patches):
    count = len(wire["lengths"])
    names = (*VIEWS,"local16","cue_distance","sham_distance","state_norm")
    if patches:
        names = (*names,*PATCH_NAMES)
    sums = {name:np.full(count,np.nan) for name in names}
    first = {name:np.full(count,np.nan) for name in (*VIEWS,"local16",*(PATCH_NAMES if patches else ()))}
    for k in sorted(set(wire["lengths"].tolist())):
        groups = np.flatnonzero(wire["lengths"]==k)
        for offset in range(0,len(groups),48):
            indices = groups[offset:offset+48]
            rows = {name:tensor(wire[name][indices],device) for name in VIEWS}
            for name in ("cue","sham"):
                assert torch.equal(rows[name][:,-k-17:], rows["clean"][:,-k-17:])
            values,states = {},{}
            for name, row in rows.items():
                values[name],states[name] = measured(net,row,k,device,capture=True)
            values["local16"] = short_loss(net, rows["clean"], k, device)
            if not offset:
                for name in ("cue","sham"):
                    assert torch.equal(values["local16"],short_loss(net,rows[name],k,device))
            position = torch.arange(WIDTH-k,WIDTH,device=device)
            if patches:
                for key, row, v, at in (("restore","cue","clean",position),
                                         ("restore_earlier","cue","clean",position-17),
                                         ("remove","clean","cue",position),
                                         ("remove_earlier","clean","cue",position-17)):
                    values[key],_ = measured(net,rows[row],k,device,patch=(at,states[v]))
            for name, value in values.items():
                sums[name][indices] = value.double().sum(-1).cpu().numpy()
                first[name][indices] = value[:,0].double().cpu().numpy()
            for name in ("cue","sham"):
                change = torch.linalg.vector_norm(states[name].float()-states["clean"].float(),dim=-1)
                if front != "recurrent":
                    assert (change == 0).all()
                sums[f"{name}_distance"][indices] = change.double().sum(-1).cpu().numpy()
            norms = torch.linalg.vector_norm(states["clean"].float(),dim=-1)
            sums["state_norm"][indices] = norms.double().sum(-1).cpu().numpy()
    assert all(np.isfinite(v).all() for v in (*sums.values(),*first.values()))
    return sums, first


def aggregate(wire, words, bytes_first):
    groups, inverse = np.unique(wire["groups"],return_inverse=True)
    targets = np.bincount(inverse,weights=wire["lengths"]).astype(int)
    return {"targets":targets.tolist(),"words":np.bincount(inverse).tolist(),
            "sum_per_article":{k:np.bincount(inverse,weights=v).tolist() for k,v in words.items()},
            "first_byte_sum_per_article":{k:np.bincount(inverse,weights=v).tolist() for k,v in bytes_first.items()}}


def run(cues, root, seed, front, device, short):
    manifest = json.loads((cues/"cue.safe.json").read_text())
    source = root / str(seed) / front
    fit = json.loads((source/"fit.safe.json").read_text())
    assert manifest["tape_sha256"] == fit["tape_sha256"]
    native = {}
    for role,v in manifest["roles"].items():
        path = cues/f"{role}.npz"
        assert sha256(path.read_bytes()).hexdigest()==v["wire_sha256"]
        with np.load(path,allow_pickle=False) as fp:
            data = {k:fp[k] for k in fp.files}
        assert len(data["lengths"]) == v["items"] and len(np.unique(data["groups"]))==v["groups"]
        if v["items"]:
            native[role] = data
    out = {}
    for arm in ARCH:
        timeline = {}
        for age in (0,1,3) if short else AGES:
            net = load_model(source,seed,front,arm,age,fit,device)
            scores = {}
            for role,wire in native.items():
                values,first = measure(net,wire,device,front,patches=age in PROBE_AGES or (short and age==3))
                scores[role] = aggregate(wire,values,first)
            timeline[age] = scores
        out[arm] = timeline
    atomic_json(source/"cue.safe.json",{"tape_sha256":fit["tape_sha256"],"source":manifest["roles"],"arms":out})


def fixture(front):
    sample = np.random.default_rng(319413).integers(0,256,(3,129),dtype=np.uint8)
    change = sample.copy()
    sham = sample.copy()
    change[:,30] ^= 1
    sham[:,35] ^= 1
    wire = {"lengths":np.array([5,6,6],dtype=np.uint8),"groups":np.array([0,1,1],dtype=np.int32),
            "distances":np.array([89,89,89],dtype=np.uint8),"clean":sample,"cue":change,"sham":sham}
    device = torch.device("cpu")
    torch.set_num_threads(1)
    from byte_model import build
    net = build(SEEDS[0],"dot",front).eval()
    with torch.no_grad():
        net.token_embedding.project.weight.normal_(0., .2)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        sums, first = measure(net,wire,device,front,patches=True)
    result = aggregate(wire,sums,first)
    assert result["targets"]==[5,12] and result["words"]==[1,2]
    assert set(PATCH_NAMES) <= set(result["sum_per_article"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cues",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("front",choices=FRONTS)
    p.add_argument("--fixture",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.fixture:
        fixture(a.front)
    else:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            run(a.cues,a.root,a.seed,a.front,torch.device("cuda"),False)
