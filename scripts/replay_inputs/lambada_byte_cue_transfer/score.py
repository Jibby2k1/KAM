"""Run the fixed tiny byte-model checkpoints on sealed LAMBADA cue edits."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from run import ARMS, model
from truncate import suffix_logits

AGES = (32, 128, 512, 1024)
VIEWS = ("clean", "cue", "sham")
FIELDS = (*VIEWS, "local", "gate_clean", "gate_cue", "gate_sham")


def data(items, view):
    return np.stack([np.frombuffer(bytes.fromhex(item[view])+bytes.fromhex(item[c]), dtype=np.uint8)
                     for item in items for c in ("target","other")])


def full_score(net, rows, k, device):
    value = torch.as_tensor(rows, device=device).long()
    logits = net(value[:, :-1])[:, -k:]
    logp = logits.double().log_softmax(-1)
    return logp.gather(-1, value[:, -k:, None]).squeeze(-1).sum(-1)


def local_score(net, rows, k, device):
    value = torch.as_tensor(rows, device=device).long()
    crop = value[:, :-1].unfold(1, 16, 1)[:, -k:]
    targets = value[:, -k:]
    pos = (torch.arange(128-k+1, 129, device=device)[:, None]
           + torch.arange(-16, 0, device=device)[None, :])
    logits = suffix_logits(net, crop.reshape(-1, 16),
                           pos.expand(crop.shape).reshape(-1, 16))[:, -1]
    logp = logits.double().log_softmax(-1)
    return logp.gather(-1, targets.reshape(-1, 1)).reshape(-1, k).sum(-1)


@torch.inference_mode()
def score(net, rows, device, bank_off=False):
    names = FIELDS if bank_off else FIELDS[:4]
    out = {v: np.full((len(rows),2), np.nan) for v in names}
    by_length = {}
    for i,row in enumerate(rows):
        by_length.setdefault(len(bytes.fromhex(row["target"])), []).append(i)
    for k, ids in by_length.items():
        for j in range(0, len(ids), 48):
            batch = ids[j:j+48]
            subset = [rows[i] for i in batch]
            arrays = {v: data(subset, v) for v in VIEWS}
            assert all(value.shape == (2*len(batch),129) for value in arrays.values())
            # Both local candidates see identical actual bytes and absolute positions.
            for v, array in arrays.items():
                assert np.array_equal(array[:,-32:], arrays["clean"][:,-32:])
                out[v][batch] = full_score(net,array,k,device).cpu().numpy().reshape(-1,2)
            result = local_score(net,arrays["clean"],k,device).cpu().numpy().reshape(-1,2)
            out["local"][batch] = result
            if j == 0:
                for view in ("cue","sham"):
                    alt = local_score(net,arrays[view],k,device).cpu().numpy().reshape(-1,2)
                    assert np.array_equal(result, alt)
            if bank_off:
                gates = [layer.gate.logit for layer in net.memory_layers]
                saved = [p.clone() for p in gates]
                try:
                    for gate in gates:
                        gate.zero_()
                    for view,array in arrays.items():
                        out["gate_"+view][batch] = full_score(net,array,k,device).cpu().numpy().reshape(-1,2)
                finally:
                    for gate, old in zip(gates,saved,strict=True):
                        gate.copy_(old)
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def main(stage, history, seed):
    manifest=json.loads((stage/"source.safe.json").read_text())
    payload=(stage/"private-wire.json").read_bytes()
    assert sha256(payload).hexdigest() == manifest["wire_sha256"] and manifest["minimum_cohort_passed"]
    rows=json.loads(payload)
    assert len(rows)==manifest["eligible_rows"]
    fit_dir=history/"rows"/str(seed)
    fit=json.loads((fit_dir/"fit.safe.json").read_text())
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    device=torch.device("cuda")
    output={}
    for arm in ARMS:
        net=model(arm,seed).to(device).eval()
        for age in AGES:
            state=torch.load(fit_dir/f"{arm}-{age}.pt",weights_only=True,map_location="cpu")
            assert (state["arm"],state["seed"],state["step"],state["train_sha256"]) == (
                arm, seed, age, fit["train_sha256"])
            net.load_state_dict(state["weights"])
            scores=score(net,rows,device,age==1024 and arm.startswith("kam"))
            output.update({f"{arm}:{age}:{v}": x for v,x in scores.items()})
    output["wire_sha256"]=manifest["wire_sha256"]
    out=stage/f"private-{seed}.npz"
    np.savez_compressed(out,**output)
    print(f"Fixed model replay and exact local invariance passed for {len(rows)} rows.")


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    p.add_argument("history",type=Path)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    main(a.stage,a.history,a.seed)
