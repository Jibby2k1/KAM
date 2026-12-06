"""Compare matched level, paired change, and incorrect-pair residual regression."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import archived
from fit_stronger import read, sha, write
from predict_causal_state import BLOCKS, D, DEV, DOSES, RANK, TRAIN, features, infer
from replay_stronger_teacher_span import derangement
from replay_teacher_compression import metric_factor
from stronger_receiver import native_states
from trace_causal_order import batches, block_layouts, reverse_earlier_tokens

MODES = ("level", "paired", "incorrect")
PAIR_WEIGHT = 0.25


def rotate_earlier_tokens(text):
    prefix, suffix = text[:, :-257], text[:, -257:]
    blocks = [block.roll(max(1, block.size(1)//3), dims=1)
              for block in prefix.tensor_split(BLOCKS, dim=1)]
    return torch.cat((*blocks, suffix), dim=1)


def paired_ridge(features_0, features_1, target_0, target_1, replacement):
    x = torch.cat((features_0, features_1)).flatten(0,1).double()
    y = torch.cat((target_0, target_1)).flatten(0,1).double()
    center = x.mean(0)
    spread = x.std(0,unbiased=False).clamp_min(1e-6)
    z = (x-center)/spread
    y_center = y.mean(0)
    gram = z.T@z/len(z) + .01*torch.eye(z.size(1),device=z.device,dtype=z.dtype)
    rhs = z.T@(y-y_center)/len(z)
    dx = ((features_1-features_0).double()/spread).flatten(0,1)
    dy = (target_1-target_0).double()
    conditioned = gram + PAIR_WEIGHT*(dx.T@dx)/len(dx)
    return {
        "level": (center, spread, y_center, torch.linalg.solve(gram,rhs)),
        "paired": (center, spread, y_center, torch.linalg.solve(
            conditioned,rhs + PAIR_WEIGHT*(dx.T@dy.flatten(0,1))/len(dx))),
        "incorrect": (center, spread, y_center, torch.linalg.solve(
            conditioned,rhs + PAIR_WEIGHT*(dx.T@dy[replacement].flatten(0,1))/len(dx))),
    }


def fixture():
    x = torch.tensor([[[0.]], [[1.]], [[-2.]], [[3.]]])
    altered = -x
    target = 4*x+1
    different = torch.tensor([1,2,3,0])
    arms = paired_ridge(x, altered, target, 4*altered+1, different)
    assert len(arms) == 3
    actual = 4*(altered-x)
    predicted = {k:infer(altered,v)-infer(x,v) for k,v in arms.items()}
    paired_error = (predicted["paired"]-actual).square().sum()
    assert paired_error < (predicted["level"]-actual).square().sum()
    assert paired_error < (predicted["incorrect"]-actual).square().sum()
    tape = torch.arange(401)[None, :]
    assert torch.equal(rotate_earlier_tokens(tape)[:, -257:], tape[:, -257:])


def capture(model, text, projection, n, *, short=None, fit=False):
    source = {}
    mass = torch.zeros(model.config.vocab_size,device=text.device,dtype=torch.float64)
    for sl in batches(len(text)):
        batch = text[sl]
        h = native_states(model,batch,256,n)
        if short is not None:
            torch.testing.assert_close(h,short[sl],rtol=0,atol=0)
        full = native_states(model,batch,batch.size(1)-1,n)
        tagged = block_layouts(model.get_input_embeddings()(batch[:,:-257]).float()@projection)["token"]
        q = h.float()@projection
        row = dict(short=h,full=full,features=features(q,tagged,"query"))
        if fit:
            mass += model.lm_head(h).float().softmax(-1).sum((0,1),dtype=torch.float64)
        for k,v in row.items():
            source.setdefault(k,[]).append(v)
    return {k:torch.cat(v) for k,v in source.items()}, mass


def native_change(model, original, changed, n, encode):
    slices = [native_states(model,changed[sl],changed.size(1)-1,n) for sl in batches(len(changed))]
    return (torch.cat(slices).float()-original.float())@encode


def compare_pairs(original, changed, threshold, encode, fitted):
    teacher = (changed["full"].float()-original["full"].float())@encode
    amplitude = torch.linalg.vector_norm(teacher,dim=-1)
    active = amplitude > threshold
    output = dict(responsive=active.sum(-1).tolist(), threshold=threshold,
                  teacher_length=amplitude.sum(-1).tolist(),
                  teacher_energy=teacher.double().square().sum((1,2)).tolist())
    for k,v in fitted.items():
        pred = infer(changed["features"],v)-infer(original["features"],v)
        norm = torch.linalg.vector_norm(pred,dim=-1)
        cosine = (pred*teacher).sum(-1)/(norm*amplitude).clamp_min(1e-12)
        output[k] = dict(cosine=(cosine*active).sum(-1).tolist(), magnitude=norm.sum(-1).tolist(),
                         error=(teacher-pred).double().square().sum((1,2)).tolist())
    return output


def score(model, text, rows, fitted, n, decode):
    output = {}
    for arm in ("short","full",*MODES):
        if arm in fitted:
            doses = DOSES
            change = infer(rows["features"],fitted[arm])@decode
        else:
            doses = (0.,)
        for dose in doses:
            totals = []
            for sl in batches(len(text)):
                if arm in fitted:
                    hidden = (rows["short"][sl].float()+dose*change[sl]).to(rows["short"].dtype)
                else:
                    hidden = rows[arm][sl]
                target = text[sl,-n:,None]
                lp = model.lm_head(hidden).float().log_softmax(-1)
                totals.extend((-lp.gather(-1,target).squeeze(-1).double().sum(-1)).tolist())
            output[f"{arm}/{dose}"] = totals
    return output


@torch.inference_mode()
def run(root, prior, out):
    pin = root/"CHECKPOINT_VERIFIED.json"
    cert = read(pin)
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model = AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    train, train_bank, tr = archived(root,prior,"train",cert)
    dev, dev_bank, dr = archived(root,prior,"validation",cert)
    tr_ids = np.random.default_rng(912363).permutation(len(train))[:TRAIN]
    dev_ids = np.random.default_rng(631633).permutation(len(dev))[:DEV]
    train, dev = train[tr_ids],dev[dev_ids]
    n = train_bank.shape[1]
    assert n == dev_bank.shape[1] == 128
    with np.load(prior/"tape"/"train.npz",allow_pickle=False) as source:
        replacement = derangement(source["hosts"][tr_ids])
    with np.load(prior/"tape"/"validation.npz",allow_pickle=False) as source:
        _,groups = np.unique(source["hosts"][dev_ids],return_inverse=True)
    q = np.linalg.qr(np.random.default_rng(839676).standard_normal((model.config.hidden_size,D)),
                    mode="reduced")[0]
    projection = torch.as_tensor(q,device="cuda",dtype=torch.float32)
    intact,mass = capture(model,train,projection,n,fit=True)
    reverse = reverse_earlier_tokens(train)
    other,_ = capture(model,reverse,projection,n,short=intact["short"])
    delta = (intact["full"].float()-intact["short"].float()).flatten(0,1)
    cov = (delta.T@delta)/len(delta)
    factor,_ = metric_factor(model.lm_head.weight.detach().float(),(mass/mass.sum()).float())
    metric_cov = factor.T@cov@factor
    basis = torch.linalg.eigh((metric_cov+metric_cov.T)*.5).eigenvectors[:,-RANK:]
    encode = factor@basis
    decode = torch.linalg.solve_triangular(factor.T,basis,upper=True).T
    targets = [(row["full"].float()-intact["short"].float())@encode for row in (intact,other)]
    fitted = paired_ridge(intact["features"],other["features"],*targets,replacement)
    reversed_change = targets[1][:32]-targets[0][:32]
    rotated_change = native_change(model,intact["full"][:32],rotate_earlier_tokens(train[:32]),n,encode)
    thresholds = {k:torch.linalg.vector_norm(v,dim=-1).median().item()
                  for k,v in (("reverse",reversed_change),("rotate",rotated_change))}
    del intact, other, delta, targets, reverse, reversed_change, rotated_change
    base,_ = capture(model,dev,projection,n)
    paired = {}
    for name,edit in (("reverse",reverse_earlier_tokens),("rotate",rotate_earlier_tokens)):
        changed,_ = capture(model,edit(dev),projection,n,short=base["short"])
        paired[name] = compare_pairs(base,changed,thresholds[name],encode,fitted)
    write(out/"PAIRED_RESIDUAL_TEACHER.json",dict(code=sha(Path(__file__)),
          protocol=sha(out/"PAIRED_RESIDUAL_TEACHER.md"), checkpoint=sha(pin), rank=RANK,
          training=len(train)*n, targets=len(dev)*n, train=tr, validation=dr, groups=groups.tolist(),
          likelihood=score(model,dev,base,fitted,n,decode), paired=paired))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("paths",type=Path,nargs="*")
    a = p.parse_args()
    fixture()
    if not a.fixture:
        if len(a.paths)!=3:
            p.error("checkpoint, fitted tapes and output paths are required")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(*a.paths)
