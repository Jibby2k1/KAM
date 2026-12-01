#!/usr/bin/env python3
"""Fit and replay three fresh exact-source TinyStories pairs at fixed exposure."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import profile_kam_tinystories_l4_pilot as pilot

PROTOCOL = "kam-ld01-tinystories-10m-fresh-v1"
SEEDS = (118081, 118087, 118093)
TARGETS = (0, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)
BATCH_LABELS = pilot.BATCH*pilot.WIDTH
STEPS = tuple(math.ceil(age/BATCH_LABELS) for age in TARGETS)
RESUME_AGE, RESUME_STEPS = 1_000_000, 4
RESUME_STEP = STEPS[TARGETS.index(RESUME_AGE)]
SMOKE_STEPS, SMOKE_RESUME, SMOKE_BATCH = 6, 2, 2
SOURCES = ("scripts/kam_tinystories_10m_fresh.py","scripts/profile_kam_tinystories_l4_pilot.py",
           "slurm/tinystories_10m_fresh.sbatch")
METRIC_FIELDS = {"next_byte_labels","nll","byte_perplexity","bits_per_byte","accuracy"}


def read(path):
    return json.loads(path.read_bytes())



def save_receipt(path, contents):
    pending = path.with_suffix(".pending")
    pilot.save(pending,contents)
    pending.replace(path)

def held_panel(corpus, split, locked):
    data = pilot.open_corpus(corpus,split)
    starts = np.asarray(locked["ordered_starts"])
    assert starts.shape == (pilot.HELDOUT,)
    rows = pilot.get_windows(data,starts)
    assert sha256(rows.tobytes()).hexdigest()==locked["raw_129_byte_window_sha256"]
    return rows


def data_seed(seed):
    return 900_000+seed


def draw(generator, n):
    return torch.randint(0,n-pilot.WIDTH-1,(pilot.BATCH,),generator=generator)


def freeze(work, history, corpus, pilot_lock_path):
    work.mkdir(parents=True,exist_ok=True)
    earlier = read(pilot_lock_path)
    assert earlier["protocol"]==pilot.PROTOCOL and pilot.history_files(history)==earlier["historical_source_sha256"]
    assert {str(s) for s in SEEDS}.isdisjoint(earlier["trials"])
    assert tuple(TARGETS)==(0,250000,500000,1000000,2000000,5000000,10000000)
    for split,sealed in earlier["heldout_window_seal"].items():
        held_panel(corpus,split,sealed)
    source = pilot.open_corpus(corpus,"train")
    trials = {}
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(data_seed(seed))
        starts = torch.stack([draw(rng,len(source)) for _ in range(STEPS[-1])]).numpy()
        windows = pilot.get_windows(source,starts)
        array = work/f"starts-{seed}.npy"
        np.save(array,starts,allow_pickle=False)
        trials[str(seed)] = {
            "seed":seed, "data_seed":data_seed(seed), "start_file_sha256":pilot.digest(array),
            "prefix_by_step": {str(step):{
                "ordered_starts_sha256":sha256(np.ascontiguousarray(starts[:step],dtype="<i8").tobytes()).hexdigest(),
                "ordered_129_byte_windows_sha256":sha256(windows[:step].tobytes()).hexdigest(),
            } for step in STEPS},
        }
    pilot.save(work/"manifest.json", {
        "protocol":PROTOCOL,"source_sha256":{n:pilot.digest(pilot.ROOT/n) for n in SOURCES},
        "pilot_manifest_sha256":pilot.digest(pilot_lock_path),
        "historical_source_sha256":earlier["historical_source_sha256"],
        "corpus":earlier["corpus"],"heldout_window_seal":earlier["heldout_window_seal"],
        "architecture":earlier["architecture"],"optimizer":earlier["optimizer"],
        "paired_seeds":SEEDS,"arms":pilot.ARMS,"checkpoint_targets":TARGETS,"checkpoint_steps":STEPS,
        "trials":trials,"heldout_policy":"score validation at fixed ages, score clean test exactly once at final age",
        "primary":"paired fixed-final heldout next-byte NLL, no model or checkpoint selection",
        "resume":{"anchor_target_labels":RESUME_AGE,"anchor_optimizer_step":RESUME_STEP,
                  "probe_steps":RESUME_STEPS,
                  "tests":"native checkpoint reload against actual uninterrupted fit, and deterministic split-vs-continuous continuation",
                  "deterministic_probe_effect_on_fit":False},
    })


def lock_inputs(work, history, seed):
    path = work/"manifest.json"
    spec = read(path)
    assert spec["protocol"]==PROTOCOL and spec["paired_seeds"]==list(SEEDS)
    assert all(pilot.digest(pilot.ROOT/p)==h for p,h in spec["source_sha256"].items())
    assert pilot.history_files(history)==spec["historical_source_sha256"]
    raw = work/f"starts-{seed}.npy"
    row = spec["trials"][str(seed)]
    assert pilot.digest(raw)==row["start_file_sha256"]
    start = np.load(raw,mmap_mode="r",allow_pickle=False)
    assert start.shape==(STEPS[-1],pilot.BATCH)
    return path,spec,row,start


@dataclass
class Sampler:
    source: np.ndarray
    starts: np.ndarray
    generator: torch.Generator
    cursor: int = 0

    def next(self):
        expected = self.starts[self.cursor]
        actual = draw(self.generator,len(self.source)).numpy()
        assert np.array_equal(actual,expected), self.cursor
        self.cursor += 1
        return actual,pilot.get_windows(self.source,actual)


def device_data(raw, device, batch_size):
    actual = raw[:batch_size]
    x = torch.from_numpy(actual[:,:-1].copy()).to(device=device,dtype=torch.long)
    y = torch.from_numpy(actual[:,1:].copy()).to(device=device,dtype=torch.long)
    return x,y


@torch.inference_mode()
def aggregate(legacy, net, raw, device):
    # Per-byte values are transient. This is the only public held-out receipt shape.
    count, correct, total = 0,0,0.
    training = net.training
    net.eval()
    for at in range(0,len(raw),pilot.BATCH):
        chunk = raw[at:at+pilot.BATCH]
        x,y = device_data(chunk,device,len(chunk))
        with legacy._autocast(device,"bf16"):
            logits = net(x).flatten(0,1).float()
            labels = y.flatten()
            losses = F.cross_entropy(logits,labels,reduction="none")
        assert torch.isfinite(losses).all()
        count += len(labels)
        correct += int((logits.argmax(-1)==labels).sum())
        total += float(losses.double().sum())
    net.train(training)
    nll = total/count
    return {"next_byte_labels":count,"nll":nll,"byte_perplexity":math.exp(nll),
            "bits_per_byte":nll/math.log(2),"accuracy":correct/count}


def byte_hash(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def rng_state(device):
    return {"cpu":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state(device) if device.type=="cuda" else None}


def fingerprint(net,opt,sampler,device):
    model = {name:byte_hash(v) for name,v in net.state_dict().items()}
    saved = opt.state_dict()
    moments = {i:{k:byte_hash(v) if torch.is_tensor(v) else v for k,v in st.items()} for i,st in saved["state"].items()}
    rng = {k:byte_hash(v) if v is not None else None for k,v in rng_state(device).items()}
    def stable(value):
        return sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return {
        "step":sampler.cursor,"model":stable(model),
        "optimizer":stable({"state":moments,"param_groups":saved["param_groups"]}),
        "sampler":byte_hash(sampler.generator.get_state()),"rng":rng,
    }


def save_checkpoint(path, net, opt, sampler, device, manifest_hash, arm, seed):
    pending = path.with_suffix(".pending")
    torch.save({"model":net.state_dict(),"optimizer":opt.state_dict(),
                "sampler":sampler.generator.get_state(),"rng":rng_state(device),"step":sampler.cursor,
                "manifest_sha256":manifest_hash,"arm":arm,"seed":seed},pending)
    pending.replace(path)


def restore(path, legacy, source, starts, device, manifest_hash, arm, seed, step):
    material=torch.load(path,map_location="cpu",weights_only=True)
    assert (material["manifest_sha256"],material["arm"],material["seed"],material["step"])==(manifest_hash,arm,seed,step)
    net,opt=pilot.make(legacy,arm,seed+2,device)
    net.load_state_dict(material["model"],strict=True)
    opt.load_state_dict(material["optimizer"])
    generator=torch.Generator().set_state(material["sampler"])
    torch.set_rng_state(material["rng"]["cpu"])
    if device.type=="cuda":
        torch.cuda.set_rng_state(material["rng"]["cuda"],device)
    assert {int(s["step"]) for s in opt.state.values()} == ({step} if step else set())
    return net,opt,Sampler(source,starts,generator,step)


def directory(work, output, seed, arm):
    child = output/f"{seed}-{arm}"
    assert child.resolve()!=work.resolve()
    child.mkdir(parents=True,exist_ok=True)
    return child


def train(work, history, corpus, output, arm, seed, smoke):
    torch.set_num_threads(1)
    path,lock,row,starts=lock_inputs(work,history,seed)
    signature=pilot.digest(path)
    legacy=pilot.import_history(history)
    dev = torch.device("cpu" if smoke else "cuda")
    if not smoke:
        assert torch.cuda.get_device_name()=="NVIDIA L4" and torch.cuda.is_bf16_supported()
    source=pilot.open_corpus(corpus,"train")
    sampler=Sampler(source,starts,torch.Generator().manual_seed(int(row["data_seed"])))
    captures = list(range(SMOKE_STEPS+1)) if smoke else list(STEPS)
    resume = SMOKE_RESUME if smoke else RESUME_STEP
    batch = SMOKE_BATCH if smoke else pilot.BATCH
    validation = pilot.get_windows(source,starts[SMOKE_STEPS,:4]) if smoke else held_panel(
        corpus,"validation",lock["heldout_window_seal"]["validation"])
    folder=directory(work,output,seed,arm)
    completed=folder/"fit.json"
    if completed.is_file():
        prior=read(completed)
        assert (prior["manifest_sha256"],prior["arm"],prior["seed"],prior["smoke"])==(signature,arm,seed,smoke)
        assert all(pilot.digest(folder/f"checkpoint-{record['step']}.pt")==record["checkpoint_sha256"]
                   for record in prior["curve"])
        return
    net,opt=pilot.make(legacy,arm,seed,dev)
    initial_keys=pilot.key_hashes(net)
    observed_data, observed_starts=sha256(),sha256()
    curves, continuation = [],None
    if not smoke:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    training_seconds=0.
    for step in range(captures[-1]+1):
        if step in captures or step==resume+RESUME_STEPS:
            if not smoke:
                torch.cuda.synchronize()
            training_seconds+=perf_counter()-start
            if step in captures:
                pin={"ordered_starts_sha256":observed_starts.hexdigest(),
                     "ordered_129_byte_windows_sha256":observed_data.hexdigest()}
                if not smoke:
                    assert pin==row["prefix_by_step"][str(step)]
                assert pilot.key_hashes(net)==initial_keys
                score=aggregate(legacy,net,validation,dev)
                target=folder/f"checkpoint-{step}.pt"
                save_checkpoint(target,net,opt,sampler,dev,signature,arm,seed)
                curves.append({"step":step,"requested_training_labels":step*batch*pilot.WIDTH if smoke else TARGETS[captures.index(step)],
                               "actual_training_labels":step*batch*pilot.WIDTH,"training_data_sha256":pin,
                               "checkpoint_sha256":pilot.digest(target),
                               "validation" if not smoke else "training_only_smoke":score})
            if step==resume+RESUME_STEPS:
                continuation=fingerprint(net,opt,sampler,dev)
            if not smoke:
                torch.cuda.synchronize()
            start=perf_counter()
        if step==captures[-1]:
            break
        ids,raw=sampler.next()
        observed_data.update(raw.tobytes())
        observed_starts.update(np.ascontiguousarray(ids,dtype="<i8").tobytes())
        x,y=device_data(raw,dev,batch)
        pilot.one_step(legacy,dev,net,opt,x,y)
    assert len(curves)==7 and continuation is not None
    # Do not open the test bytes until the fixed final model has been saved.
    final=None
    if not smoke:
        panel=held_panel(corpus,"test",lock["heldout_window_seal"]["test"])
        final=aggregate(legacy,net,panel,dev)
        assert set(final)==METRIC_FIELDS and final["next_byte_labels"]==pilot.HELDOUT*pilot.WIDTH
    save_receipt(completed, {
        "protocol":PROTOCOL,"manifest_sha256":signature,"seed":seed,"arm":arm,"smoke":smoke,
        "gpu":torch.cuda.get_device_name() if not smoke else None,"torch":str(torch.__version__),
        "curve":curves,"fixed_final_heldout":final,"native_continuation":continuation,
        "training_seconds_excluding_diagnostics":training_seconds,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated() if not smoke else None,
        "frozen_keys_unchanged":pilot.key_hashes(net)==initial_keys,
        "parameters":legacy._parameter_metadata(net),
        "export_scope":"only aggregated metric records and identity hashes; no labels or predictions",
    })


def verify_resume(work, history, corpus, output, arm, seed, smoke):
    torch.set_num_threads(1)
    lockpath,_,_,starts=lock_inputs(work,history,seed)
    manifest_hash=pilot.digest(lockpath)
    legacy=pilot.import_history(history)
    dev=torch.device("cpu" if smoke else "cuda")
    source=pilot.open_corpus(corpus,"train")
    folder=directory(work,output,seed,arm)
    fit_receipt=folder/"fit.json"
    fit=read(fit_receipt)
    assert fit["manifest_sha256"]==manifest_hash and fit["smoke"]==smoke
    age=SMOKE_RESUME if smoke else RESUME_STEP
    checkpoint=folder/f"checkpoint-{age}.pt"
    pin=next(r["checkpoint_sha256"] for r in fit["curve"] if r["step"]==age)
    assert pilot.digest(checkpoint)==pin
    batch=SMOKE_BATCH if smoke else pilot.BATCH

    def continuation(split=False):
        net,opt,sampler=restore(checkpoint,legacy,source,starts,dev,manifest_hash,arm,seed,age)
        draw_hashes=[]
        with TemporaryDirectory(prefix="resume-fixture-",dir=folder) as td:
            for i in range(RESUME_STEPS):
                _,raw=sampler.next()
                draw_hashes.append(sha256(raw.tobytes()).hexdigest())
                x,y=device_data(raw,dev,batch)
                pilot.one_step(legacy,dev,net,opt,x,y)
                if split and i==1:
                    ephemeral=Path(td)/"interrupted.pt"
                    save_checkpoint(ephemeral,net,opt,sampler,dev,manifest_hash,arm,seed)
                    net,opt,sampler=restore(ephemeral,legacy,source,starts,dev,manifest_hash,arm,seed,age+i+1)
        return fingerprint(net,opt,sampler,dev),draw_hashes

    native, hashes=continuation()
    baseline = fit["native_continuation"]
    assert len(set(hashes))==RESUME_STEPS and native["step"]==age+RESUME_STEPS
    native_comparison = {k:native[k]==v for k,v in baseline.items()}
    assert native_comparison["sampler"]
    old_flag=torch.are_deterministic_algorithms_enabled()
    strict_error=None
    strict_comparison=None
    torch.use_deterministic_algorithms(True)
    try:
        continuous, control=continuation()
        reloaded,replay=continuation(True)
        assert hashes==control==replay and continuous["step"]==reloaded["step"]==native["step"]
        assert native["sampler"]==continuous["sampler"]==reloaded["sampler"]
        strict_comparison={k:reloaded[k]==v for k,v in continuous.items()}
    except RuntimeError as error:
        strict_error=str(error)[:500]
    finally:
        torch.use_deterministic_algorithms(old_flag)
    verified = all(native_comparison.values()) or (
        strict_comparison is not None and all(strict_comparison.values())
    )
    save_receipt(folder/"resume.json", {
        "protocol":PROTOCOL+"-resume","manifest_sha256":manifest_hash,"seed":seed,"arm":arm,"smoke":smoke,
        "fit_receipt_sha256":pilot.digest(fit_receipt),"starting_checkpoint_sha256":pin,
        "anchor_step":age,"probe_updates":RESUME_STEPS,"matched_window_sha256":hashes,
        "native_reloaded_vs_uninterrupted":native_comparison,
        "deterministic_interrupted_vs_continuous":strict_comparison,
        "strict_backend_error":strict_error,
        "exact_resume_verified":verified,"deterministic_branch_excluded_from_fit":True,
    })
    assert verified


def report(work, output, result):
    lock=read(work/"manifest.json")
    signature=pilot.digest(work/"manifest.json")
    assert lock["protocol"]==PROTOCOL and lock["paired_seeds"]==list(SEEDS)
    raw, cases={},{}
    rng=np.random.default_rng(118229)
    draw=rng.integers(0,len(SEEDS),size=(20000,len(SEEDS)))
    for seed in SEEDS:
        pair=[]
        for arm in pilot.ARMS:
            base=output/f"{seed}-{arm}"
            row, reload=(read(base/n) for n in ("fit.json","resume.json"))
            assert reload["fit_receipt_sha256"]==pilot.digest(base/"fit.json")
            assert row["manifest_sha256"]==reload["manifest_sha256"]==signature
            assert (row["arm"],row["seed"],row["smoke"])==(arm,seed,False)
            assert reload["exact_resume_verified"]
            assert [v["step"] for v in row["curve"]]==list(STEPS)
            for v in row["curve"]:
                assert v["training_data_sha256"]==lock["trials"][str(seed)]["prefix_by_step"][str(v["step"])]
                assert set(v["validation"])==METRIC_FIELDS
                assert v["validation"]["next_byte_labels"]==pilot.WIDTH*pilot.HELDOUT
            assert set(row["fixed_final_heldout"])==METRIC_FIELDS
            assert row["fixed_final_heldout"]["next_byte_labels"]==pilot.WIDTH*pilot.HELDOUT
            raw[f"ld-tinystories-fresh-{seed}-{arm}"]=pilot.digest(base/"fit.json")
            raw[f"ld-tinystories-resume-{seed}-{arm}"]=pilot.digest(base/"resume.json")
            pair.append({"curve":row["curve"],"heldout":row["fixed_final_heldout"],
                         "native_resume":reload["native_reloaded_vs_uninterrupted"]})
        cases[seed]=pair
    tables=[]
    for i in range(len(TARGETS)+1):
        final=i==len(TARGETS)
        vals=np.array([[r["heldout"]["nll"] if final else r["curve"][i]["validation"]["nll"]
                        for r in cases[s]] for s in SEEDS])
        gap=vals[:,0]-vals[:,1]
        mean=vals.mean(axis=0)
        ci=np.quantile(gap[draw].mean(axis=1),[.025,.975]).tolist()
        tables.append({
            "split":"test" if final else "validation","registered_labels":TARGETS[-1] if final else TARGETS[i],
            "actual_labels":STEPS[-1]*BATCH_LABELS if final else STEPS[i]*BATCH_LABELS,
            "by_arm":{a:{"nll":float(m),"byte_perplexity":math.exp(m),"bits_per_byte":m/math.log(2)}
                      for a,m in zip(pilot.ARMS, mean,strict=True)},
            "paired_seed_nll":gap.tolist(),"mean_kam_minus_dot_nll":float(gap.mean()),
            "paired_seed_bootstrap_95":ci,
        })
    pilot.save(result,{
        "protocol":PROTOCOL+"-summary","manifest_sha256":signature,"raw_sha256":raw,
        "legends":"Fixed test panel, paired-seed bootstrap over three newly trained pairs.",
        "scores":tables,
        "native_resume":{str(s):dict(zip(pilot.ARMS,(r["native_resume"] for r in cases[s]),strict=True)) for s in SEEDS},
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","fit","resume","summary"))
    parser.add_argument("work",type=Path)
    parser.add_argument("--history",type=Path)
    parser.add_argument("--corpus",type=Path)
    parser.add_argument("--pilot-lock",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--result",type=Path)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--arm",choices=pilot.ARMS)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.history,a.corpus,a.pilot_lock)
    elif a.phase=="fit":
        train(a.work,a.history,a.corpus,a.output,a.arm,a.seed,a.smoke)
    elif a.phase=="resume":
        verify_resume(a.work,a.history,a.corpus,a.output,a.arm,a.seed,a.smoke)
    else:
        report(a.work,a.output,a.result)
