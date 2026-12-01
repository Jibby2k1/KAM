#!/usr/bin/env python3
"""Profile the immutable historical TinyStories pair on fresh matched byte windows."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

PROTOCOL = "kam-ld01-tinystories-throughput-pilot-v1"
ROOT = Path(__file__).resolve().parents[1]
HISTORY_COMMIT = "fa888b99fffb9413222f0f64cfee931d0f95072e"
ARCHIVE_BASE_COMMIT = "e777ddcfe90171e03c7511e4ca7e49c1b4a13e51"
HISTORY = {
    "kam/transformer/baselines.py": "c6be66d392ecd3623a32825a78ef80824924668b01c3d0a25348724ba9ed3961",
    "kam/transformer/decoder.py": "4977627166598adbed6de741a03c9c1461d379f07be4f7f2d96deea42ca8b8bc",
    "kam/memory/sparse_kam.py": "a4cfb712182b3a47ec6ed741585802bc1b277ea33d0f262e54d0430c528bf567",
    "kam/phase6/overnight_runner.py": "f7da84ac6eca52cca97ccc6c07032b96a65befe73a8b471ed6f5459c5f838135",
}
CORPUS = {
    "train": ("TinyStoriesV2-GPT4-train.128MiB.txt", 134217728,
              "7fdce72ef72919e8db78cc2580e100b4d0d17702fd70b261978480e8bad1a618"),
    "validation": ("TinyStories-valid.validation.txt", 11251300,
                   "cd86432a3efbee3d7bc32902641ce3272830f696ddc12e15514d1f7800b23603"),
    "test": ("TinyStories-valid.test.txt", 11251301,
             "2ea11a0939f6e0a536e317e91aac293035886d138a0879ea4f38ee3396e32671"),
}
ARMS = ("T-KAM-F", "T-WIDE")
SUPPORTS = {"T-KAM-F": 4096, "T-WIDE": 1024}
PILOT_SEEDS = (118031, 118057, 118061)
WIDTH, BATCH, TARGET = 128, 16, 10_000_000
WARMUP, BLOCKS, BLOCK_SIZE = 12, 3, 32
HELDOUT, OLD_SEED, OLD_BATCH = 256, 602214, 16
FRESH_SEEDS = {"validation": 118067, "test": 118069}
SOURCES = ("scripts/profile_kam_tinystories_l4_pilot.py", "slurm/tinystories_l4_pilot.sbatch")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def save(path, payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n"
    path.write_text(text)


def history_files(history):
    assert all(digest(history/f) == h for f,h in HISTORY.items())
    return {str(p.relative_to(history)): digest(p) for p in sorted((history/"kam").rglob("*.py"))}


def import_history(history):
    sys.path.insert(0, str(history.resolve()))
    from kam.phase6 import overnight_runner
    assert Path(overnight_runner.__file__).resolve().is_relative_to(history.resolve())
    return overnight_runner


def open_corpus(root, split):
    filename, length, signature = CORPUS[split]
    path = root/filename
    assert path.stat().st_size == length and digest(path) == signature, split
    return np.memmap(path, mode="r", dtype=np.uint8)


def get_windows(corpus, starts):
    offsets = np.asarray(starts, dtype=np.int64)
    return np.ascontiguousarray(corpus[offsets[..., None]+np.arange(WIDTH+1)])


def holdout_seal(corpus):
    arrays = {name:open_corpus(corpus,name) for name in FRESH_SEEDS}
    old = {}
    offset = CORPUS["train"][1]
    used = set()
    for name,a in arrays.items():
        rng = torch.Generator().manual_seed(OLD_SEED)
        starts = torch.randint(offset,offset+len(a)-WIDTH-1,(OLD_BATCH,),generator=rng).numpy()-offset
        old[name] = starts
        used.update(sha256(row.tobytes()).hexdigest() for row in get_windows(a,starts))
        offset += len(a)
    old_hashes = set(used)
    panels = {}
    for name,a in arrays.items():
        rng = np.random.default_rng(FRESH_SEEDS[name])
        possible = np.arange(int(rng.integers(WIDTH+1)),len(a)-WIDTH,WIDTH+1)
        valid = ((possible[:,None]+WIDTH < old[name][None]) |
                 (possible[:,None] > old[name][None]+WIDTH)).all(axis=1)
        candidates = rng.permutation(possible[valid])
        retained = []
        for candidate in candidates:
            block = a[candidate:candidate+WIDTH+1]
            h = sha256(block.tobytes()).hexdigest()
            if h not in used:
                retained.append(int(candidate))
                used.add(h)
            if len(retained) == HELDOUT:
                break
        assert len(retained) == HELDOUT and min(np.diff(np.sort(retained))) >= WIDTH+1
        retained = np.asarray(retained)
        assert ((retained[:,None]+WIDTH < old[name][None]) |
                (retained[:,None] > old[name][None]+WIDTH)).all()
        content = get_windows(a,retained)
        panels[name] = {
            "ordered_starts":retained.tolist(), "legacy_starts":old[name].tolist(),
            "raw_129_byte_window_sha256":sha256(content.tobytes()).hexdigest(),
            "window_count":HELDOUT, "next_byte_labels":WIDTH*HELDOUT,
        }
    assert len(used)-len(old_hashes) == HELDOUT*len(FRESH_SEEDS)
    return panels


def freeze(work, history, corpus):
    work.mkdir(parents=True,exist_ok=True)
    train = open_corpus(corpus,"train")
    trials = {}
    for i,seed in enumerate(PILOT_SEEDS):
        rng = torch.Generator().manual_seed(9_300_000+seed)
        starts = torch.stack([
            torch.randint(0,len(train)-WIDTH-1,(BATCH,),generator=rng)
            for _ in range(WARMUP+BLOCKS*BLOCK_SIZE+1)
        ]).numpy()
        bytes_ = get_windows(train,starts)
        trials[str(seed)] = {"data_seed":9_300_000+seed, "arm_order":ARMS[i%2:]+ARMS[:i%2],
                             "ordered_starts":starts.tolist(),
                             "raw_training_windows_sha256":sha256(bytes_.tobytes()).hexdigest()}
    save(work/"manifest.json", {
        "protocol":PROTOCOL, "source_sha256":{name:digest(ROOT/name) for name in SOURCES},
        "historical_source_snapshot":HISTORY_COMMIT, "archive_checkout_base":ARCHIVE_BASE_COMMIT,
        "historical_source_sha256":history_files(history),
        "corpus":CORPUS, "trials":trials,
        "heldout_window_seal":holdout_seal(corpus),
        "heldout_scope":"physically disjoint within each source file, no overlap with legacy windows, "
                        "and no repeated exact 129-byte contents across panels or legacy windows",
        "architecture": {"width":WIDTH,"batch":BATCH,"vocabulary":256,"parameter_target":10_000_000,
                         "historical_support_counts":SUPPORTS,"top_k":4},
        "warmup":WARMUP, "timed_blocks":BLOCKS, "updates_per_block":BLOCK_SIZE,
        "optimizer":{"family":"AdamW","learning_rate":3e-4,"weight_decay":.1,"clip_global_gradient_norm":1.},
        "training_scope":"fresh initialization and training-only byte windows; no validation or test scoring or checkpoint selection",
        "timing_scope":"resident identical input tensors, historical finite-loss check and gradient clipping, "
                       "synchronized wall and CUDA-event time; corpus verification, window construction and H2D measured separately",
        "projected_minimum_fresh_exposure":TARGET,
        "projected_updates":math.ceil(TARGET/(BATCH*WIDTH)),
    })


def preflight(work, history):
    path = work/"manifest.json"
    lock = json.loads(path.read_bytes())
    assert lock["protocol"] == PROTOCOL
    assert all(digest(ROOT/f)==h for f,h in lock["source_sha256"].items())
    assert history_files(history) == lock["historical_source_sha256"]
    return path,lock


def make(legacy, arm, seed, device):
    legacy._seed_everything(seed)
    net, _ = legacy.build_baseline(arm,scale="10M",vocab_size=256,max_seq_len=WIDTH,
                                   num_supports=SUPPORTS[arm],top_k=4,seed=seed,target_parameters=10_000_000)
    net.to(device).train()
    alg, geom = legacy._optimization_groups(net,"joint_sgd")
    assert not geom and all(p.requires_grad for p in alg)
    opt = torch.optim.AdamW(alg,lr=3e-4,weight_decay=.1)
    return net,opt


def key_hashes(net):
    values = {}
    for name,p in net.named_parameters():
        if name.startswith("memory_layers.") and name.endswith(".keys"):
            assert not p.requires_grad and p.grad is None
            values[name] = sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return values


def head_hash(net):
    return sha256(net.lm_head.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def one_step(legacy, device, net, opt, x, y):
    opt.zero_grad(set_to_none=True)
    with legacy._autocast(device,"bf16"):
        logits = net(x)
        loss = F.cross_entropy(logits.flatten(0,1).float(), y.flatten())
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite training-only smoke loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()


@torch.inference_mode()
def model_fidelity(legacy, device, net, case, arm, seed, original, original_head):
    current = key_hashes(net)
    assert current == original and bool(current) == (arm == "T-KAM-F")
    assert head_hash(net) != original_head
    params = tuple(net.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    clone, _ = make(legacy,arm,seed+1,device)
    clone.load_state_dict(net.state_dict(),strict=True)
    net.eval()
    clone.eval()
    with legacy._autocast(device,"bf16"):
        first, second = net(case),clone(case)
    assert first.shape == (*case.shape,256)
    assert torch.isfinite(first).all() and torch.equal(first,second)
    return {"finite_gradients_and_logits":True, "trainable_head_changed":True,
            "strict_reload_bitwise_logits":True, "frozen_keys_sha256":current,
            "architecture": {"d_model":net.config.d_model,"d_ff":net.config.feedforward_dim,
                             "heads":net.config.n_heads,"layers":net.config.n_layers,
                             **legacy._parameter_metadata(net)}}


def run(work, history, corpus, seed, gpu):
    torch.set_num_threads(1)
    lockpath,lock = preflight(work, history)
    legacy = import_history(history)
    device = torch.device("cuda" if gpu else "cpu")
    if gpu:
        assert torch.cuda.get_device_name()=="NVIDIA L4" and torch.cuda.is_bf16_supported()
    pre = perf_counter()
    train = open_corpus(corpus,"train")
    checked = perf_counter()
    trial = lock["trials"][str(seed)]
    windows = get_windows(train,trial["ordered_starts"])
    assert sha256(windows.tobytes()).hexdigest()==trial["raw_training_windows_sha256"]
    x = torch.from_numpy(windows[:,:,:-1].copy()).long()
    y = torch.from_numpy(windows[:,:,1:].copy()).long()
    assert torch.equal(x[:,:,1:],y[:,:,:-1])
    prepared = perf_counter()
    if gpu:
        x,y=x.to(device),y.to(device)
        torch.cuda.synchronize()
    transferred = perf_counter()
    result = {}
    for arm in trial["arm_order"]:
        if gpu:
            torch.cuda.empty_cache()
        net,opt = make(legacy,arm,seed,device)
        initial_keys, initial_head = key_hashes(net), head_hash(net)
        traces = []
        for t in range(WARMUP if gpu else 2):
            one_step(legacy,device,net,opt,x[t] if gpu else x[t,:2],y[t] if gpu else y[t,:2])
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for b in range(BLOCKS):
                begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda.synchronize()
                t0=perf_counter()
                begin.record()
                for tick in range(WARMUP+b*BLOCK_SIZE,WARMUP+(b+1)*BLOCK_SIZE):
                    one_step(legacy,device,net,opt,x[tick],y[tick])
                end.record()
                end.synchronize()
                duration=perf_counter()-t0
                traces.append({"wall_seconds":duration, "cuda_stream_seconds":begin.elapsed_time(end)/1e3,
                               "supervised_labels":BATCH*WIDTH*BLOCK_SIZE,
                               "wall_labels_per_second":BATCH*WIDTH*BLOCK_SIZE/duration})
            timing = {
                "blocks":traces,
                "median_wall_labels_per_second":median(t["wall_labels_per_second"] for t in traces),
                "projected_10M_fit_loop_seconds":median(t["wall_seconds"] for t in traces)*
                    math.ceil(TARGET/(WIDTH*BATCH))/BLOCK_SIZE,
                "timed_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                "timed_peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            }
        else:
            timing = None
        fidelity = model_fidelity(legacy,device,net,x[-1] if gpu else x[-1,:2],arm,seed,
                                  initial_keys,initial_head)
        result[arm] = {"fidelity":fidelity,"timing":timing}
        del net,opt
    shapes = [r["fidelity"]["architecture"]["total_parameters"] for r in result.values()]
    assert abs(shapes[0]-shapes[1])/max(shapes) < .01
    save(work/f"throughput-{device.type}-{seed}.json", {
        "protocol":PROTOCOL,"manifest_sha256":digest(lockpath),"seed":seed,"device":device.type,
        "gpu":torch.cuda.get_device_name() if gpu else None,"torch":str(torch.__version__),
        "cuda":str(torch.version.cuda) if gpu else None,"arm_order":trial["arm_order"],
        "training_windows_sha256":trial["raw_training_windows_sha256"],
        "steps_per_arm":WARMUP+BLOCKS*BLOCK_SIZE if gpu else 2,
        "train_corpus_verify_seconds":checked-pre,"construct_windows_seconds":prepared-checked,
        "one_time_h2d_seconds":transferred-prepared if gpu else None,"arms":result,
    })


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","cpu","l4"))
    p.add_argument("work",type=Path)
    p.add_argument("history",type=Path)
    p.add_argument("corpus",type=Path)
    p.add_argument("--seed",type=int,choices=PILOT_SEEDS,default=PILOT_SEEDS[0])
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.history,a.corpus)
    else:
        run(a.work,a.history,a.corpus,a.seed,a.phase=="l4")
