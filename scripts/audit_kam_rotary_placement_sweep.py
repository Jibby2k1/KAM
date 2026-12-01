#!/usr/bin/env python3
"""Relocate a frozen association block and audit final-query rotary attention."""
import argparse
import gzip
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import OPTIONS, ROOT, bundle_hash, extract, file_hash, model
from kam_mixed_rotary_replication import PROTOCOL as PARENT_PROTOCOL, SEEDS, SOURCES as PARENT_SOURCES, rotary
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals


PROTOCOL = "kam-ld04-06-rotary-placement-sweep-v1"
SOURCE = "scripts/audit_kam_rotary_placement_sweep.py"
WIDTH = 160
EPISODES = 256
ARMS = ("K1", "T1")
STARTS = (1, 3, 9, 17, 25, 33, 41, 49, 57, 67, 73, 81, 89, 97, 105, 113, 121, 133, 135)
ANCHORS = (3, 67, 133)
REBUILD_TOLERANCE = 5e-5
CONTRAST_SEED = 910071
PHASE_SHIFT = ANCHORS[2] - ANCHORS[1]


def material():
    rng = np.random.default_rng(910019)
    keys = rng.random((EPISODES, 16)).argsort(axis=1)[:, :12]+24
    values = rng.integers(OPTIONS, size=keys.shape)
    filler = rng.integers(56, 64, size=(EPISODES, WIDTH-26), dtype=np.uint8)
    target = rng.integers(keys.shape[1], size=EPISODES)
    decoy = (target+np.where(rng.integers(2, size=EPISODES) == 0, -1, 1)).clip(0, 11)
    decoy = np.where(decoy == target, np.where(target == 0, 1, 10), decoy)
    rows = np.arange(EPISODES)
    answer = values[rows, target]
    flipped = (answer+rng.integers(1, OPTIONS, size=EPISODES)) % OPTIONS
    labels = np.stack((answer, flipped)).astype(np.uint8)
    block = np.stack((keys, values), axis=-1).reshape(EPISODES, -1)
    marker = np.full((EPISODES, 1), 66)
    query = keys[rows, target, None]
    for start in STARTS:
        left = start-1
        original = np.concatenate((marker, filler[:, :left], block, filler[:, left:], query), axis=1).astype(np.uint8)
        mirror = original.copy()
        target_key = start+2*target
        decoy_key = start+2*decoy
        mirror[rows, target_key+1] = flipped
        x = np.stack((original, mirror))
        assert x.shape == (2, EPISODES, WIDTH)
        assert np.all((original != mirror).sum(axis=1) == 1)
        assert np.array_equal(original[rows, target_key], original[:, -1])
        assert np.all(np.abs(decoy_key-target_key) == 2)
        assert np.array_equal(np.concatenate((original[:, 1:start], original[:, start+24:-1]), axis=1), filler)
        for side, gold in zip(x, labels, strict=True):
            assert all(extract(item, 2) == value for item, value in zip(side, gold, strict=True))
        indices = np.stack((target_key, decoy_key), axis=1)
        yield start, x, labels, indices


def pins(panel):
    return {str(start): bundle_hash(x, np.concatenate((labels.astype(np.int64).T, positions), axis=1))
            for start, x, labels, positions in panel}


def check_parent(parent):
    manifest = parent/"manifest.json"
    p = read(manifest)
    assert p["protocol"] == PARENT_PROTOCOL
    assert all(file_hash(ROOT/f) == h for f, h in p["sources"].items())
    return file_hash(manifest)


def attest_fit(parent, parent_hash, arm, seed):
    name = f"ld-rotary-{arm}-{seed}"
    report, checkpoint = parent/f"{name}.json", parent/f"{name}.pt"
    row = read(report)
    assert (row["protocol"], row["manifest_sha256"], row["arm"], row["seed"]) == (
        PARENT_PROTOCOL, parent_hash, arm, seed)
    assert file_hash(checkpoint) == row["checkpoint_sha256"]
    return {"fit_receipt": file_hash(report), "checkpoint": row["checkpoint_sha256"]}


def freeze(work, parent):
    parent_hash = check_parent(parent)
    fits = {f"{arm}-{seed}": attest_fit(parent, parent_hash, arm, seed)
            for arm in ARMS for seed in SEEDS}
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "parent_manifest_sha256": parent_hash,
        "sources": {f: file_hash(ROOT/f) for f in (*PARENT_SOURCES, SOURCE,
                    "scripts/summarize_kam_mixed_rotary_replication.py")},
        "fits": fits, "panel_sha256": pins(material()), "width": WIDTH,
        "episodes": EPISODES, "arms": ARMS, "seeds": SEEDS, "starts": STARTS,
        "intervention_starts": ANCHORS, "rotary_phase_shift": PHASE_SHIFT,
        "absolute_attention_output_tolerance": REBUILD_TOLERANCE,
        "primary": "far (start 3) minus middle (start 67) exact mirrored association in each arm",
        "minimum_rebound": .10, "minimum_positive_fit_seeds": 4,
        "causal_paired_control": "weigh the target two-token edge mask against adjacent decoy edge mask at the final query",
        "phase_paired_control": "at start 67 use start 133 rotary phases only on the target key/value edges or adjacent decoy edges",
    })


def rotate(x, cos, sin):
    a,b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a*cos-b*sin, a*sin+b*cos), dim=-1).flatten(-2)


def head_readout(attn, probabilities, values):
    heads = (probabilities.unsqueeze(-2) @ values).squeeze(-2)
    return attn.original.out_proj(heads.flatten(1))


def measure_query(attn, query, positions, placement, mode=None):
    batch, length, _ = query.shape
    q, k, v = F.linear(query, attn.original.in_proj_weight, attn.original.in_proj_bias).chunk(3, dim=-1)
    def split(x):
        return x.reshape(batch, -1, attn.heads, attn.width).transpose(1, 2)
    query_pos = torch.arange(length, device=query.device)+attn.offset-attn.minimum
    cos, sin = (tensor[query_pos].to(q.dtype) for tensor in (attn.cos, attn.sin))
    final_q = rotate(split(q[:, -1:]), cos[-1:], sin[-1:])
    keys, values = split(k), split(v)
    rotated_keys = rotate(keys, cos, sin)
    scale = attn.width**-.5
    scores = (final_q @ rotated_keys.transpose(-2, -1)).squeeze(-2)*scale
    probabilities = scores.softmax(dim=-1)
    index = positions[:, None, :].expand(-1, attn.heads, -1)
    target_key, decoy_key = index.unbind(-1)
    at = torch.stack((target_key,target_key+1,decoy_key,decoy_key+1), dim=-1)
    chosen = probabilities.gather(-1, at)
    ranks = (scores.unsqueeze(-2) > scores.gather(-1,at).unsqueeze(-1)).sum(-1)+1
    baseline = head_readout(attn, probabilities, values)
    metrics = torch.stack((chosen[...,0], chosen[...,1], chosen[...,2], chosen[...,3],
                           ranks[...,0],ranks[...,1]), dim=-1)
    if mode is None:
        return baseline, baseline, metrics
    kind, cell = mode
    indices = at[..., :2] if cell == "target" else at[..., 2:]
    modified = scores.clone()
    if kind == "mask":
        modified.scatter_(-1, indices, float("-inf"))
    else:
        assert kind == "phase" and placement == ANCHORS[1]
        target = keys.gather(-2, indices.unsqueeze(-1).expand(-1,-1,-1,attn.width))
        phase_rows = indices+PHASE_SHIFT+attn.offset-attn.minimum
        shifted = rotate(target, attn.cos[phase_rows].to(q.dtype), attn.sin[phase_rows].to(q.dtype))
        replacements = (final_q @ shifted.transpose(-2,-1)).squeeze(-2)*scale
        modified.scatter_(-1, indices, replacements)
    return baseline, head_readout(attn, modified.softmax(dim=-1), values), metrics


def evaluate_batch(net, batch, positions, placement, intervention):
    taps, errors = {}, []
    def make_hook(layer):
        def hook(module, args, output):
            mode = None if intervention is None or intervention[0] != layer else intervention[1:]
            baseline, changed, metrics = measure_query(module, args[0], positions, placement, mode)
            delta = (baseline-output[0][:,-1]).abs().max().item()
            if delta > REBUILD_TOLERANCE:
                raise ValueError(f"Final-query attention reconstruction drift {delta} at layer {layer}")
            taps[layer] = metrics
            errors.append(delta)
            if mode is not None:
                replaced = output[0].clone()
                replaced[:, -1] = changed
                return replaced, output[1]
        return hook
    with ExitStack() as stack:
        for layer, block in enumerate(net.blocks):
            stack.callback(block.attn.register_forward_hook(make_hook(layer)).remove)
        logits = net(batch)[:, -1, :OPTIONS]
    assert len(taps) == len(net.blocks)
    return logits, torch.stack(tuple(taps.values()), dim=1), max(errors)


def score(logits, labels):
    scores = logits.numpy().reshape(2, EPISODES, OPTIONS)
    guesses = scores.argmax(axis=-1)
    gold = np.take_along_axis(scores, labels[...,None], axis=-1)[...,0]
    other = np.take_along_axis(scores, labels[::-1,...,None], axis=-1)[...,0]
    return {
        "joint": (guesses == labels).all(axis=0).tolist(),
        "single": (guesses == labels).mean(axis=0).tolist(),
        "changed_prediction": (guesses[0] != guesses[1]).tolist(),
        "paired_margin": (gold-other).mean(axis=0).tolist(),
        "nll": (-logits.log_softmax(dim=-1).numpy().reshape(2, EPISODES, OPTIONS)
                [np.arange(2)[:,None],np.arange(EPISODES),labels]).mean(axis=0).tolist(),
    }


@torch.inference_mode()
def evaluate(net, panel, device):
    outcomes = {}
    worst_error, differential_parity = 0., 0.
    for start, x, labels, positions in panel:
        cases = {"native": None}
        if start in ANCHORS:
            for layer in range(len(net.blocks)):
                for cell in ("target","decoy"):
                    cases[f"L{layer+1}-mask-{cell}"] = (layer, "mask", cell)
                    if start == ANCHORS[1]:
                        cases[f"L{layer+1}-phase-{cell}"] = (layer, "phase", cell)
        inputs = torch.as_tensor(x.reshape(-1, WIDTH), dtype=torch.long, device=device)
        pairs = torch.as_tensor(np.tile(positions, (2,1)), dtype=torch.long, device=device)
        dest = {"delay_range": (int(WIDTH-2-positions[:,0].max()), int(WIDTH-2-positions[:,0].min()))}
        for name, intervention in cases.items():
            logits, parts = [], []
            for tokens, loc in zip(inputs.split(64), pairs.split(64), strict=True):
                predictions, attention, error = evaluate_batch(net, tokens, loc, start, intervention)
                worst_error = max(worst_error,error)
                if intervention is None:
                    parts.append(attention.cpu())
                    direct = net(tokens)[:, -1, :OPTIONS]
                    differential_parity = max(differential_parity, (predictions-direct).abs().max().item())
                logits.append(predictions.cpu())
            dest[name] = score(torch.cat(logits), labels)
            if parts:
                metrics = torch.cat(parts).reshape(2,EPISODES,len(net.blocks),-1,6)
                dest["attention"] = metrics.mean(dim=(0,1)).tolist()
        outcomes[str(start)] = dest
    assert differential_parity == 0.
    return outcomes, worst_error


def run(work, parent, arm, seed, device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    lock_path = work/"manifest.json"
    lock = read(lock_path)
    panel = list(material())
    assert lock["protocol"] == PROTOCOL and lock["panel_sha256"] == pins(panel)
    assert all(file_hash(ROOT/f) == h for f,h in lock["sources"].items())
    parent_hash = check_parent(parent)
    assert parent_hash == lock["parent_manifest_sha256"]
    assert attest_fit(parent, parent_hash, arm, seed) == lock["fits"][f"{arm}-{seed}"]
    fitted = torch.load(parent/f"ld-rotary-{arm}-{seed}.pt", map_location="cpu", weights_only=True)
    assert fitted["manifest_sha256"] == parent_hash
    net = model(seed,arm,device).requires_grad_(False)
    rotary(net, device)
    net.load_state_dict(fitted["model"])
    rows, error = evaluate(net, panel, device)
    write_json(work/f"ld-rotary-placement-{arm}-{seed}.json", {
        "protocol": PROTOCOL, "arm": arm, "seed": seed, "manifest_sha256": file_hash(lock_path),
        "fit": lock["fits"][f"{arm}-{seed}"], "rows": rows,
        "native_prediction_unchanged": True, "max_attention_reconstruction_error": error,
        "runtime": {"device": device, "torch": torch.__version__, "threads": torch.get_num_threads()},
    })


def summarize(work, summary_path, archive_path):
    signature = file_hash(work/"manifest.json")
    lock = read(work/"manifest.json")
    assert lock["protocol"] == PROTOCOL
    bodies, digests, rows = {}, {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"ld-rotary-placement-{arm}-{seed}"
            path = work/f"{name}.json"
            row = read(path)
            assert (row["protocol"], row["arm"], row["seed"], row["manifest_sha256"]) == (PROTOCOL,arm,seed,signature)
            assert row["fit"] == lock["fits"][f"{arm}-{seed}"]
            assert row["native_prediction_unchanged"] and row["max_attention_reconstruction_error"] <= REBUILD_TOLERANCE
            assert set(row["rows"]) == {str(start) for start in STARTS}
            digests[name] = file_hash(path)
            bodies[name] = path.read_text()
            rows[arm,seed] = row

    def outcomes(arm,start,mode,metric):
        values = np.array([rows[arm,seed]["rows"][str(start)][mode][metric] for seed in SEEDS], dtype=float)
        assert values.shape == (len(SEEDS),EPISODES) and np.isfinite(values).all()
        return values

    metrics = ("joint", "single", "changed_prediction", "paired_margin", "nll")
    curve, primary, switches = {}, {}, {}
    for arm in ARMS:
        for start in STARTS:
            detail = rows[arm,SEEDS[0]]["rows"][str(start)]
            attention = np.array([rows[arm,seed]["rows"][str(start)]["attention"] for seed in SEEDS])
            curve.setdefault(arm, {})[str(start)] = {
                "delay_range": detail["delay_range"], "attention_per_layer_head": attention.mean(axis=0).tolist(),
                "by_seed": {key: outcomes(arm,start,"native",key).mean(axis=1).tolist() for key in metrics},
            }
        far = outcomes(arm,ANCHORS[0],"native","joint")
        middle = outcomes(arm,ANCHORS[1],"native","joint")
        result = paired_intervals(far-middle,CONTRAST_SEED)
        result["passed"] = (result["delta"] >= lock["minimum_rebound"]
                            and result["paired_seed_and_episode_interval"][0] > 0
                            and sum(v > 0 for v in result["per_seed"]) >= lock["minimum_positive_fit_seeds"])
        primary[arm] = result
        for start in ANCHORS:
            for layer in (1,2):
                for kind in ("mask","phase") if start == ANCHORS[1] else ("mask",):
                    prefix = f"L{layer}-{kind}"
                    dest = switches.setdefault(arm,{}).setdefault(str(start),{})
                    dest[prefix] = {
                        key: paired_intervals(outcomes(arm,start,prefix+"-target",key)-
                                              outcomes(arm,start,prefix+"-decoy",key),CONTRAST_SEED)
                        for key in ("joint","paired_margin","nll")
                    }
    max_rebuild = max(row["max_attention_reconstruction_error"] for row in rows.values())
    write_json(summary_path, {
        "protocol": PROTOCOL+"-summary", "manifest_sha256": signature, "raw_sha256": digests,
        "attention_metrics": ("target_key_mass", "target_value_mass", "decoy_key_mass",
                              "decoy_value_mass", "target_key_rank", "target_value_rank"),
        "curves": curve, "primary": primary, "target_minus_decoy": switches,
        "max_attention_reconstruction_error": max_rebuild, "native_prediction_unchanged": True,
    })
    archive_path.write_bytes(gzip.compress((json.dumps(bodies,sort_keys=True,separators=(",",":"))+"\n").encode(),mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","run","summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    if args.phase == "freeze":
        freeze(args.work,args.parent)
    elif args.phase == "run":
        run(args.work,args.parent,args.arm,args.seed,args.device)
    else:
        summarize(args.work,args.summary,args.archive)
