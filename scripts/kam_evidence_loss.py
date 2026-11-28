#!/usr/bin/env python3
"""Train matched continuation adapters with and without supervised evidence selection."""
import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from audit_kam_natural_data import stable
from eval_kam_backbone_shortlist import load
from eval_kam_long_sparse import language_score, retrieval_score
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU, PEAK_LR, fingerprint
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from kam_query_window_flash import WindowAttention
from kam_sparse_adapter_training import (
    ARMS, KL, STEPS, WARMUP, WIDTHS, SparseTrainingAttention, identity, optimizer_state, step_loss,
)
from prepare_kam_evidence_loss import LOSS_WEIGHT, PROTOCOL, read
from train_kam_pretrained import save

OBJECTIVES = ("control", "evidence")
RUNS = tuple((seed, arm, objective) for seed in SEEDS for arm in ARMS for objective in OBJECTIVES)
PROBE_STEPS = (1, 3, 8, 16, 32, 64, 96, STEPS)


def evidence_schedule(work, seed):
    manifest = work / "evidence-manifest.json"
    path = work / "evidence-inputs.json"
    spec = read(manifest)
    assert (spec["protocol"], spec["width"], spec["loss_weight"], spec["input_sha256"]) == (
        PROTOCOL, WIDTHS[0], LOSS_WEIGHT, digest(path))
    questions = spec["questions"]
    assert len(questions) == len({r["id"] for r in questions}) == STEPS
    assert sum(r["anchored_foil"] for r in questions) == STEPS // 2
    data = read(path)
    pairs = {}
    for i, question in enumerate(questions):
        rows = data[2 * i:2 * i + 2]
        assert [(r["id"], r["family"], r["expected"], len(r["ids"])) for r in rows] == [
            (question["id"], question["family"], order, WIDTHS[0]) for order in (0, 1)]
        pairs[question["id"]] = [r["ids"] for r in rows]
    order = sorted(pairs, key=lambda q: stable(f"{PROTOCOL}:{seed}:{q}"))
    packed = torch.tensor([pairs[q] for q in order], dtype=torch.long)
    return packed, digest(manifest), hashlib.sha256(packed.numpy().tobytes()).hexdigest()


def choice_loss(model, projection, tokens, target):
    with mixed_precision():
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state[:, -1]
        logits = F.linear(hidden, projection).float()
    return F.cross_entropy(logits, target)


def pilot_gate(work):
    rows = {}
    for seed, arm, objective in RUNS[:4]:
        path = work / f"train-{seed}-{arm}-{objective}-pilot.json"
        row = read(path)
        assert (row["seed"], row["training_arm"], row["objective"], row["protocol"], row["gpu"]) == (
            seed, arm, objective, PROTOCOL, GPU)
        assert row["evidence_weight"] == (LOSS_WEIGHT if objective == "evidence" else 0.)
        assert [record["step"] for record in row["history"]] == [1, 2, 3]
        assert all(record["preclip_norm"] > 0 and math.isfinite(record["evidence_ce"]) for record in row["history"])
        rows[arm, objective] = row
    fields = ("source_checkpoint_sha256", "initial_adapter_sha256", "training_manifest_sha256", "exposure_sha256",
              "evidence_manifest_sha256", "evidence_exposure_sha256", "teacher_sha256", "parameters")
    assert all(len({row[k] for row in rows.values()}) == 1 for k in fields)
    assert all(rows[arm, "control"]["parameter_sha256"] != rows[arm, "evidence"]["parameter_sha256"] for arm in ARMS)


def train(root, source, work, index, *, pilot=False):
    seed, arm, objective = RUNS[index]
    if not pilot:
        pilot_gate(work)
    assert torch.cuda.get_device_name() == GPU
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, SparseTrainingAttention)
    stack.backend("explicit")
    stack.context(None, False)
    windows, original_identity = identity(work, seed, checkpoint, stack)
    tape_path = work / f"sparse-teacher-{seed}.pt"
    receipt = read(work / f"sparse-teacher-{seed}.json")
    tape_hash = digest(tape_path)
    assert receipt["sha256"] == tape_hash
    frozen = torch.load(tape_path, map_location="cpu", weights_only=True)
    assert original_identity == frozen["identity"] and all(receipt[k] == v for k, v in original_identity.items())
    tape = frozen["tape"].cuda()
    del frozen
    evidence, manifest, exposure = evidence_schedule(work, seed)
    weight = LOSS_WEIGHT if objective == "evidence" else 0.
    signature = original_identity | {"protocol": PROTOCOL, "training_arm": arm, "objective": objective,
        "evidence_weight": weight, "evidence_manifest_sha256": manifest, "evidence_exposure_sha256": exposure,
        "teacher_sha256": tape_hash, "kl": KL, "peak_lr": PEAK_LR}
    name = f"{seed}-{arm}-{objective}" + ("-pilot" if pilot else "")
    restart = work / f"restart-{name}.pt"
    params, optimizer = optimizer_state(model, stack)
    start, elapsed, history = 0, 0., []
    if restart.exists():
        saved = torch.load(restart, map_location="cuda", weights_only=True)
        assert saved["identity"] == signature
        stack.modules.load_state_dict(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        start, elapsed, history = saved["step"], saved["elapsed"], saved["history"]
        del saved

    attention.mode = arm
    targets = torch.arange(2, device="cuda")
    windows, evidence = windows.cuda(), evidence.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    nsteps = 3 if pilot else STEPS
    with attention.installed():
        for step in range(start + 1, nsteps + 1):
            progress = max(0, (step - WARMUP) / (STEPS - WARMUP))
            optimizer.param_groups[0]["lr"] = PEAK_LR * min(1, step / WARMUP) * (.1 + .45 * (1 + math.cos(math.pi * progress)))
            optimizer.zero_grad(set_to_none=True)
            nll, kl = step_loss(model, windows[step - 1:step], tape[step - 1], step)
            (nll + KL * kl).backward()
            paired_loss = torch.zeros((), device="cuda")
            for order in (0, 1):
                tokens = evidence[step - 1, order:order + 1]
                ce = choice_loss(model, projection, tokens, targets[order:order + 1])
                # The weight-zero control processes the same views and runs the same backward graph.
                (ce * (weight / 2)).backward()
                paired_loss += ce.detach() / 2
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            if pilot or step in PROBE_STEPS:
                torch.cuda.synchronize()
                elapsed += perf_counter() - started
                metrics = {"step": step, "seconds": elapsed, "nll": float(nll.detach()), "kl": float(kl.detach()),
                           "evidence_ce": float(paired_loss), "preclip_norm": float(norm)}
                assert all(math.isfinite(v) for v in metrics.values()) and metrics["preclip_norm"] > 0
                history.append(metrics)
                print(name, metrics, flush=True)
                save(restart, {"identity": signature, "adapter": stack.modules.state_dict(),
                               "optimizer": optimizer.state_dict(), "step": step, "elapsed": elapsed, "history": history})
                started = perf_counter()
    parameters = fingerprint(stack.modules.state_dict())
    assert history[-1]["step"] == nsteps and parameters != signature["initial_adapter_sha256"]
    checkpoint_path = work / f"adapter-{name}.pt"
    save(checkpoint_path, {"identity": signature, "adapter": stack.modules.state_dict(), "step": nsteps})
    write_json(work / f"train-{name}.json", signature | {"history": history, "adapter_sha256": digest(checkpoint_path),
        "parameter_sha256": parameters, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "lm_input_tokens": nsteps * WIDTHS[0], "evidence_input_tokens": 2 * nsteps * WIDTHS[0]})


@torch.inference_mode()
def evaluate(root, source, work, index):
    seed, arm, objective = RUNS[index]
    assert torch.cuda.get_device_name() == GPU
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, WindowAttention)
    name = f"{seed}-{arm}-{objective}"
    path = work / f"adapter-{name}.pt"
    receipt = read(work / f"train-{name}.json")
    sha = digest(path)
    assert sha == receipt["adapter_sha256"]
    trained = torch.load(path, map_location="cpu", weights_only=True)
    keys = trained["identity"]
    assert all(receipt[k] == v for k, v in keys.items())
    assert (keys["protocol"], keys["source_checkpoint_sha256"], keys["seed"], keys["training_arm"],
            keys["objective"], trained["step"]) == (PROTOCOL, checkpoint, seed, arm, objective, STEPS)
    stack.modules.load_state_dict(trained["adapter"])
    assert fingerprint(stack.modules.state_dict()) == receipt["parameter_sha256"]
    manifests = [work / p for p in ("transfer-manifest.json", "hotpot-manifest.json", "replication-manifest.json")]
    assert [digest(p) for p in manifests] == read(work / "evidence-manifest.json")["eval_manifest_sha256"]
    transfer, hot, replication = map(read, manifests)
    outcomes = {}
    with attention.installed():
        for width in WIDTHS:
            files = [work / f"{a}-{width}.json" for a in ("transfer", "hotpot")]
            assert [digest(f) for f in files] == [a["fixture"][str(width)]["sha256"] for a in (transfer, hot)]
            prose, old_hotpot = map(read, files)
            extra = work / "replication-inputs.json"
            if width == WIDTHS[-1]:
                assert digest(extra) == replication["input_sha256"]
                fresh = read(extra)
            for policy in ARMS:
                attention.mode = policy
                panel = {"pg19": language_score(model, stack, prose, context=width),
                         "musique": retrieval_score(model, stack, projection, prose, context=width),
                         "hotpot": retrieval_score(model, stack, projection, {"retrieval": old_hotpot}, context=width)}
                if width == WIDTHS[-1]:
                    panel["fresh_hotpot"] = retrieval_score(model, stack, projection, {"retrieval": fresh}, context=width)
                outcomes.setdefault(width, {})[policy] = panel
    write_json(work / f"eval-{name}.json", keys | {"updated_adapter_sha256": sha, "eval_manifest_sha256": list(map(digest, manifests)),
                                                "outcomes": outcomes})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("mode", choices=("pilot", "train", "evaluate"))
    cli.add_argument("index", type=int, choices=range(len(RUNS)))
    a = cli.parse_args()
    if a.mode == "evaluate":
        evaluate(a.root, a.source, a.work, a.index)
    else:
        train(a.root, a.source, a.work, a.index, pilot=a.mode == "pilot")
