#!/usr/bin/env python3
"""Continue matched endpoint adapters with explicit native answerability supervision."""
import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import torch

from audit_kam_natural_data import stable
from eval_kam_backbone_shortlist import load
from eval_kam_long_sparse import language_score, retrieval_score
from kam_adapter_preservation import SEEDS, digest
from kam_evidence_loss import PROBE_STEPS, choice_loss
from kam_live_token_factorial import GPU, PEAK_LR, fingerprint
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from kam_sparse_adapter_training import ARMS, KL, STEPS, WARMUP, WIDTHS, SparseTrainingAttention, identity, optimizer_state, step_loss
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_native_sufficiency_fit import DEPTHS, PROTOCOL
from train_kam_pretrained import save


OBJECTIVES = ("control", "sufficiency")
RUNS = tuple((seed, arm) for seed in SEEDS for arm in OBJECTIVES)
LOSS_WEIGHT = .25


def fixtures(work, label):
    panel = work / "native-sufficiency-broad"
    gate = panel / "input-audit.json"
    certificate = read(gate)
    assert certificate["protocol"] == PROTOCOL and certificate["passed"]
    folder = panel / label
    note = folder / "manifest.json"
    manifest = read(note)
    assert manifest["design"] == label and manifest["evidence_training_sha256"] == digest(work / "evidence-manifest.json")
    assert certificate[f"{label}_eligibility_sha256"] == manifest["input_eligibility_sha256"]
    assert certificate[f"{label}_manifest_sha256"] == digest(note)
    rows = manifest["cases"]
    assert sorted({r["depth"] for r in rows}) == sorted(DEPTHS)
    assert len({r["id"] for r in rows}) == len(rows)
    expect = [(r["id"]+"@"+status, r["family"], order) for r in rows for status in CLASSES for order in (0, 1)]
    inputs = {}
    for width in WIDTHS:
        path = folder / f"answerability-{width}.json"
        assert manifest["input_sha256"][str(width)] == digest(path)
        data = read(path)
        assert [(r["id"], r["family"], r["expected"]) for r in data] == expect
        assert all(len(r["ids"]) == width for r in data)
        inputs[width] = data
    return rows, inputs, digest(note), digest(gate)


def schedule(rows, inputs, seed):
    order = []
    for depth in DEPTHS:
        group = [i for i, q in enumerate(rows) if q["depth"] == depth]
        group.sort(key=lambda i: stable(f"{PROTOCOL}:width:{seed}:"+rows[i]["id"]))
        assert len(group) % len(WIDTHS) == 0
        order.extend((i, WIDTHS[j % len(WIDTHS)]) for j, i in enumerate(group))
    order.sort(key=lambda item: stable(f"{PROTOCOL}:step:{seed}:"+rows[item[0]]["id"]))
    assert len(order) == STEPS
    other_width = next(j for j, (_, width) in enumerate(order) if width != order[0][1])
    order[1], order[other_width] = order[other_width], order[1]
    payload, signature = [], hashlib.sha256()
    for i, width in order:
        records = inputs[width][4*i:4*i+4]
        tokens = torch.tensor([r["ids"] for r in records], dtype=torch.long)
        signature.update(tokens.numpy().tobytes())
        payload.append(tokens)
    return payload, signature.hexdigest()


def warm_start(work, seed, model_sha, stack):
    name = f"{seed}-protected-evidence"
    trained = work / f"adapter-{name}.pt"
    table = read(work / f"eval-{name}.json")
    receipt = read(work / f"train-{name}.json")
    assert digest(trained) == table["updated_adapter_sha256"] == receipt["adapter_sha256"]
    saved = torch.load(trained, map_location="cpu", weights_only=True)
    train = saved["identity"]
    assert (train["seed"], train["training_arm"], train["objective"], train["source_checkpoint_sha256"], saved["step"]) == (
        seed, "protected", "evidence", model_sha, STEPS)
    stack.modules.load_state_dict(saved["adapter"])
    assert fingerprint(stack.modules.state_dict()) == receipt["parameter_sha256"]
    return receipt["adapter_sha256"], receipt["parameter_sha256"]


def pilot_gate(work):
    rows = [read(work / f"native-sufficiency-train-{SEEDS[0]}-{a}-pilot.json") for a in OBJECTIVES]
    fields = ("source_checkpoint_sha256", "warm_adapter_sha256", "warm_parameter_sha256", "fit_fixture_sha256",
              "fit_exposure_sha256", "input_gate_sha256", "teacher_sha256", "exposure_sha256", "training_manifest_sha256")
    assert all(rows[0][k] == rows[1][k] for k in fields)
    assert [p["sufficiency_weight"] for p in rows] == [0., LOSS_WEIGHT]
    assert all([r["step"] for r in p["history"]] == [1, 2, 3] for p in rows)
    assert all({r["width"] for r in p["history"]} == set(WIDTHS) for p in rows)
    assert rows[0]["parameter_sha256"] != rows[1]["parameter_sha256"]


def train(root, source, work, index, *, pilot=False):
    seed, objective = RUNS[index]
    if not pilot:
        pilot_gate(work)
    rows, source_inputs, fixture_hash, gate = fixtures(work, "fit")
    payload, exposure = schedule(rows, source_inputs, seed)
    del source_inputs
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, SparseTrainingAttention)
    stack.backend("explicit")
    stack.context(None, False)
    attention.mode = "protected"
    windows, initial = identity(work, seed, checkpoint, stack)
    tape_file = work / f"sparse-teacher-{seed}.pt"
    teacher = read(work / f"sparse-teacher-{seed}.json")
    frozen = torch.load(tape_file, map_location="cpu", weights_only=True)
    assert teacher["sha256"] == digest(tape_file) and frozen["identity"] == initial
    tape = frozen["tape"].cuda()
    del frozen
    warm_sha, warm_parameters = warm_start(work, seed, checkpoint, stack)
    weight = LOSS_WEIGHT if objective == "sufficiency" else 0.
    signature = initial | {"protocol": PROTOCOL, "objective": objective, "sufficiency_weight": weight,
        "fit_fixture_sha256": fixture_hash, "fit_exposure_sha256": exposure, "input_gate_sha256": gate,
        "warm_adapter_sha256": warm_sha, "warm_parameter_sha256": warm_parameters, "teacher_sha256": teacher["sha256"],
        "fit_widths": list(WIDTHS), "lm_kl": KL, "peak_lr": PEAK_LR}
    name = f"{seed}-{objective}" + ("-pilot" if pilot else "")
    restart = work / f"native-sufficiency-restart-{name}.pt"
    parameters, optimizer = optimizer_state(model, stack)
    start, elapsed, history = 0, 0., []
    if restart.exists():
        saved = torch.load(restart, map_location="cuda", weights_only=True)
        assert saved["identity"] == signature
        stack.modules.load_state_dict(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        start, elapsed, history = saved["step"], saved["elapsed"], saved["history"]
        del saved
    order_targets = torch.arange(2, device="cuda").repeat(2)
    windows = windows.cuda()
    stop = 3 if pilot else STEPS
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stamp = perf_counter()
    with attention.installed():
        for step in range(start+1, stop+1):
            phase = max(0, (step-WARMUP)/(STEPS-WARMUP))
            optimizer.param_groups[0]["lr"] = PEAK_LR * min(1, step/WARMUP) * (.1+.45*(1+math.cos(math.pi*phase)))
            optimizer.zero_grad(set_to_none=True)
            lm, kl = step_loss(model, windows[step-1:step], tape[step-1], step)
            (lm + KL*kl).backward()
            input_tokens = payload[step-1].cuda()
            mean_loss = torch.zeros((), device="cuda")
            for i, tokens in enumerate(input_tokens.split(1)):
                choice = choice_loss(model, projection, tokens, order_targets[i:i+1])
                (weight*choice/4).backward()
                mean_loss += choice.detach()/4
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            if pilot or step in PROBE_STEPS:
                torch.cuda.synchronize()
                elapsed += perf_counter()-stamp
                point = {"step": step, "seconds": elapsed, "lm": float(lm.detach()), "kl": float(kl.detach()),
                         "sufficiency_ce": float(mean_loss), "preclip_norm": float(norm), "width": input_tokens.size(1)}
                assert all(math.isfinite(v) for v in point.values()) and point["preclip_norm"] > 0
                history.append(point)
                save(restart, {"identity": signature, "adapter": stack.modules.state_dict(), "optimizer": optimizer.state_dict(),
                               "step": step, "elapsed": elapsed, "history": history})
                print(name, point, flush=True)
                stamp = perf_counter()
    assert history[-1]["step"] == stop
    parameter_hash = fingerprint(stack.modules.state_dict())
    assert parameter_hash != warm_parameters
    artifact = work / f"native-sufficiency-adapter-{name}.pt"
    save(artifact, {"identity": signature, "step": stop, "adapter": stack.modules.state_dict()})
    write_json(work / f"native-sufficiency-train-{name}.json", signature | {"adapter_sha256": digest(artifact),
               "parameter_sha256": parameter_hash, "history": history, "peak_bytes": torch.cuda.max_memory_allocated()})


@torch.inference_mode()
def load_fitted(root, source, work, index, gate):
    seed, objective = RUNS[index]
    name = f"{seed}-{objective}"
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, WindowAttention)
    receipt_path = work / f"native-sufficiency-train-{name}.json"
    fit = read(receipt_path)
    artifact = work / f"native-sufficiency-adapter-{name}.pt"
    saved = torch.load(artifact, map_location="cpu", weights_only=True)
    assert fit["adapter_sha256"] == digest(artifact) and fit["input_gate_sha256"] == gate
    keys = saved["identity"]
    assert (keys["seed"], keys["objective"], keys["source_checkpoint_sha256"], saved["step"]) == (seed, objective, checkpoint, STEPS)
    assert all(fit[k] == v for k,v in keys.items())
    stack.modules.load_state_dict(saved["adapter"])
    assert fingerprint(stack.modules.state_dict()) == fit["parameter_sha256"]
    return name, keys, fit, receipt_path, model, stack, projection, attention


@torch.inference_mode()
def evaluate(root, source, work, index):
    _, inputs, fixture_hash, gate = fixtures(work, "test")
    name, keys, fit, receipt_path, model, stack, projection, attention = load_fitted(root, source, work, index, gate)
    manifest = work / "transfer-manifest.json"
    pg19 = read(manifest)
    result = {}
    with attention.installed():
        for width, prompts in inputs.items():
            language = work / f"transfer-{width}.json"
            assert digest(language) == pg19["fixture"][str(width)]["sha256"]
            prose = read(language)
            result[str(width)] = {}
            for arm in ARMS:
                attention.mode = arm
                result[str(width)][arm] = {"answerability": retrieval_score(model, stack, projection, {"retrieval": prompts},
                    context=width), "pg19": language_score(model, stack, prose, context=width)}
    write_json(work / f"native-sufficiency-eval-{name}.json", keys | {"adapter_sha256": fit["adapter_sha256"],
        "fit_receipt_sha256": digest(receipt_path), "test_fixture_sha256": fixture_hash,
        "pg19_fixture_sha256": digest(manifest), "outcomes": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=("pilot", "train", "evaluate"))
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    args = parser.parse_args()
    assert torch.cuda.get_device_name() == GPU and (args.mode != "pilot" or args.index < 2)
    if args.mode == "evaluate":
        evaluate(args.root, args.source, args.work, args.index)
    else:
        train(args.root, args.source, args.work, args.index, pilot=args.mode == "pilot")
