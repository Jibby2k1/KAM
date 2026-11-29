#!/usr/bin/env python3
"""Add direct block supervision to the matched protected sparse adapter continuation."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import torch

from audit_kam_evidence_loss_bridge_blocks import bridge_cover
from audit_kam_natural_data import stable
from eval_kam_backbone_shortlist import load
from eval_kam_long_sparse import language_score, retrieval_score
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import BLOCK, block_routes
from kam_evidence_loss import PROBE_STEPS, choice_loss, evidence_schedule, pilot_gate
from kam_live_token_factorial import GPU, PEAK_LR, fingerprint
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from kam_query_window_flash import WindowAttention
from kam_route_supervision_protocol import DIRECT_PROTOCOL as PROTOCOL, HEAD_BUDGET_PROTOCOL, HEAD_BUDGET_RECIPES
from kam_route_supervision_protocol import LAYERS, OBJECTIVES, ROUTE_WEIGHT
from kam_route_supervision_protocol import POSITION_HEAD_PROTOCOL, POSITION_HEAD_RECIPES
from kam_sparse_adapter_training import KL, STEPS, WARMUP, WIDTHS, SparseTrainingAttention, identity, optimizer_state, step_loss
from prepare_kam_evidence_loss import LOSS_WEIGHT, PROTOCOL as ENDPOINT_PROTOCOL, read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_route_position_training import PROTOCOL as POSITION_TRAIN_PROTOCOL, SHIFTS, reorder
from probe_kam_route_gradients import final_tile_proxy
from train_kam_pretrained import save

RUNS = tuple((seed, objective) for seed in SEEDS for objective in OBJECTIVES)
HEAD_BUDGET_RUNS = tuple((seed, recipe) for seed in SEEDS for recipe in HEAD_BUDGET_RECIPES)
POSITION_HEAD_RUNS = tuple((seed, recipe) for seed in SEEDS for recipe in POSITION_HEAD_RECIPES)


def run_family(head_budget, position_train, *, question_route=False):
    if question_route:
        from prepare_kam_query_routing_fit import PROTOCOL as QUERY_ROUTE_PROTOCOL
        assert position_train and not head_budget
        return RUNS, QUERY_ROUTE_PROTOCOL, "question-route"
    if head_budget and position_train:
        return POSITION_HEAD_RUNS, POSITION_HEAD_PROTOCOL, "position-head"
    if head_budget:
        return HEAD_BUDGET_RUNS, HEAD_BUDGET_PROTOCOL, "head-budget"
    if position_train:
        return RUNS, POSITION_TRAIN_PROTOCOL, "position"
    return RUNS, PROTOCOL, "direct"


class RouteLossAttention(SparseTrainingAttention):
    positives = None
    competitor = None
    head_budget = None

    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if self.positives is not None and module.layer_idx in LAYERS:
            logits = final_tile_proxy(q, k)
            positives = logits.index_select(-1, self.positives - 1)
            if self.competitor is None:
                per_head = logits.logsumexp(-1) - positives.logsumexp(-1)
            else:
                alternative = logits.index_select(-1, self.competitor - 1)
                gold_logmean = positives.logsumexp(-1) - math.log(self.positives.numel())
                other_logmean = alternative.logsumexp(-1) - math.log(self.competitor.numel())
                per_head = torch.nn.functional.softplus(other_logmean - gold_logmean)
            if self.head_budget is not None:
                per_head = per_head.topk(self.head_budget, dim=1, largest=False).values
            self.route_losses[module.layer_idx] = per_head.mean()
        return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)


class CoverageAttention(WindowAttention):
    positives = None

    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if self.positives is not None and self.mode == "protected" and module.layer_idx in LAYERS:
            routes = block_routes(q, k, keep_first=True)[..., -1, :]
            self.hits[module.layer_idx] = float((routes[..., None] == self.positives).any(dim=(-1, -2)).float().mean())
        return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)


def choice_targets(work, seed, placement=None):
    evidence, fixture, exposure = evidence_schedule(work, seed)
    audit = work / "bridge-block-audit.json"
    labels = read(audit)
    assert labels["training_manifest_sha256"] == fixture
    questions = labels["questions"]
    order = sorted(questions, key=lambda q: stable(f"{ENDPOINT_PROTOCOL}:{seed}:{q}"))
    assert len(order) == evidence.size(0) == STEPS
    keys = [[b for b in questions[q]["blocks"] if b > 0] for q in order]
    if placement is not None:
        assert placement["protocol"] == POSITION_TRAIN_PROTOCOL and placement["source_manifest_sha256"] == fixture
        assert placement["source_bridge_labels_sha256"] == digest(audit)
        assert placement["source_inputs_sha256"] == digest(work / "evidence-inputs.json")
        positions = placement["placement_by_seed"][str(seed)]
        assert set(positions) == set(order) and set(positions.values()) == set(SHIFTS)
        schedules, keys = [], []
        for q, pair in zip(order, evidence.tolist(), strict=True):
            span = placement["positions"][q]
            shift = positions[q]
            schedules.append([reorder(p, span["span"], shift) for p in pair])
            keys.append(sorted({(i+shift)//BLOCK for hits in span["mentions"] for i in hits} - {0}))
        evidence = torch.tensor(schedules, dtype=evidence.dtype)
        exposure = sha256(evidence.numpy().tobytes()).hexdigest()
    assert all(k and max(k) < WIDTHS[0] // BLOCK - 1 for k in keys)
    return evidence, [torch.tensor(k, device="cuda") for k in keys], fixture, exposure, digest(audit)


def query_route_schedule(work, seed, fixture):
    from prepare_kam_query_routing_fit import PROTOCOL as QUERY_ROUTE_PROTOCOL

    folder = work / "question-route-fit"
    path, manifest = folder / "train-inputs.json", folder / "train-manifest.json"
    spec = read(manifest)
    pairs = read(path)
    assert spec["protocol"] == QUERY_ROUTE_PROTOCOL and spec["source_sha256"] == fixture
    assert spec["input_sha256"] == digest(path) and len(pairs) == len(spec["pairs"]) == 64
    lookup = {}
    for case, prompts in zip(spec["pairs"], pairs, strict=True):
        orientation = int(stable(f"{QUERY_ROUTE_PROTOCOL}:{seed}:{case['id']}")[:12], 16) % 2
        for i in range(2):
            payload = prompts[f"{orientation}{i}"]
            assert payload["id"] == case["id"] and stable(payload["question"]) == case["question_sha256"][i]
            a, b = case["block_targets"][orientation]
            assert a and b and not set(a)&set(b)
            assert all(0 < block < WIDTHS[0] // BLOCK - 2 for block in (*a, *b))
            lookup[payload["question"]] = (payload["ids"], (a,b)[orientation^i], (a,b)[1^(orientation^i)])
    order = sorted(lookup, key=lambda q: stable(f"{ENDPOINT_PROTOCOL}:{seed}:{q}"))
    assert len(order) == STEPS and set(order) == {row["id"] for row in read(work/"evidence-manifest.json")["questions"]}
    rows = [lookup[q] for q in order]
    tokens = torch.tensor([r[0] for r in rows])
    assert tokens.shape == (STEPS,WIDTHS[0])
    labels = [(torch.tensor(a,device="cuda"),torch.tensor(b,device="cuda")) for _,a,b in rows]
    return tokens.cuda(), labels, digest(manifest), sha256(tokens.numpy().tobytes()).hexdigest()


def train(root, source, work, index, pilot=False, *, head_budget=False, position_train=False, question_route=False):
    runs, protocol, prefix = run_family(head_budget, position_train, question_route=question_route)
    seed, objective = runs[index]
    if head_budget:
        weight, heads = HEAD_BUDGET_RECIPES[objective]
    else:
        weight = ROUTE_WEIGHT if objective == OBJECTIVES[1] else 0.
        heads = None
    assert torch.cuda.get_device_name() == GPU
    pilot_gate(work)
    if not pilot:
        expected = [recipe for seed, recipe in runs if seed == SEEDS[0]]
        checks = [read(work / f"{prefix}-train-{SEEDS[0]}-{o}-pilot.json") for o in expected]
        assert len({r["parameter_sha256"] for r in checks}) == len(expected)
        assert all(len(r["history"]) == 3 for r in checks)
        match = ("source_checkpoint_sha256", "initial_adapter_sha256", "exposure_sha256", "evidence_exposure_sha256", "teacher_sha256")
        assert all(all(row[k] == checks[0][k] for k in match) for row in checks)
        if question_route:
            assert checks[0]["query_route_fixture_sha256"] == checks[1]["query_route_fixture_sha256"]
            assert checks[0]["query_route_exposure_sha256"] == checks[1]["query_route_exposure_sha256"]
        if head_budget and position_train:
            control = read(work / f"position-train-{SEEDS[0]}-{OBJECTIVES[0]}-pilot.json")
            assert all(checks[0][k] == control[k] for k in (*match, "position_plan_sha256"))
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, RouteLossAttention)
    stack.backend("explicit")
    stack.context(None, False)
    attention.mode = "protected"
    attention.head_budget = heads
    windows, original = identity(work, seed, checkpoint, stack)
    teacher_path = work / f"sparse-teacher-{seed}.pt"
    teacher_receipt = read(work / f"sparse-teacher-{seed}.json")
    tea_sha = digest(teacher_path)
    saved_teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    assert saved_teacher["identity"] == original and teacher_receipt["sha256"] == tea_sha
    tape = saved_teacher["tape"].cuda()
    del saved_teacher
    placement_path = work / "route-position-training.json"
    placement = read(placement_path) if position_train else None
    evidence, bridge, fixture, exposure, bridge_sha = choice_targets(work, seed, placement)
    signature = original | {"protocol": protocol, "objective": objective, "route_weight": weight,
        "bridge_sha256": bridge_sha, "evidence_manifest_sha256": fixture, "evidence_exposure_sha256": exposure,
        "teacher_sha256": tea_sha, "peak_lr": PEAK_LR, "lm_kl": KL, "endpoint_weight": LOSS_WEIGHT}
    if head_budget:
        signature["auxiliary_query_head_budget"] = heads
    if position_train:
        signature["position_plan_sha256"] = digest(placement_path)
    auxiliary = None
    if question_route:
        auxiliary, auxiliary_targets, aux_fixture, aux_exposure = query_route_schedule(work, seed, fixture)
        signature["query_route_fixture_sha256"] = aux_fixture
        signature["query_route_exposure_sha256"] = aux_exposure
    name = f"{seed}-{objective}" + ("-pilot" if pilot else "")
    restart = work / f"{prefix}-restart-{name}.pt"
    params, outer = optimizer_state(model, stack)
    start, elapsed, history = 0, 0., []
    if restart.is_file():
        state = torch.load(restart, map_location="cuda", weights_only=True)
        assert state["identity"] == signature
        stack.modules.load_state_dict(state["adapter"])
        outer.load_state_dict(state["optimizer"])
        start, elapsed, history = state["step"], state["elapsed"], state["history"]
        del state
    targets = torch.arange(2, device="cuda")
    windows, evidence = windows.cuda(), evidence.cuda()
    end = 3 if pilot else STEPS
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stamp = perf_counter()
    with attention.installed():
        for step in range(start + 1, end + 1):
            progress = max(0, (step - WARMUP) / (STEPS - WARMUP))
            outer.param_groups[0]["lr"] = PEAK_LR * min(1, step / WARMUP) * (.1 + .45 * (1 + math.cos(math.pi * progress)))
            outer.zero_grad(set_to_none=True)
            lm, kl = step_loss(model, windows[step - 1:step], tape[step - 1], step)
            (lm + KL * kl).backward()
            mean_ce = torch.zeros((), device="cuda")
            mean_route = torch.zeros((), device="cuda")
            for order in range(2):
                attention.positives = None if question_route else bridge[step - 1]
                attention.route_losses = {}
                ce = choice_loss(model, projection, evidence[step - 1, order:order + 1], targets[order:order + 1])
                attention.positives = None
                if question_route:
                    assert not attention.route_losses
                    (LOSS_WEIGHT * ce / 2).backward()
                else:
                    assert set(attention.route_losses) == set(LAYERS)
                    route = torch.stack(list(attention.route_losses.values())).mean()
                    ((LOSS_WEIGHT * ce + weight * route) / 2).backward()
                    mean_route += route.detach() / 2
                mean_ce += ce.detach() / 2
                attention.route_losses.clear()
            if question_route:
                attention.positives, attention.competitor = auxiliary_targets[step - 1]
                with mixed_precision():
                    model.model(input_ids=auxiliary[step - 1:step], use_cache=False)
                attention.positives = attention.competitor = None
                assert set(attention.route_losses) == set(LAYERS)
                route = torch.stack(list(attention.route_losses.values())).mean()
                (weight * route).backward()
                mean_route += route.detach()
                attention.route_losses.clear()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            outer.step()
            if pilot or step in PROBE_STEPS:
                torch.cuda.synchronize()
                elapsed += perf_counter() - stamp
                point = {"step": step, "seconds": elapsed, "lm": float(lm.detach()), "kl": float(kl.detach()),
                         "endpoint": float(mean_ce), "route": float(mean_route), "grad_norm": float(norm)}
                assert all(math.isfinite(v) for v in point.values()) and point["grad_norm"] > 0
                history.append(point)
                save(restart, {"identity": signature, "adapter": stack.modules.state_dict(), "optimizer": outer.state_dict(),
                               "step": step, "elapsed": elapsed, "history": history})
                print(name, point, flush=True)
                stamp = perf_counter()
    parameter_hash = fingerprint(stack.modules.state_dict())
    assert history[-1]["step"] == end and parameter_hash != signature["initial_adapter_sha256"]
    path = work / f"{prefix}-adapter-{name}.pt"
    save(path, {"identity": signature, "step": end, "adapter": stack.modules.state_dict()})
    write_json(work / f"{prefix}-train-{name}.json", signature | {"adapter_sha256": digest(path),
               "parameter_sha256": parameter_hash, "history": history, "peak_bytes": torch.cuda.max_memory_allocated()})


def annotate(root, holdout):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    manifest = holdout / "twowiki-manifest.json"
    spec = read(manifest)
    assert spec["tokenizer_sha256"] == digest(tokenizer_path) and spec["previous_fixture_sha256"]
    raw = {r["id"]: r for r in read(holdout / "twowiki-raw.json")["cases"]}
    targets = {}
    for width in WIDTHS:
        path = holdout / f"twowiki-{width}.json"
        assert digest(path) == spec["fixture"][str(width)]["sha256"]
        prompts = read(path)
        for j in range(0, len(prompts), 2):
            pair = prompts[j:j + 2]
            question = pair[0]["id"]
            assert pair[1]["id"] == question
            target = bridge_cover(tokenizer, raw[question], pair)
            assert question not in targets or target == targets[question]
            targets[question] = target
    write_json(holdout / "bridge-targets.json", {"protocol": PROTOCOL, "manifest_sha256": digest(manifest), "targets": targets})


def load_updated(root, source, work, index, attention_type=CoverageAttention, *, head_budget=False, position_train=False,
                 question_route=False):
    runs, protocol, prefix = run_family(head_budget, position_train, question_route=question_route)
    seed, objective = runs[index]
    name = f"{seed}-{objective}"
    path = work / f"{prefix}-adapter-{name}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    receipt = read(work / f"{prefix}-train-{name}.json")
    assert saved["step"] == STEPS and digest(path) == receipt["adapter_sha256"]
    keys = saved["identity"]
    assert keys["seed"] == seed and keys["objective"] == objective
    assert keys["protocol"] == protocol
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, attention_type)
    assert checkpoint == keys["source_checkpoint_sha256"] and all(receipt[k] == v for k, v in keys.items())
    stack.modules.load_state_dict(saved["adapter"])
    assert fingerprint(stack.modules.state_dict()) == receipt["parameter_sha256"]
    return name, keys, receipt["adapter_sha256"], model, stack, projection, attention


@torch.inference_mode()
def score_2wiki(work, keys, model, stack, projection, attention):
    holdout = work / "direct-route-holdout"
    spec, ann = (holdout / n for n in ("twowiki-manifest.json", "bridge-targets.json"))
    manifest, labels = map(read, (spec, ann))
    assert labels["manifest_sha256"] == digest(spec) and manifest["training_manifest_sha256"] == keys["evidence_manifest_sha256"]
    transfer_path = work / "transfer-manifest.json"
    transfer = read(transfer_path)
    outcomes = {}
    with attention.installed():
        for width in WIDTHS:
            language, retrieval = work / f"transfer-{width}.json", holdout / f"twowiki-{width}.json"
            assert digest(language) == transfer["fixture"][str(width)]["sha256"]
            assert digest(retrieval) == manifest["fixture"][str(width)]["sha256"]
            prose, rows = map(read, (language, retrieval))
            views = {}
            for policy in ("flash", "protected"):
                attention.mode = policy
                perplexity = language_score(model, stack, prose, context=width)
                accuracy, hits = [], []
                for j in range(0, len(rows), 2):
                    pair = rows[j:j + 2]
                    assert pair[0]["id"] == pair[1]["id"]
                    target = labels["targets"][pair[0]["id"]]
                    nonforced = [b for b in target["blocks"] if b > 0]
                    attention.positives = torch.tensor(nonforced, device="cuda") if nonforced and policy == "protected" else None
                    attention.hits = {}
                    accuracy.extend(retrieval_score(model, stack, projection, {"retrieval": pair}, context=width))
                    if attention.positives is not None:
                        assert set(attention.hits) == set(LAYERS)
                        hits.append({"id": pair[0]["id"], "layer_head_hit_fraction": attention.hits})
                    attention.positives = None
                views[policy] = {"pg19": perplexity, "retrieval": accuracy, "bridge_hits": hits}
            outcomes[str(width)] = views
    return {"transfer_sha256": digest(transfer_path), "holdout_sha256": digest(spec),
            "labels_sha256": digest(ann), "outcomes": outcomes}


def evaluate(root, source, work, index):
    name, keys, adapter_sha, model, stack, projection, attention = load_updated(root, source, work, index)
    results = score_2wiki(work, keys, model, stack, projection, attention)
    write_json(work / f"direct-eval-{name}.json", keys | {"adapter_sha256": adapter_sha} | results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        p.add_argument(arg, type=Path)
    p.add_argument("mode", choices=("annotate", "pilot", "train", "evaluate"))
    p.add_argument("index", type=int, nargs="?", choices=range(len(RUNS)))
    a = p.parse_args()
    if a.mode == "annotate":
        annotate(a.root, a.work / "direct-route-holdout")
    elif a.mode == "evaluate":
        evaluate(a.root, a.source, a.work, a.index)
    else:
        train(a.root, a.source, a.work, a.index, pilot=a.mode == "pilot")
