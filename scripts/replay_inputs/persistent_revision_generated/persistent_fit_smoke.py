"""Fit-only canary for a retained-byte recurrent baseline on generated revisions."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def load_source(source):
    spec = importlib.util.spec_from_file_location("persistent_revision", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generated_rows(api):
    rows, queries, presence, payload = [], [], [], []
    order = ("before", "after", "sham", "no_op", "withheld")
    for seed in range(188101, 188109):
        case = api.example(seed)
        emissions = []
        for view in order:
            record = case["views"][view]
            neutral = record["event_slots"][-1]
            observed = [bytes.fromhex(value or neutral) for value in record["event_slots"]]
            query = bytes.fromhex(record["query"])
            gold = record["expected"][record["query"]]
            bank = api.RevisionStore()
            for event in observed:
                bank.write(event)
            selected = bank.exact_slot(query)
            read = None if selected is None else bank.read_slot(selected)
            assert read == (None if gold is None else bytes.fromhex(gold))
            rows.append([list(event) for event in observed])
            queries.append(list(query))
            emissions.append(query)
            presence.append(gold is not None)
            payload.append(list(bytes(api.PAYLOAD_BYTES) if gold is None else bytes.fromhex(gold)))
        assert len(set(emissions)) == 1
    return tuple(torch.as_tensor(values) for values in (rows, queries, presence, payload))


def update_batched(model, state, observations, width):
    encoded = torch.cat((state, observations), dim=-1) / 255
    proposal = (state + 64 * model.update(encoded).tanh()).clamp(0, 255)
    rounded = proposal.round()
    change = (rounded.detach() - state.detach()).abs()
    indexes = change.argsort(dim=-1, descending=True, stable=True)[..., :width]
    straight_through = rounded.detach() + (proposal - proposal.detach())
    return state.scatter(1, indexes, straight_through.gather(1, indexes))


def evaluate_batched(api, model, stream, queries):
    state = torch.zeros((len(stream), api.STATE_BYTES), dtype=torch.float32)
    for observation in stream.unbind(1):
        state = update_batched(model, state, observation.float(), api.RECORD_BYTES)
    logits = model.readout(torch.cat((state, queries.float()), dim=-1) / 255)
    return state, logits


def score_output(logits, present, expected_bits):
    match_presence = ((logits[:, 0] >= 0) == present)
    match_value = ((logits[:, 1:] >= 0) == expected_bits.bool()).all(dim=1)
    exact = match_presence & (~present | match_value)
    return {"joint_cases": int(exact.reshape(-1, 5).all(dim=1).sum()),
            "view_count": int(exact.sum()), "presence_count": int(match_presence.sum())}


def run(source, output):
    torch.set_num_threads(1)
    torch.manual_seed(188129)
    api = load_source(source)
    stream, queries, present, payload = generated_rows(api)
    gold_bits = api.bits(payload)
    model = api.LocalMLP(hidden=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = (0, 8, 16, 32, 64, 96)
    log = {}
    for step in range(schedule[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        _, scores = evaluate_batched(api, model, stream, queries)
        presence_loss = F.binary_cross_entropy_with_logits(scores[:, 0], present.float())
        payload_loss = F.binary_cross_entropy_with_logits(scores[present, 1:], gold_bits[present])
        loss = presence_loss + payload_loss
        assert torch.isfinite(loss)
        if step in schedule:
            log[str(step)] = {"presence_loss": float(presence_loss.detach()),
                              "payload_loss": float(payload_loss.detach()),
                              **score_output(scores.detach(), present, gold_bits)}
        if step < schedule[-1]:
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
    deployment_states, deployment_logits = [], []
    with torch.no_grad():
        reference, scores = evaluate_batched(api, model, stream, queries)
        for records, key in zip(stream, queries, strict=True):
            state = torch.zeros(api.STATE_BYTES, dtype=torch.uint8)
            for event in records:
                _, changed = model.write(state, bytes(event.tolist()))
                assert changed <= api.RECORD_BYTES
            deployment_states.append(state)
            deployment_logits.append(model.logits(state, bytes(key.tolist())))
    report = {
        "protocol": "kam-generated-retained-mlp-fit-canary-v1",
        "scope": "Fit-only generated engineering canary, with no holdout performance claim.",
        "prototype_source_sha256": sha256(source.read_bytes()).hexdigest(),
        "canary_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "retained_bits": 8 * api.STATE_BYTES, "write_bytes_ceiling": api.RECORD_BYTES,
        "same_observations_per_view": stream.shape[1], "cases": len(present) // 5,
        "views": len(present), "mlp_trainable_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer_steps": schedule[-1], "fit_trace": log,
        "batched_deployment_state_bitwise": torch.equal(reference.to(torch.uint8), torch.stack(deployment_states)),
        "batched_deployment_logits_max_abs": float((scores - torch.stack(deployment_logits)).abs().max()),
        "deployed_fit_scores": score_output(torch.stack(deployment_logits), present, gold_bits),
    }
    output.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["fit_trace"], sort_keys=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.source, args.output)
