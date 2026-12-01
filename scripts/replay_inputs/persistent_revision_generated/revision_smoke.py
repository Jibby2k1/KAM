#!/usr/bin/env python3
"""Generated-only, byte-budgeted persistent revision architecture smoke."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from kam.memory.episodic import EpisodicMemory
from kam.memory.routers import ExactTopKRouter, pairwise_scores


PROTOCOL = "kam-persistent-revision-generated-v1"
SEEDS = tuple(range(181601, 181609))
KEY_BYTES = 5
PAYLOAD_BYTES = 2
RECORD_BYTES = KEY_BYTES + PAYLOAD_BYTES + 1
CAPACITY = 40
STATE_BYTES = CAPACITY * RECORD_BYTES
TAIL_COUNT = 32
KEY_BITS = 8 * KEY_BYTES
PAYLOAD_BITS = 8 * PAYLOAD_BYTES


def encoded_json(payload):
    return (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def as_bytes(tensor):
    return bytes(tensor.reshape(-1).tolist())


def u8(data):
    return torch.tensor(list(data), dtype=torch.uint8)


def bits(tensor):
    return ((tensor.to(torch.int32).unsqueeze(-1) >> torch.arange(8)) & 1).flatten(-2).float()


def encode_keys(tensor):
    return bits(tensor) * 2 - 1


class RevisionStore:
    """Compact typed upsert over visible events. Keep one current row per address."""

    def __init__(self, snapshot=None):
        self.rows = torch.zeros((CAPACITY, RECORD_BYTES), dtype=torch.uint8)
        if snapshot is not None:
            assert len(snapshot) == STATE_BYTES
            self.rows.copy_(u8(snapshot).view_as(self.rows))

    def snapshot(self):
        return as_bytes(self.rows)

    def occupied(self):
        return self.rows[:, -1].bool()

    def matching(self, query):
        return (self.occupied() & (self.rows[:, :KEY_BYTES] == u8(query)).all(-1)).nonzero().flatten()

    def write(self, event):
        assert len(event) == RECORD_BYTES - 1
        key = event[:KEY_BYTES]
        current = self.matching(key)
        assert current.numel() <= 1
        if current.numel():
            index = int(current[0])
            payload = u8(event[KEY_BYTES:])
            current_payload = self.rows[index, KEY_BYTES:-1]
            changed = int((current_payload != payload).sum())
            current_payload.copy_(payload)
            return PAYLOAD_BYTES, changed
        free = (~self.occupied()).nonzero().flatten()
        if not free.numel():
            raise ValueError("capacity exhausted")
        index = int(free[0])
        record = u8(event + b"\x01")
        changed = int((self.rows[index] != record).sum())
        self.rows[index].copy_(record)
        return RECORD_BYTES, changed

    def read_slot(self, slot):
        return None if slot is None else as_bytes(self.rows[slot, KEY_BYTES:-1])

    def exact_slot(self, query):
        matched = self.matching(query)
        assert matched.numel() <= 1
        return int(matched[0]) if matched.numel() else None

    def routed_slot(self, query, router):
        slots = self.occupied().nonzero().flatten()
        if not slots.numel():
            return None
        queries = encode_keys(u8(query)[None])
        keys = encode_keys(self.rows[slots, :KEY_BYTES])
        result = router(queries, keys, support_ids=slots)
        threshold = KEY_BITS if router.metric == "dot" else 0
        if result.scores[0, 0] < threshold:
            return None
        return int(slots[result.indices[0, 0]])

    def swap_payloads(self, left, right):
        assert left != right and self.occupied()[[left, right]].all()
        values = self.rows[[left, right], KEY_BYTES:-1]
        self.rows[[left, right], KEY_BYTES:-1] = values.flip(0)


class LocalMLP(nn.Module):
    """One byte state block and one bounded dirty-byte budget per observation."""

    def __init__(self, hidden=32):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(STATE_BYTES + RECORD_BYTES - 1, hidden), nn.SiLU(), nn.Linear(hidden, STATE_BYTES))
        self.readout = nn.Sequential(nn.Linear(STATE_BYTES + KEY_BYTES, hidden), nn.SiLU(), nn.Linear(hidden, 1 + PAYLOAD_BITS))

    def proposal(self, state, event):
        observation = u8(event).float()
        features = torch.cat((state, observation)) / 255
        candidate = (state + 64 * self.update(features).tanh()).clamp(0, 255)
        rounded = candidate.round()
        order = (rounded.detach() - state.detach()).abs().argsort(descending=True, stable=True)
        positions = order[:RECORD_BYTES]
        return positions, rounded, candidate

    def write(self, state, event):
        assert state.dtype == torch.uint8 and len(event) == RECORD_BYTES - 1
        positions, rounded, _ = self.proposal(state.float(), event)
        new_bytes = rounded[positions].to(torch.uint8)
        changed = int((state[positions] != new_bytes).sum())
        state.scatter_(0, positions, new_bytes)
        return RECORD_BYTES, changed

    def train_step(self, state, event):
        positions, rounded, candidate = self.proposal(state, event)
        # Integer-valued forward state, with a local surrogate for quantization.
        straight_through = rounded.detach() + (candidate - candidate.detach())
        return state.scatter(0, positions, straight_through[positions])

    def logits(self, state, query):
        return self.readout(torch.cat((state.float(), u8(query).float())) / 255)

    def decode(self, logits):
        predicted = (logits >= 0).int()
        if not bool(predicted[0]):
            return None
        return as_bytes((predicted[1:].view(PAYLOAD_BYTES, 8) * (2 ** torch.arange(8))).sum(-1))


def example(seed):
    rng = Random(seed)
    packages = rng.sample(range(256), 1 + 1 + TAIL_COUNT + 1)

    def address(package, codename=0):
        # package, codename, component, architecture, field (Version).
        return bytes((package, codename, 0, 0, 0))

    target = address(packages[0])
    alternate = address(packages[0], 1)
    sham = address(packages[1])
    tail = [address(package) for package in packages[2:-1]]
    unknown = address(packages[-1])
    addresses = [target, alternate, sham, *tail]
    value_count = len(addresses) + 2
    distinct_payloads = [bytes(pair) for pair in zip(rng.sample(range(256), value_count), rng.sample(range(256), value_count))]
    previous = dict(zip(addresses, distinct_payloads))
    latest_target, latest_sham = distinct_payloads[-2:]
    update = {
        "before": None,
        "after": target + latest_target,
        "sham": sham + latest_sham,
        "no_op": alternate + previous[alternate],
        "withheld": None,
    }
    variants = {}
    for view, event in update.items():
        visible = previous.copy()
        if view == "after":
            visible[target] = latest_target
        if view == "sham":
            visible[sham] = latest_sham
        if view == "withheld":
            del visible[target]
        initial_target = None if view == "withheld" else target + previous[target]
        stream = [initial_target, alternate + previous[alternate], sham + previous[sham], event]
        stream.extend(key + previous[key] for key in tail)
        variants[view] = {
            "event_slots": [entry.hex() if entry is not None else None for entry in stream],
            "query": target.hex(),
            "expected": {key.hex(): visible[key].hex() if key in visible else None for key in (target, alternate, sham, unknown)},
        }
    return {"seed": seed, "target": target.hex(), "alternate": alternate.hex(), "sham": sham.hex(), "swap_controls": [key.hex() for key in tail[:2]], "views": variants}


def geometry_check(queries, keys):
    dot = pairwise_scores(queries, keys, "dot")
    radial = pairwise_scores(queries, keys, "negative_l2")
    affine = 2 * dot - keys.square().sum(-1)
    assert torch.equal(radial, affine - queries.square().sum(-1, keepdim=True))
    assert torch.equal(radial, 2 * dot - 2 * KEY_BITS)


def variable_norm_check():
    query = torch.ones((1, KEY_BITS))
    keys = torch.stack((query[0] * .5, query[0] * 2))
    keys[1, -1] *= -1
    dot = pairwise_scores(query, keys, "dot")
    radial = pairwise_scores(query, keys, "negative_l2")
    affine = 2 * dot - keys.square().sum(-1)
    assert int(dot.argmax()) == 1 and int(radial.argmax()) == 0
    assert torch.equal(radial, affine - query.square().sum(-1, keepdim=True))
    return {"dot_candidates": dot[0].tolist(), "radial_candidates": radial[0].tolist(), "affine_dot_candidates": affine[0].tolist()}


def check_swaps(bank, case, routers):
    target, sham = [bytes.fromhex(case[field]) for field in ("target", "sham")]
    target_slot, sham_slot = bank.exact_slot(target), bank.exact_slot(sham)
    left, right = [bank.exact_slot(bytes.fromhex(key)) for key in case["swap_controls"]]
    initial = bank.snapshot()
    active, control = RevisionStore(initial), RevisionStore(initial)
    active.swap_payloads(target_slot, sham_slot)
    control.swap_payloads(left, right)
    active_changes, control_changes = (sum(a != b for a, b in zip(initial, item.snapshot())) for item in (active, control))
    assert active_changes == control_changes == 2 * PAYLOAD_BYTES
    for router in routers:
        assert active.routed_slot(target, router) == control.routed_slot(target, router) == target_slot
    assert active.read_slot(target_slot) == bank.read_slot(sham_slot)
    assert control.read_slot(target_slot) == bank.read_slot(target_slot)


@torch.inference_mode()
def check_fixture(fixture, mlp):
    routers = [ExactTopKRouter(top_k=1, metric=metric, tie_breaking="support_id") for metric in ("negative_l2", "dot")]
    counts = {"episodes": 0, "views": 0, "query_readout_checks": 0, "episodic_reference_reads": 0, "swap_pairs": 0, "unknown_states": 0, "exact_update_locality_checks": 0}
    totals = {"store_written": 0, "store_changed": 0, "mlp_written": 0, "mlp_changed": 0, "visible_observations_per_arm": 0}
    for case in fixture["episodes"]:
        counts["episodes"] += 1
        variants = case["views"]
        assert {record["query"] for record in variants.values()} == {case["target"]}
        assert all(variants["before"]["event_slots"][-TAIL_COUNT:] == view["event_slots"][-TAIL_COUNT:] for view in variants.values())
        target = case["target"]
        old, new = [variants[view]["expected"][target] for view in ("before", "after")]
        assert old is not None and new is not None and old != new
        assert variants["withheld"]["expected"][target] is None
        assert all(variants[view]["expected"][target] == old for view in ("no_op", "sham"))
        sham = case["sham"]
        assert variants["before"]["expected"][sham] != variants["sham"]["expected"][sham]
        snapshots = {}
        for name, view in variants.items():
            counts["views"] += 1
            store = RevisionStore()
            state = torch.zeros(STATE_BYTES, dtype=torch.uint8)
            oracle = {}
            for token in view["event_slots"]:
                if token is None:
                    continue
                event = bytes.fromhex(token)
                if name == "withheld":
                    assert event[:KEY_BYTES].hex() != target
                oracle[event[:KEY_BYTES]] = event[KEY_BYTES:]
                results = [store.write(event), mlp.write(state, event)]
                for prefix, (written, changed) in zip(("store", "mlp"), results):
                    assert 0 <= changed <= written <= RECORD_BYTES
                    totals[f"{prefix}_written"] += written
                    totals[f"{prefix}_changed"] += changed
                totals["visible_observations_per_arm"] += 1

            restored = RevisionStore(store.snapshot())
            snapshots[name] = store.snapshot()
            latent = u8(as_bytes(state))
            assert len(restored.snapshot()) == latent.numel() * latent.element_size() == STATE_BYTES
            assert restored.snapshot() == store.snapshot() and torch.equal(latent, state)
            occupied = store.occupied()
            keys = encode_keys(store.rows[occupied, :KEY_BYTES])
            queries = encode_keys(torch.stack([u8(bytes.fromhex(key)) for key in view["expected"]]))
            geometry_check(queries, keys)
            episodic = EpisodicMemory(CAPACITY, KEY_BITS)
            payload_vectors = torch.zeros_like(keys)
            payload_vectors[:, :PAYLOAD_BYTES] = store.rows[occupied, KEY_BYTES:-1].float()
            episodic.write(keys, payload_vectors)
            for key_hex, value_hex in view["expected"].items():
                query = bytes.fromhex(key_hex)
                expected = bytes.fromhex(value_hex) if value_hex is not None else None
                assert oracle.get(query) == expected
                reference_slot = store.exact_slot(query)
                assert restored.read_slot(reference_slot) == store.read_slot(reference_slot) == expected
                for router in routers:
                    assert restored.routed_slot(query, router) == reference_slot
                eager, reloaded = [mlp.logits(item, query) for item in (state, latent)]
                assert torch.equal(eager, reloaded) and mlp.decode(eager) == mlp.decode(reloaded)
                counts["query_readout_checks"] += 1
                if expected is None:
                    counts["unknown_states"] += 1
                    continue
                routed = episodic(encode_keys(u8(query)[None]))
                assert as_bytes(routed[0, :PAYLOAD_BYTES].to(torch.uint8)) == expected
                counts["episodic_reference_reads"] += 1
            if name == "after":
                check_swaps(store, case, routers)
                counts["swap_pairs"] += 1
        before = snapshots["before"]
        assert snapshots["no_op"] == before
        for view, key in (("after", target), ("sham", sham)):
            row = RevisionStore(before).exact_slot(bytes.fromhex(key))
            changed = {i for i, pair in enumerate(zip(before, snapshots[view])) if pair[0] != pair[1]}
            assert changed == set(range(row * RECORD_BYTES + KEY_BYTES, (row + 1) * RECORD_BYTES - 1))
            counts["exact_update_locality_checks"] += 1
    return counts, totals


def gradient_fixture(mlp, episode):
    view = episode["views"]["after"]
    query = bytes.fromhex(view["query"])
    target = bytes.fromhex(view["expected"][view["query"]])
    train_state = torch.zeros(STATE_BYTES, dtype=torch.float32)
    eval_state = torch.zeros(STATE_BYTES, dtype=torch.uint8)
    for token in view["event_slots"][:4]:
        event = bytes.fromhex(token)
        train_state = mlp.train_step(train_state, event)
        with torch.no_grad():
            mlp.write(eval_state, event)
        assert torch.equal(train_state.detach(), eval_state.float())
    logits = mlp.logits(train_state, query)
    labels = torch.cat((torch.ones(1), bits(u8(target))))
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    for parameters in (mlp.update.parameters(), mlp.readout.parameters()):
        gradients = [param.grad for param in parameters]
        assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
        assert sum(float(grad.abs().sum()) for grad in gradients) > 0
    return {"surrogate_updates": 4, "train_eval_uint8_forward_equal": True, "writer_reader_gradients_finite_nonzero": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(181599)
    mlp = LocalMLP()
    fixture_path = args.out_dir / "generated-fixture.json"
    fixture_path.write_bytes(encoded_json({"protocol": PROTOCOL, "episodes": [example(seed) for seed in SEEDS]}))
    fixture = json.loads(fixture_path.read_bytes())
    counts, totals = check_fixture(fixture, mlp)
    gradients = gradient_fixture(mlp, fixture["episodes"][0])
    source_root = Path(__import__("kam").__file__).resolve().parent
    sources = {path: digest((source_root / path).read_bytes()) for path in ("memory/routers.py", "memory/episodic.py")}
    receipt = {
        "protocol": PROTOCOL,
        "source_sha256": digest(Path(__file__).read_bytes()), "package_source_hashes": sources,
        "fixture_sha256": digest(fixture_path.read_bytes()), "torch": str(torch.__version__),
        "scope": "Generated byte fixture, exact store/readout parity and untrained local MLP execution. No learned comparison or natural data.",
        "counts": counts, "counter_totals": totals, "geometry_variable_norm_stress": variable_norm_check(),
        "geometry_equal_norm_and_key_norm_bias_checks": counts["views"], "mlp_qat_smoke": gradients,
        "storage": {
            "retained_state_bytes_per_episode_per_arm": STATE_BYTES, "retained_state_bits_per_episode_per_arm": STATE_BYTES * 8,
            "event_write_limit_bytes_per_arm": RECORD_BYTES, "store_record_layout_bytes": [KEY_BYTES, PAYLOAD_BYTES, 1],
            "store_capacity": CAPACITY, "local_mlp_shared_frozen_parameter_elements": sum(p.numel() for p in mlp.parameters()),
            "local_mlp_shared_frozen_parameter_bytes": sum(p.numel() * p.element_size() for p in mlp.parameters()),
        },
    }
    (args.out_dir / "smoke.json").write_bytes(encoded_json(receipt))
    print(json.dumps({"counts": counts, "retained_state_bits": STATE_BYTES * 8, "fixture_sha256": receipt["fixture_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
