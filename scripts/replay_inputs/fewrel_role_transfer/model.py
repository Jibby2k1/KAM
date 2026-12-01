"""Inference-visible matched Q/K orientation heads for the FewRel source task."""
from functools import lru_cache
from hashlib import blake2b, sha256
import json
import math
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
from unicodedata import normalize

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

QUERY_BUCKETS = 96
KEY_BUCKETS = 384
HIDDEN = 48
OUTPUT = 32
PARAMETERS = (QUERY_BUCKETS + 1 + KEY_BUCKETS + 4) * HIDDEN + 2 * HIDDEN * OUTPUT + 1
ARMS = {"affine": (False, False), "silu_query": (True, False),
        "silu_key": (False, True), "silu_both": (True, True)}
PROTOCOL = Path(__file__).with_name("protocol.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_file(path):
    return json.loads(path.read_text())


def json_lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def norm(s):
    return normalize("NFKC", s).casefold()


@lru_cache(maxsize=100000)
def hash_event(event, buckets):
    number = int.from_bytes(blake2b(event.encode(), digest_size=8).digest(), "little")
    return (number >> 1) % buckets, 1 if number & 1 else -1


def ngrams(words, tag):
    yield from (f"{tag}/u/{word}" for word in words)
    yield from (f"{tag}/b/{a}/{b}" for a, b in zip(words, words[1:]))


def hashed(events, buckets):
    result = np.zeros(buckets, dtype=np.float32)
    for event, value in events:
        index, sign = hash_event(event, buckets)
        result[index] += sign * value
    count = float(np.sqrt(np.dot(result, result)))
    if count:
        result /= count
    return result


@lru_cache(maxsize=512)
def query_feature(label, gloss):
    words = re.findall(r"\w+|[^\w\s]", norm(f"{label} {gloss}"))
    return np.concatenate((hashed(((event, 1.) for event in ngrams(words, "rel")), QUERY_BUCKETS),
                           np.ones(1, dtype=np.float32)))


def key_features(tokens, spans, literal):
    """Mask both candidate mentions and keep the candidate's visible local context."""
    start, stop = map(np.asarray, zip(*spans, strict=True))
    assert start.shape == stop.shape == (2,)
    assert np.all((start >= 0) & (stop > start) & (stop <= len(tokens)))
    assert stop[0] <= start[1] or stop[1] <= start[0]
    tokens = list(map(norm, tokens))
    span_start = {int(idx): j for j, idx in enumerate(start)}
    words, locations = [], [None, None]
    offset = 0
    while offset < len(tokens):
        if (candidate := span_start.get(offset)) is not None:
            locations[candidate] = len(words)
            words.append("[endpoint]")
            offset = int(stop[candidate])
        else:
            words.append(tokens[offset])
            offset += 1
    features = []
    for candidate, center in enumerate(locations):
        before = words[max(0, center - 12):center]
        after = words[center + 1:center + 13]
        events = [(event, 1.) for event in (*ngrams(before, "left"), *ngrams(after, "right"))]
        for sequence, tag in ((list(reversed(before)), "left"), (after, "right")):
            events.extend((f"{tag}/adj/{distance}/{word}", 1.)
                          for distance, word in enumerate(sequence[:4], 1))
        if literal:
            own = tokens[start[candidate]:stop[candidate]]
            other = tokens[start[1-candidate]:stop[1-candidate]]
            events.extend((event, .5) for event in (*ngrams(own, "own"), *ngrams(other, "other")))
        pos = np.asarray([1., (2*center + 1)/len(words)-1.,
                          (locations[1-candidate]-center)/max(len(words)-1, 1),
                          min(float(stop[candidate]-start[candidate])/8., 1.) if literal else 0.],
                         dtype=np.float32)
        features.append(np.concatenate((hashed(events, KEY_BUCKETS), pos)))
    return np.stack(features)


class Head(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = ARMS[arm]
        self.q_in = nn.Linear(QUERY_BUCKETS + 1, HIDDEN, bias=False)
        self.q_out = nn.Linear(HIDDEN, OUTPUT, bias=False)
        self.k_in = nn.Linear(KEY_BUCKETS + 4, HIDDEN, bias=False)
        self.k_out = nn.Linear(HIDDEN, OUTPUT, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(12.)))
        assert sum(p.numel() for p in self.parameters()) == PARAMETERS

    def forward(self, query, candidates):
        q, k = self.q_in(query), self.k_in(candidates)
        q = F.silu(q) if self.arm[0] else q
        k = F.silu(k) if self.arm[1] else k
        q = F.normalize(self.q_out(q), dim=-1)
        k = F.normalize(self.k_out(k), dim=-1)
        return (k * q.unsqueeze(-2)).sum(-1) * self.log_temperature.clamp(0., math.log(100.)).exp()


def state_hash(model):
    return sha256(b"".join(p.detach().float().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()


def role_margin(scores, role, gold):
    first_minus_second = scores[..., 0] - scores[..., 1]
    return first_minus_second * (1 - 2 * role) * (1 - 2 * gold)


def metrics(margins):
    margins = margins.detach().cpu()
    ok = margins > 0
    correct = ok.reshape(len(ok), -1).all(-1)
    return {"pair_em": float(correct.to(torch.float64).mean()),
            "view_accuracy": float(ok.to(torch.float64).mean()),
            "nll": float(F.softplus(-margins).to(torch.float64).mean()),
            "pairs": len(margins), "ties": int((margins == 0).sum())}, correct


def encode(reader, out, *, literal):
    """Produce features blind to family/role provenance, gold slots or annotation IDs."""
    started = perf_counter()
    ids, requests, candidates, roles = [], [], [], []
    cache = {}
    for row in json_lines(reader):
        assert set(row) == {"id", "asked_role", "relation_label", "relation_gloss", "tokens", "candidate_spans"}
        assert row["asked_role"] in {"subject", "object"}
        ids.append(row["id"])
        roles.append(int(row["asked_role"] == "object"))
        requests.append(query_feature(row["relation_label"], row["relation_gloss"]))
        tokens = tuple(row["tokens"])
        spans = tuple(tuple(s) for s in row["candidate_spans"])
        assert len(spans) == 2 and spans[0] != spans[1]
        ordered = tuple(sorted(spans))
        index = tokens, ordered
        if index not in cache:
            cache[index] = key_features(tokens, ordered, literal)
        keys = cache[index]
        candidates.append(keys if ordered == spans else keys[::-1])
    assert len(ids) == len(set(ids)) and len(ids) > 0
    query, key = np.stack(requests), np.stack(candidates)
    assert np.isfinite(query).all() and np.isfinite(key).all()
    with out.open("xb") as stream:
        np.savez(stream, id=np.asarray(ids), query=query, candidates=key, role=np.asarray(roles, dtype=np.int8))
    return {"reader_sha256": digest(reader), "features_sha256": digest(out), "rows": len(ids),
            "unique_context_span_pairs": len(cache), "wall_seconds": perf_counter() - started}


class Features:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as data:
            self.lookup = {item: i for i, item in enumerate(data["id"])}
            self.query = torch.from_numpy(data["query"]).to(device)
            self.candidates = torch.from_numpy(data["candidates"]).to(device)
            self.role = torch.from_numpy(data["role"]).to(device)
        self.device = device

    def take(self, labels, *, full):
        pairs = {}
        for row in labels:
            pair = pairs.setdefault(row["pair_id"], {})
            views = pair.setdefault(row["source_id"], {})
            index = (row["asked_role"] == "object", bool(row["layout_reversed"]))
            assert index not in views
            views[index] = row
        order, target, earlier = [], [], []
        for pair_id in sorted(pairs):
            contexts = pairs[pair_id]
            assert len(contexts) == 2
            codes = []
            keys, labels, ordinals = [], [], []
            for source_id in sorted(contexts):
                views = contexts[source_id]
                assert set(views) == {(False, False), (False, True), (True, False), (True, True)}
                first = views[False, False]
                codes.append(bool(first["head_first"]))
                for (role, layout), case in sorted(views.items()):
                    assert int(case["gold_slot"]) == (int(first["gold_slot"]) ^ role ^ layout)
                    if full or not (role or layout):
                        index = self.lookup[case["id"]]
                        keys.append(index)
                        labels.append(int(case["gold_slot"]))
                        # The later-layout flip reverses which presented slot the earlier span occupies.
                        earlier_index = int(not (codes[-1] ^ bool(first["gold_slot"])))
                        ordinals.append(earlier_index ^ layout ^ role)
            assert codes in ([True, False], [False, True])
            order.append(keys)
            target.append(labels)
            earlier.append(ordinals)
        order = torch.tensor(order, dtype=torch.long, device=self.device)
        gold = torch.tensor(target, dtype=torch.long, device=self.device)
        return self.query[order], self.candidates[order], self.role[order], gold, earlier


@torch.inference_mode()
def evaluate(model, batch, *, knockout=False):
    query, key, role, gold, _ = batch
    if knockout:
        query = torch.zeros_like(query)
        query[..., -1] = 1.
    scores = model(query, key)
    margins = role_margin(scores, role, gold)
    if margins.shape[1] == 8:
        views = margins.reshape(len(margins), 2, 4)
        torch.testing.assert_close(views, views[:, :, :1].expand_as(views), atol=2e-5, rtol=1e-5)
        assert torch.equal(views > 0, (views[:, :, :1] > 0).expand_as(views))
    return metrics(margins)


def train_fold(anonymous, dataset, result, fold, spec):
    train = anonymous.take(json_lines(dataset / f"labels-{fold['fit']}.jsonl"), full=False)
    dev = anonymous.take(json_lines(dataset / f"labels-{fold['development']}.jsonl"), full=False)
    path = result / f"held-out-{fold['test']}"
    path.mkdir()
    training = spec["training"]
    seeds, rates, epochs = training["paired_seeds"], training["learning_rates"], training["epochs"]
    banks, initialization = {}, {}
    wall = perf_counter()
    for arm in ARMS:
        for rate in rates:
            for seed in seeds:
                torch.manual_seed(seed)
                model = Head(arm).to(anonymous.device)
                start_hash = state_hash(model)
                if seed not in initialization:
                    initialization[seed] = start_hash
                assert initialization[seed] == start_hash
                optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
                generator = torch.Generator().manual_seed(seed)
                for epoch in range(1, 1 + max(epochs)):
                    order = torch.randperm(len(train[0]), generator=generator).to(anonymous.device)
                    for indices in order.split(32):
                        query, keys, role, gold = [field[indices] for field in train[:4]]
                        scores = model(query, keys)
                        loss = F.softplus(-role_margin(scores, role, gold)).mean()
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                    if epoch not in epochs:
                        continue
                    dev_metrics, _ = evaluate(model, dev)
                    assert all(math.isfinite(x) for x in dev_metrics.values())
                    file = path / f"{arm}-{rate:g}-{seed}-{epoch}.pt"
                    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, file)
                    result_row = dev_metrics | {"file": file.name, "checkpoint_sha256": digest(file)}
                    banks.setdefault((arm, rate, epoch), {})[seed] = result_row
    selected = {}
    for arm in ARMS:
        def selection_key(item):
            _, rate, epoch = item
            results = banks[item].values()
            return -mean(r["pair_em"] for r in results), mean(r["nll"] for r in results), rate, epoch
        chosen = min((item for item in banks if item[0] == arm), key=selection_key)
        selected[arm] = {"rate": chosen[1], "epoch": chosen[2], "development": banks[chosen]}
    return {"split": fold, "choices": selected, "training_wall_seconds": perf_counter() - wall,
            "initial_hashes_by_seed": initialization,
            "development_grid": [{"arm":a,"rate":r,"epoch":e,"seeds":rows}
                                 for (a,r,e),rows in banks.items()]}


def fixture():
    assert PARAMETERS == 26353
    torch.manual_seed(8122)
    data = [torch.randn(5, QUERY_BUCKETS+1), torch.randn(5, 2, KEY_BUCKETS+4)]
    states = []
    for arm in ARMS:
        torch.manual_seed(624227)
        model = Head(arm)
        states.append(state_hash(model))
        orig = model(*data)
        switched = model(data[0], data[1].flip(-2))
        torch.testing.assert_close(orig, switched.flip(-1), atol=2e-6, rtol=0)
        assert torch.equal(role_margin(orig, 0, 0), role_margin(orig, 1, 1))
        assert torch.equal(role_margin(orig, 0, 0), role_margin(switched, 0, 1))
        assert metrics(torch.stack((torch.ones(5), -torch.ones(5)), dim=-1))[0]["pair_em"] == 0.
        for val in (orig.mean(),):
            val.backward()
        assert all(par.grad is not None and torch.isfinite(par.grad).all() for par in model.parameters())
    assert len(set(states)) == 1
    texts = ["Ana", "was", "directed", "by", "Max", "Jones", "."]
    spans = [(0,1),(4,6)]
    key = key_features(texts, spans, False)
    assert np.array_equal(key, key_features(texts, spans[::-1], False)[::-1])
    texts[0] = "Zoe"
    assert np.array_equal(key, key_features(texts, spans, False))
    print(f"Verified masks, strict role/layout parity and {PARAMETERS} matched coefficients.")
