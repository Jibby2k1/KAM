"""Generated exact-copy banks and matched score-to-write policies."""

from dataclasses import dataclass, fields, replace
from hashlib import sha256
import math

import numpy as np
import torch
from torch.nn import functional as F


ARMS = ("slot", "group_sum", "group_mean")
D = 12
G = 8
K = 4
SCALE = 6.
TRAIN_COUNTS = (3, 3, 2, 2, 2, 2, 1, 1)


def require(condition, why):
    if not condition:
        raise ValueError(why)


def rng(seed, role):
    namespaced = f"kam:distinct-source-topk:v1:{role}:{seed}".encode("ascii")
    return np.random.Generator(np.random.PCG64(int.from_bytes(sha256(namespaced).digest()[:16], "little")))


def permutations(generator, n, width):
    return torch.from_numpy(generator.random((n, width)).argsort(axis=1, kind="stable"))


@dataclass(frozen=True)
class Bank:
    queries: torch.Tensor
    keys: torch.Tensor
    names: torch.Tensor
    priority: torch.Tensor
    counts: torch.Tensor
    order: torch.Tensor
    singleton_order: torch.Tensor

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, item):
        return Bank(*(getattr(self, field.name)[item] for field in fields(self)))

    def sha(self):
        digest = sha256()
        for field in fields(self):
            tensor = getattr(self, field.name)
            digest.update(f"{field.name}:{list(tensor.shape)}:{str(tensor.dtype)}\n".encode("ascii"))
            digest.update(tensor.numpy().astype("<i8", copy=False).tobytes(order="C"))
        return digest.hexdigest()

    @property
    def target(self):
        return self.names[:, 0]

    @property
    def values(self):
        return F.one_hot(self.names, G).to(torch.float64)


def draw_bank(seed, role, n):
    generator = rng(seed, role)
    queries = generator.integers(0, 6, size=(n, 2), dtype=np.int64)
    opposite = generator.integers(1, 6, size=(n, 2), dtype=np.int64)
    # Five without replacement from the 25 candidates with neither query cue.
    distractors = generator.random((n, 25)).argsort(axis=1, kind="stable")[:, :5]
    keys = np.empty((n, G, 2), dtype=np.int64)
    keys[:, 0] = queries
    keys[:, 1] = np.column_stack((queries[:, 0], (queries[:, 1] + opposite[:, 1]) % 6))
    keys[:, 2] = np.column_stack(((queries[:, 0] + opposite[:, 0]) % 6, queries[:, 1]))
    keys[:, 3:, 0] = (queries[:, 0, None] + 1 + distractors // 5) % 6
    keys[:, 3:, 1] = (queries[:, 1, None] + 1 + distractors % 5) % 6
    queries[:, 1] += 6
    keys[..., 1] += 6
    return Bank(torch.from_numpy(queries), torch.from_numpy(keys), permutations(generator, n, G), permutations(generator, n, G),
                torch.tensor(TRAIN_COUNTS, dtype=torch.int64)[permutations(generator, n, G)],
                permutations(generator, n, sum(TRAIN_COUNTS)), permutations(generator, n, G))


def init_matrix(seed):
    return torch.from_numpy(rng(seed, "initialization").normal(0., .05, (D, D)))


def exact_oracle(bank):
    share = (bank.keys == bank.queries[:, None]).sum(-1)
    require(bool((share[:, 0] == 2).all() and (share[:, 1:3] == 1).all() and (share[:, 3:] == 0).all()),
            "generated reference does not uniquely satisfy both cues")
    require(torch.equal(bank.names.gather(1, share.argmax(1, keepdim=True))[:, 0], bank.target), "oracle payload mismatch")
    return bool((share.argmax(1) == 0).all())


def one_hot_queries(bank):
    return F.one_hot(bank.queries, D).sum(dim=1).to(torch.float64)


def key_scores(matrix, bank):
    query_map = matrix[bank.queries[:, 0]] + matrix[bank.queries[:, 1]]
    return query_map.gather(1, bank.keys[..., 0]) + query_map.gather(1, bank.keys[..., 1])


def choose_counts(bank, policy):
    if policy == "id":
        return bank.counts
    counts = torch.ones_like(bank.counts)
    if policy == "gold_heavy":
        counts[:, 0] = 9
    elif policy == "foil_heavy":
        counts[:, 1] = 9
    else:
        require(policy == "singleton", "unknown clone-count condition")
    return counts


@dataclass(frozen=True)
class Layout:
    counts: torch.Tensor
    slots: torch.Tensor
    priority: torch.Tensor
    presorted_slots: torch.Tensor

    def __getitem__(self, item):
        return Layout(*(getattr(self, field.name)[item] for field in fields(self)))


def make_layout(bank, policy, mirrored=False):
    counts = choose_counts(bank, policy)
    order = bank.singleton_order if policy == "singleton" else bank.order
    if mirrored:
        order = order.flip(1)
    slots = (order[:, :, None] >= counts.cumsum(1)[:, None, :]).sum(-1)
    # Gather in effective tie priority; the stable index order within a tied
    # source is the physical occurrence order in this presentation.
    ranks = bank.priority.argsort(dim=1).gather(1, slots)
    return Layout(counts, slots, bank.priority, ranks.argsort(dim=1, stable=True))


@dataclass(frozen=True)
class Read:
    logits: torch.Tensor
    probability: torch.Tensor
    groups: torch.Tensor
    values: torch.Tensor
    kth_tie: torch.Tensor
    cross_group_kth_tie: torch.Tensor


def ordered_prefix(values):
    order = values.argsort(dim=1, descending=True, stable=True)
    neighbors = order[:, K-1:K+1]
    tied = values.gather(1, neighbors).diff(dim=1)[:, 0] == 0.
    return order[:, :K], tied, neighbors


def sparse_read(scores, values, layout, arm):
    if arm == "slot":
        candidate_groups = layout.slots.gather(1, layout.presorted_slots)
        group_logits = scores.gather(1, candidate_groups)
    else:
        require(arm in ARMS, "unknown sparse policy")
        candidate_groups = layout.priority
        group_logits = scores if arm == "group_mean" else scores + layout.counts.double().log()
        group_logits = group_logits.gather(1, candidate_groups)
    selected, tied, neighbors = ordered_prefix(group_logits)
    cutoff = group_logits.gather(1, neighbors[:, :1])
    cutoff_group = candidate_groups.gather(1, neighbors[:, :1])
    # The cutoff tie block may contain a different group away from the two
    # adjacent positions. It can cross the hard gate from either side.
    cross_tie = tied & ((group_logits == cutoff) & (candidate_groups != cutoff_group)).any(dim=1)
    probabilities = group_logits.gather(1, selected).softmax(dim=1)
    groups = candidate_groups.gather(1, selected)
    picked = values.gather(1, groups[..., None].expand(-1, -1, G))
    logits = SCALE * (probabilities[..., None] * picked).sum(dim=1)
    return Read(logits, probabilities, groups, picked, tied, cross_tie)


def literal_group_read(slot_scores, slot_values, membership, priority, normalize_count):
    """Independent physical implementation. Covers genuinely non-clone groups."""
    basis = torch.arange(G)[None, :, None]
    masks = membership[:, None, :] == basis
    counts = masks.sum(dim=-1)
    weighted = slot_scores[:, None, :].masked_fill(~masks, -torch.inf)
    safe_weighted = torch.where(counts[..., None] > 0, weighted, 0.)
    group_scores = torch.logsumexp(safe_weighted, dim=-1).masked_fill(counts == 0, -torch.inf)
    if normalize_count:
        group_scores = group_scores - counts.clamp_min(1).double().log()
    mass = safe_weighted.softmax(dim=-1) * masks
    group_values = mass @ slot_values
    ordered = group_scores.gather(1, priority)
    selected, tied, _ = ordered_prefix(ordered)
    scores = ordered.gather(1, selected)
    require(bool(torch.isfinite(scores).all()), "literal grouped read has fewer than four visible groups")
    groups = priority.gather(1, selected)
    values = group_values.gather(1, groups[..., None].expand(-1, -1, G))
    probability = scores.softmax(dim=1)
    return Read(SCALE * (probability[..., None] * values).sum(dim=1), probability, groups, values, tied, tied)


def strict_result(read, target):
    own = read.logits.gather(1, target[:, None])[:, 0]
    rivals = read.logits.masked_fill(F.one_hot(target, G).bool(), -torch.inf).amax(dim=1)
    tied = (read.logits == read.logits.amax(dim=1, keepdim=True)).sum(dim=1) > 1
    return own > rivals, tied


def nll(read, target):
    return F.cross_entropy(read.logits, target, reduction="none")


def direction(seed):
    values = rng(seed, "matched-fisher-direction").normal(size=(D, D))
    return torch.from_numpy(values / np.linalg.norm(values))


def read_geometry(read, target_direction):
    payload = read.values.argmax(2)
    exact_rank = F.one_hot(payload, G).sum(dim=1).ne(0).sum(1) - 1
    distinct = F.one_hot(read.groups, G).sum(dim=1).ne(0).sum(1)
    weights = read.probability
    mean = read.logits / SCALE
    gram = torch.diag_embed(mean) - mean[:, :, None] * mean[:, None, :]
    eigenvalues = torch.linalg.eigvalsh(gram).flip(1).clamp_min(0.)
    centered = read.values - mean[:, None, :]
    tangent = SCALE * (centered * (weights * target_direction.gather(1, read.groups))[:, :, None]).sum(1)
    p = read.logits.softmax(dim=1)
    centered_tangent = tangent - (p * tangent).sum(1, keepdim=True)
    fisher = (p * centered_tangent.square()).sum(1)
    return exact_rank, distinct, eigenvalues, fisher


def kl(before, after):
    return (before.softmax(-1) * (before.log_softmax(-1) - after.log_softmax(-1))).sum(-1)


def failure_events(scores):
    gold = scores[:, 0]
    foil = scores[:, 1]
    rest = scores[:, 2:].amax(dim=1)
    all_foil = (foil > gold) & (foil > rest)
    near_ranked = (gold > foil) & (foil > rest) & (gold - foil < math.log(3.))
    return all_foil, near_ranked


def corroborating_bank(bank):
    labels = bank.names.clone()
    labels[:, 1] = labels[:, 0]
    return replace(bank, names=labels)


def optimizer(matrix):
    return torch.optim.AdamW([matrix], lr=.03, weight_decay=.001, betas=(.9, .999), foreach=False, fused=False)


def step(matrix, adam, bank, layout, arm):
    adam.zero_grad(set_to_none=True)
    loss = nll(sparse_read(key_scores(matrix, bank), bank.values, layout, arm), bank.target).mean()
    loss.backward()
    adam.step()
    return float(loss.detach())
