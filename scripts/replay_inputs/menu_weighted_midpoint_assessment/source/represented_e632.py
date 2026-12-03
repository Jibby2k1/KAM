"""Strict represented-BF16 simultaneous band writes for the frozen E631 geometry."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, ldexp, sqrt
import re

import numpy as np


BATCH, WIDTH, HIDDEN, VOCAB, LAYERS = 8, 68, 4096, 128256, 32
LAYER, QUERY_START, READOUT = 16, 42, 67
POSITIONS = ("early", "late")
LAYOUTS = ("early", "late")
MIRRORS, QUERIES, WORLDS = ("base", "reverse"), ("factual", "alternate"), (0, 1)
BANDS = {"early": tuple(range(45, 52)), "late": tuple(range(52, 59))}
MENUS = {"early": (48, 50), "late": (55, 57)}
SHAMS = ("global-signed", "block")
TREATMENTS = ("active", *SHAMS)
ARMS = ("baseline", "early-active", "early-global-signed", "early-64-block", "late-active", "late-global-signed", "late-64-block")
ASSIGNMENTS = tuple((position, action) for position in POSITIONS for action in TREATMENTS)
ROLES = {"commissioning": 64, "assessment": 128}
DOMAIN = "kam-e631-position-sham-v1"
HEX = re.compile(r"[0-9a-f]{64}\Z")
FULL_SHAPE = (BATCH, WIDTH, HIDDEN)
GEOMETRY = {"B8": BATCH, "width": WIDTH, "hidden": HIDDEN, "vocab": VOCAB, "readout": READOUT,
            "query_start": QUERY_START, "bands": {position: list(rows) for position, rows in BANDS.items()},
            "menu_coordinates": {layout: list(rows) for layout, rows in MENUS.items()}}


class Stop(ValueError):
    pass


def need(condition, reason):
    if not condition:
        raise Stop("e632-" + reason)


def causal_mask():
    q, k = np.arange(WIDTH)[:, None], np.arange(WIDTH)[None, :]
    words = np.where(k <= q, np.uint16(0), np.uint16(0xff80))
    return np.ascontiguousarray(np.repeat(words[None, None], BATCH, axis=0), dtype="<u2")


MASK_SHA256 = sha256(causal_mask().tobytes()).hexdigest()


def finite_bf16(words):
    return words.dtype == np.dtype("<u2") and not bool(((words & 0x7f80) == 0x7f80).any())


def expand(words):
    need(finite_bf16(words), "finite-bf16-bit-input")
    return (words.astype("<u4") << np.uint32(16)).view("<f4")


def round_bf16(value):
    need(value.dtype == np.dtype("<f4") and bool(np.isfinite(value).all()), "finite-fp32-sham-target")
    bits = value.view("<u4")
    words = ((bits + np.uint32(0x7fff) + ((bits >> np.uint32(16)) & 1)) >> np.uint32(16)).astype("<u2")
    need(finite_bf16(words), "finite-rounded-bf16-sham-target")
    return words


def exact_energy(vector):
    """Sum represented FP32 squares in integer units of 2**-298, as in E600."""
    need(vector.dtype == np.dtype("<f4") and vector.shape == (HIDDEN,), "fixed-fp32-energy-vector")
    words = vector.view("<u4")
    exp = (words >> 23) & 255
    need(not bool((exp == 255).any()), "finite-fp32-dose-vector")
    sig = (words & 0x7fffff).astype(np.uint64) | np.where(exp == 0, np.uint64(0), np.uint64(1 << 23))
    bins = np.zeros(255, dtype=np.uint64)
    np.add.at(bins, exp, sig * sig)
    return sum(int(bins[e]) << (2 * max(0, int(e) - 1)) for e in np.flatnonzero(bins))


def transforms(role, family, row):
    need(role in ROLES and type(family) is str and HEX.fullmatch(family) and row in BANDS["early"] + BANDS["late"],
         "fixed-family-role-coordinate-sham-domain")
    for sham in SHAMS:
        payload = f"{DOMAIN}|{sham}|{role}|{family}|{row}".encode("ascii")
        seed = int.from_bytes(sha256(payload).digest()[:16], "big")
        rng = np.random.Generator(np.random.PCG64(seed))
        if sham == "global-signed":
            ids = rng.permutation(HIDDEN).astype("<i8")
            signs = (2 * rng.integers(0, 2, HIDDEN, dtype=np.int64) - 1).astype("i1")
        else:
            ids = np.concatenate([rng.permutation(64) + lo for lo in range(0, HIDDEN, 64)]).astype("<i8")
            signs = np.ones(HIDDEN, dtype="i1")
            need(np.array_equal(ids // 64, np.arange(HIDDEN) // 64), "orthogonal-64-block-locality")
        need(np.array_equal(np.sort(ids), np.arange(HIDDEN)) and set(np.unique(signs)) <= {-1, 1},
             "orthogonal-represented-sham-transform")
        yield ids, signs


def represented_targets(host, donor, maps):
    x, other = expand(host), expand(donor)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = np.subtract(other, x, dtype=np.float32)
    active = exact_energy(delta)
    if active == 0:
        need(np.array_equal(host, donor), "zero-dose-requires-identical-represented-bits")
        return (host, host), (0, 0, 0)
    targets, energies = [], []
    for indices, signs in maps:
        moved = np.where(signs < 0, -delta[indices], delta[indices])
        with np.errstate(over="ignore", invalid="ignore"):
            target = round_bf16(np.add(x, moved, dtype=np.float32))
            realized = np.subtract(expand(target), x, dtype=np.float32)
        energy = exact_energy(realized)
        need(361 * active <= 400 * energy <= 441 * active, "realized-sham-dose-outside-0p95-to-1p05")
        targets.append(target)
        energies.append(energy)
    return tuple(targets), (active, *energies)


class Moments:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.low = None
        self.high = None

    def add(self, value):
        need(isfinite(value) and value >= 0.0, "finite-nonnegative-dose-summary")
        self.count += 1
        self.total += value
        self.low = value if self.low is None else min(self.low, value)
        self.high = value if self.high is None else max(self.high, value)

    def summary(self):
        return {"count": self.count, "min": self.low, "mean": self.total / self.count if self.count else None, "max": self.high}


class DoseSummary:
    def __init__(self):
        self.cells = {layout + ":" + position: (Moments(), Moments(), Moments(), Moments(), Moments())
                      for layout in LAYOUTS for position in POSITIONS}
        self.zero = dict.fromkeys(self.cells, 0)
        self.totals = dict.fromkeys(self.cells, 0)
        self.commitment = sha256()

    def add(self, layout, position, energy):
        key = layout + ":" + position
        self.totals[key] += 1
        self.zero[key] += energy[0] == 0
        moments = self.cells[key]
        for moment, e in zip(moments[:3], energy, strict=True):
            moment.add(ldexp(sqrt(e), -149))
        if energy[0]:
            for moment, e in zip(moments[3:], energy[1:], strict=True):
                moment.add(sqrt(e / energy[0]))

    def seal(self, families):
        expected = families * BATCH * 7
        need(set(self.totals.values()) == {expected}, "exact-cohort-dose-denominators")
        view = {}
        for cell, summaries in self.cells.items():
            layout, position = cell.split(":")
            view[cell] = {
                "position": position, "fragment": "menu" if layout == position else "neutral",
                "rows_per_sham": self.totals[cell], "bit_equal_zero_rows": self.zero[cell],
                "eligible_nonzero_rows_per_sham": self.totals[cell] - self.zero[cell],
                "active_norm": summaries[0].summary(), "global_signed_norm": summaries[1].summary(),
                "block_norm": summaries[2].summary(), "global_signed_ratio": summaries[3].summary(),
                "block_ratio": summaries[4].summary(),
            }
        rows = sum(self.totals.values())
        zeros = sum(self.zero.values())
        return {"rows_per_sham": rows, "bit_equal_zero_rows": zeros, "eligible_nonzero_rows_per_sham": rows - zeros,
                "by_layout_position": view, "cohort_sha256": self.commitment.hexdigest(),
                "realized_nonzero_norm_ratio_inclusive": [0.95, 1.05]}


@dataclass(frozen=True)
class Prepared:
    role: str
    family: str
    hosts: np.ndarray
    shams: np.ndarray

    def operands(self, layout, position, treatment):
        need(type(layout) is int and 0 <= layout < 2 and position in BANDS
             and treatment in (*TREATMENTS, "same-world"), "registered-one-band-action")
        expected = self.hosts[layout]
        rows = BANDS[position]
        if treatment == "same-world":
            issued = np.take(expected, rows, axis=1)
        elif treatment == "active":
            issued = np.take(expected[np.arange(BATCH) ^ 1], rows, axis=1)
        else:
            at = POSITIONS.index(position) * 7
            issued = self.shams[layout, SHAMS.index(treatment), :, at:at + 7, :]
        return expected, np.ascontiguousarray(issued)


def prepare(role, family, captures, summary):
    need(type(captures) is np.ndarray and captures.shape == (2, *FULL_SHAPE) and finite_bf16(captures),
         "finite-complete-physical-host-b8-layouts")
    # Mirror × query × world, with world adjacent. Every comparison keeps the other axes fixed.
    paired = captures.reshape(2, 2, 2, 2, WIDTH, HIDDEN)
    need(np.array_equal(paired[:, :, 0, :, :QUERY_START], paired[:, :, 1, :, :QUERY_START]),
         "cross-query-before-query-row-bits")
    need(np.array_equal(paired[0, :, :, :, :BANDS["early"][0]], paired[1, :, :, :, :BANDS["early"][0]]),
         "cross-layout-before-earliest-band-bits")
    hosts = np.array(captures, dtype="<u2", order="C", copy=True)
    shams = np.empty((2, 2, BATCH, 14, HIDDEN), dtype="<u2")
    for offset, row in enumerate(BANDS["early"] + BANDS["late"]):
        position = POSITIONS[offset // 7]
        maps = tuple(transforms(role, family, row))
        for order, signs in maps:
            summary.commitment.update(order.tobytes())
            summary.commitment.update(signs.tobytes())
        for layout, name in enumerate(LAYOUTS):
            for view in range(BATCH):
                issued, energies = represented_targets(hosts[layout, view, row], hosts[layout, view ^ 1, row], maps)
                shams[layout, :, view, offset] = issued
                summary.add(name, position, energies)
    summary.commitment.update(memoryview(hosts))
    summary.commitment.update(memoryview(shams))
    hosts.flags.writeable = shams.flags.writeable = False
    return Prepared(role, family, hosts, shams)


class TorchBits:
    def __init__(self, torch):
        self.torch = torch

    def valid(self, value, shape):
        t = self.torch
        return (t.is_tensor(value) and value.is_cuda and value.dtype == t.bfloat16 and tuple(value.shape) == shape
                and bool(t.isfinite(value).all()))

    def clone(self, value):
        return value.detach().clone()

    def equal(self, a, b):
        t = self.torch
        return t.equal(a.contiguous().view(t.int16), b.contiguous().view(t.int16))

    def indices(self, tensor, rows):
        return self.torch.tensor(rows, dtype=self.torch.long, device=tensor.device)

    def select(self, tensor, rows):
        return tensor.index_select(1, self.indices(tensor, rows))

    def insert(self, tensor, rows, issued):
        tensor.index_copy_(1, self.indices(tensor, rows), issued)

    def from_bits(self, words):
        t = self.torch
        return t.from_numpy(np.ascontiguousarray(words).view("<i2").copy()).view(t.bfloat16).to("cuda")

    def to_bits(self, tensor):
        return tensor.contiguous().view(self.torch.int16).cpu().numpy().view("<u2").copy()


class BandTap:
    """Observe or simultaneously replace just one registered band at block 16."""

    def __init__(self, model, ops, position=None, expected=None, issued=None):
        layers = model.model.layers
        need(len(layers) == LAYERS and len({id(block) for block in layers}) == LAYERS,
             "distinct-unchanged-stock-block-16")
        self.layer, self.ops = layers[LAYER], ops
        self.position, self.expected, self.issued = position, expected, issued
        self.handle, self.captured, self.calls = None, None, 0
        need((position is None and expected is None and issued is None) or
             (position in BANDS and expected is not None and issued is not None), "one-admitted-band-or-observer")

    def __enter__(self):
        need(self.handle is None and not self.layer._forward_pre_hooks, "no-existing-layer-hook")
        self.handle = self.layer.register_forward_pre_hook(self.callback, with_kwargs=True)
        return self

    def callback(self, block, args, kwargs):
        self.calls += 1
        ops = self.ops
        need(block is self.layer and self.calls == 1 and len(args) == 1 and type(kwargs) is dict
             and ops.valid(args[0], FULL_SHAPE), "exact-once-positional-finite-bf16-host")
        host = args[0]
        old = ops.clone(host)
        if self.position is None:
            self.captured = old
            need(ops.equal(self.captured, host), "capture-returning-none-preserves-host")
            return None
        rows = BANDS[self.position]
        off = tuple(i for i in range(WIDTH) if i not in rows)
        need(ops.valid(self.expected, FULL_SHAPE) and ops.valid(self.issued, (BATCH, 7, HIDDEN))
             and ops.equal(self.expected, old), "all-68-host-rows-exact-before-write")
        result = ops.clone(old)
        ops.insert(result, rows, self.issued)
        need(ops.equal(ops.select(result, rows), self.issued)
             and ops.equal(ops.select(result, off), ops.select(old, off)) and ops.equal(old, host),
             "issued-and-every-off-band-bits-exact")
        return (result,), kwargs

    def __exit__(self, exc_type, *_):
        self.handle.remove()
        if exc_type is None:
            need(self.calls == 1 and (self.position is not None or self.captured is not None), "exact-one-scoped-hook")
