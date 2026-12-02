"""E432 fixed-ranker FP32 cache benchmark on a single CPU or CUDA device."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parent
ORIGINAL = "4dc0245ec19cfa3f0d3671b6e63cd732457b0f17c3c2b192693f3bbf8fd43f4f"
ORIGINAL_IO = "d0980aa7f0aa9f14e6f0cb96f4454979ca39e0967afc56f3112dd078f6569841"
for inherited_file, expected in (("e424_model.py", ORIGINAL), ("e424_io.py", ORIGINAL_IO)):
    actual = hashlib.sha256((ROOT / "inherited" / inherited_file).read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError("e432 inherited scorer digest mismatch")
sys.path.insert(0, str(ROOT / "inherited"))
import e424_model as original
import torch


STUDY = "kam-e432-cached-rank-factors-v1"
PROTOCOL = "c1f64e71bf55c828e4050af7feb4046669cd47067e4f1f9052a4cce910e44f29"
WIDTH, RANK, BATCH = 384, 16, 32
WARMUPS, BRACKETS = 2, 6
LANES = ("stock", "cached")
CASES = ("dyadic-fixture", "finqa-like", "contractnli-like")
FIELDS = {"query_vectors", "key_vectors", "qref", "kref", "kinds", "offsets", "u", "v"}
ROSTER = {"PROSPECTIVE_E432.md", "benchmark_e432.py", "fixture_e432.py", "README.md", "install_check.sh",
          "GENERATED_FIXTURE.safe.json", "inherited/e424_model.py", "inherited/e424_io.py"}
PIN = re.compile(r"[a-f0-9]{64}\Z")


def need(condition, code):
    if not condition:
        raise ValueError(code)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def is_pin(value):
    return type(value) is str and PIN.fullmatch(value) is not None


def read(path, pin, maximum, private=False):
    need(is_pin(pin) and path.is_absolute() and path.parent == path.parent.resolve(), "input-pin-or-path")
    f = os.open(path, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY)
    with os.fdopen(f, "rb") as handle:
        info = os.fstat(handle.fileno())
        need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= maximum, "input-file-geometry")
        if private:
            need(stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.geteuid(), "input-owner-custody")
        raw = handle.read(maximum + 1)
    need(len(raw) == info.st_size and sha(raw) == pin, "input-digest-or-width")
    return raw


def verify_source(manifest_pin):
    manifest = read(ROOT / "E432_STAGE.sha256", manifest_pin, 5000)
    parts = {}
    for line in manifest.decode("ascii").splitlines():
        split = line.split("  ", maxsplit=1)
        need(len(split) == 2 and is_pin(split[0]) and split[1] in ROSTER
             and split[1] not in parts, "stage-roster")
        parts[split[1]] = split[0]
    need(set(parts) == ROSTER and parts["PROSPECTIVE_E432.md"] == PROTOCOL
         and parts["inherited/e424_model.py"] == ORIGINAL and parts["inherited/e424_io.py"] == ORIGINAL_IO,
         "stage-inherited-or-protocol-binding")
    for file, pin in parts.items():
        read(ROOT / file, pin, 256 * 1024)


@dataclass(frozen=True)
class Corpus:
    query_vectors: np.ndarray
    key_vectors: np.ndarray
    qref: np.ndarray
    kref: np.ndarray
    kinds: np.ndarray
    offsets: np.ndarray
    scope: object

    @property
    def sizes(self):
        return np.diff(self.offsets)


@dataclass(frozen=True)
class Count:
    questions: int


@dataclass(frozen=True)
class Case:
    corpus: Corpus
    u: np.ndarray
    v: np.ndarray
    layout: str
    case_sha256: str
    original_private_path_opened: bool


def input_case(data, label, is_private):
    need(set(data) == FIELDS and label in (*CASES, "owner-numeric"), "case-input-roster")
    query, keys, u, v = (data[k] for k in ("query_vectors", "key_vectors", "u", "v"))
    for vectors, limit in ((query, 16384), (keys, 131072)):
        need(vectors.dtype == np.float32 and vectors.ndim == 2
             and vectors.shape[1] == WIDTH and 0 < len(vectors) <= limit and vectors.flags.c_contiguous
             and np.isfinite(vectors).all(), "case-vector-geometry")
    need(all(x.dtype == np.float32 and x.shape == (WIDTH, RANK) and x.flags.c_contiguous
             and np.isfinite(x).all() for x in (u, v)), "case-rank-factor-geometry")
    qref, kref, kinds, offsets = (data[k] for k in ("qref", "kref", "kinds", "offsets"))
    nq, nk = len(query), len(keys)
    need(qref.dtype == kref.dtype == np.int32 and qref.ndim == kref.ndim == 1
         and 0 < len(qref) <= 16384 and 0 < len(kref) <= 1_500_000
         and qref.min() == kref.min() == 0 and qref.max() == nq - 1 and kref.max() == nk - 1
         and len(np.unique(qref)) == nq and len(np.unique(kref)) == nk
         and kinds.dtype == np.uint8 and kinds.shape == kref.shape and (kinds <= 1).all()
         and offsets.dtype == np.int64 and offsets.shape == (len(qref) + 1,)
         and offsets[0] == 0 and offsets[-1] == len(kref)
         and ((np.diff(offsets) > 0) & (np.diff(offsets) <= 4096)).all(),
         "case-ragged-reference-geometry")
    h = hashlib.sha256()
    for name in sorted(data):
        x = data[name]
        canonical = x.astype(x.dtype.newbyteorder("<"), copy=False)
        h.update(json.dumps([name, canonical.dtype.str, x.shape], separators=(",", ":")).encode() + b"\0")
        h.update(canonical.tobytes(order="C"))
    return Case(Corpus(query, keys, qref, kref, kinds, offsets, Count(len(qref))), u, v, label, h.hexdigest(), is_private)


def owner_case(path, pin):
    with np.load(BytesIO(read(path, pin, 256 * 1024**2, private=True)), allow_pickle=False) as f:
        need(len(f.files) == len(FIELDS) and set(f.files) == FIELDS, "owner-numeric-array-roster")
        return input_case({a: f[a] for a in FIELDS}, "owner-numeric", True)


def offsets_from_widths(widths):
    return np.concatenate((np.zeros(1, np.int64), np.cumsum(widths, dtype=np.int64)))


def references(rng, n, unique):
    need(n >= unique > 0, "generated-roster-not-covered")
    refs = np.concatenate((np.arange(unique, dtype=np.int32), rng.integers(0, unique, n-unique, dtype=np.int32)))
    rng.shuffle(refs)
    return refs


def dense(rng, shape, low, high, denominator):
    return rng.integers(low, high, size=shape, dtype=np.int16).astype(np.float32) / np.float32(denominator)


def generated_case(name):
    need(name in CASES, "unregistered-case")
    if name == "dyadic-fixture":
        return dyadic_case()
    if name == "finqa-like":
        rng = np.random.Generator(np.random.PCG64(432013))
        widths = rng.integers(12, 50, size=883, dtype=np.int64)
        q, k = 841, 7364
        qref = references(rng, len(widths), q)
        kref = references(rng, int(widths.sum()), k)
    else:
        rng = np.random.Generator(np.random.PCG64(432031))
        base_width = rng.integers(32, 144, size=64, dtype=np.int64)
        widths = np.repeat(base_width, 2)
        q, k = 17, 4096
        qref = references(rng, len(widths), q)
        base = references(rng, int(base_width.sum()), k)
        ptr = offsets_from_widths(base_width)
        kref = np.concatenate([base[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True) for _ in range(2)])
    return input_case({"query_vectors": dense(rng, (q, WIDTH), -127, 128, 2048),
                       "key_vectors": dense(rng, (k, WIDTH), -127, 128, 2048),
                       "qref": qref, "kref": kref, "offsets": offsets_from_widths(widths),
                       "kinds": (rng.integers(0, 2, len(kref), dtype=np.uint8) if name == "finqa-like"
                                 else np.zeros(len(kref), dtype=np.uint8)),
                       "u": dense(rng, (WIDTH, RANK), -35, 36, 512),
                       "v": dense(rng, (WIDTH, RANK), -15, 16, 512)}, name, False)


def dyadic_case():
    q = np.zeros((3, WIDTH), dtype=np.float32)
    k = np.zeros((6, WIDTH), dtype=np.float32)
    u = np.zeros((WIDTH, RANK), dtype=np.float32)
    v = u.copy()
    q[:, :3] = [[.5, .25, .125], [0., .5, -.25], [.125, 0., .5]]
    k[:, :3] = [[.25, .125, .5], [.25, .125, .5], [.125, 0., -.5],
               [0., .5, .125], [0., 0., 0.], [-.5, -.25, 0.]]
    u[:3, :2] = [[.25, -.125], [.5, 0.], [-.25, .5]]
    v[:3, :2] = [[0., .25], [.125, .5], [.25, -.25]]
    patterns = ([0], [1, 0, 3], [1, 0], [5, 2, 0, 1, 4], [4, 4, 3, 2])
    candidates = [patterns[i % len(patterns)] for i in range(37)]
    kref = np.asarray([i for row in candidates for i in row], dtype=np.int32)
    return input_case({"query_vectors": q, "key_vectors": k, "qref": np.arange(37, dtype=np.int32) % 3,
                       "kref": kref, "kinds": np.arange(len(kref), dtype=np.uint8) % 2,
                       "offsets": offsets_from_widths(list(map(len, candidates))), "u": u, "v": v},
                      "dyadic-fixture", False)


@dataclass(frozen=True)
class Cache:
    query: torch.Tensor
    keys: torch.Tensor

    @property
    def bytes(self):
        return sum(x.numel() * x.element_size() for x in (self.query, self.keys))


class Resident:
    def __init__(self, case, device):
        self.device, self.case = device, case
        self.model = original.Ranker(original.TRUE, original.REGISTERED.seeds[0], original.REGISTERED, device,
                                     arrays={"u": case.u, "v": case.v})
        self.panel = original.Panel(case.corpus, device)

    @torch.no_grad()
    def build(self):
        return Cache(self.panel.queries @ self.model.u, self.panel.keys @ self.model.v)

    @torch.no_grad()
    def scores_cached(self, cache):
        panel = self.panel
        c = panel.corpus
        result = np.empty(int(c.offsets[-1]), dtype=np.float32)
        for start in range(0, c.scope.questions, BATCH):
            rows = np.arange(start, min(start + BATCH, c.scope.questions))
            occurrence, valid = panel.coordinates(rows)
            qref = torch.as_tensor(c.qref[rows], device=self.device)
            kref = torch.as_tensor(c.kref[occurrence], device=self.device)
            query, keys = panel.queries[qref], panel.keys[kref]
            # Keep the original per-batch type transfer even though this residual head ignores it.
            kinds = torch.as_tensor(c.kinds[occurrence], device=self.device)
            need(kinds.shape == keys.shape[:2], "matched-candidate-kind-transfer")
            cosine = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)
            values = 20 * (cosine + (cache.keys[kref] * cache.query[qref].unsqueeze(1)).sum(-1))
            host = values.cpu().numpy()
            result[occurrence[valid]] = host[valid]
        need(np.isfinite(result).all(), "cached-nonfinite-scores")
        return result

    def score_and_rank(self, lane, cache=None):
        if lane == "stock":
            logits = original.score_panel(self.model, self.panel, BATCH)
        else:
            need(lane == "cached" and isinstance(cache, Cache), "cached-residency-required")
            logits = self.scores_cached(cache)
        return logits, original.stable_ranks(logits, self.case.corpus.offsets)


def score_bits(value):
    return value.view(np.uint32)


def repeated(reference, candidate):
    return np.array_equal(score_bits(reference[0]), score_bits(candidate[0])) and np.array_equal(reference[1], candidate[1])


def parity(stock, cached, c):
    a, ar = stock
    b, br = cached
    exact = score_bits(a) == score_bits(b)
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    top_rows, all_rows, winner_rows, max_error_rows = 0, 0, 0, 0
    ties = defaultdict(int)
    for l, r in zip(c.offsets[:-1], c.offsets[1:], strict=True):
        rleft, rright = ar[l:r], br[l:r]
        top_rows += not np.array_equal(rleft[:3], rright[:3])
        all_rows += not np.array_equal(rleft, rright)
        winner_rows += bool(rleft[0] != rright[0])
        max_error_rows += not exact[l:r].all()
        for name, score, ranks in (("stock", a, rleft), ("cached", b, rright)):
            ordered = score[l:r][ranks]
            adj = ordered[1:] == ordered[:-1]
            ties[f"{name}_equal_score_adjacent_pairs"] += int(adj.sum())
            ties[f"{name}_queries_with_ties"] += int(adj.any())
    return {
        "raw_score_bits_exact": bool(exact.all()),
        "exact_full_stable_ranks": all_rows == 0,
        "exact_ordered_top3": top_rows == 0,
        "exact_top1": winner_rows == 0,
        "score_bit_mismatch_occurrences": int((~exact).sum()),
        "score_numeric_mismatch_occurrences": int((a != b).sum()),
        "same_numeric_but_different_bits": int(((a == b) & ~exact).sum()),
        "absolute_score_error_max": float(delta.max()),
        "absolute_score_error_mean": float(delta.mean()),
        "squared_score_error_rms": float(np.sqrt((delta * delta).mean())),
        "queries_with_any_score_bit_mismatch": max_error_rows,
        "queries_with_any_full_rank_disagreement": all_rows,
        "queries_with_any_ordered_top3_disagreement": top_rows,
        "queries_with_top1_disagreement": winner_rows,
        "full_rank_slot_mismatches": int((ar != br).sum()),
        "tie_census": dict(ties),
    }


class Stopwatch:
    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.device = device

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def measure(self, operation):
        self.sync()
        if self.cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        start = perf_counter_ns()
        value = operation()
        if self.cuda:
            end_event.record()
        self.sync()
        wall_ms = (perf_counter_ns() - start) / 1_000_000
        return value, {"wall_ms": wall_ms,
                       "cuda_event_ms": float(start_event.elapsed_time(end_event)) if self.cuda else None}

    def clear_allocator(self):
        self.sync()
        if self.cuda:
            torch.cuda.empty_cache()

    def reset_peak(self):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def memory(self):
        if not self.cuda:
            return None
        return {"resident_allocated_bytes": torch.cuda.memory_allocated(self.device),
                "resident_reserved_bytes": torch.cuda.memory_reserved(self.device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)}


def cold_measure(case, lane, clock):
    clock.clear_allocator()
    clock.reset_peak()
    before = clock.memory()
    cold_start = perf_counter_ns()
    resident, preload = clock.measure(lambda: Resident(case, clock.device))
    cache, build = clock.measure(resident.build) if lane == "cached" else (None, None)
    first, first_clock = clock.measure(lambda: resident.score_and_rank(lane, cache))
    cold_total = (perf_counter_ns() - cold_start) / 1_000_000
    memory_cold = clock.memory()
    clock.reset_peak()
    for _ in range(WARMUPS):
        warmed = resident.score_and_rank(lane, cache)
        need(repeated(first, warmed), "unrepeatable-cold-warm-reference")
    clock.sync()
    memory_warmed = clock.memory()
    clocks = {"preload": preload, "build": build, "first_score_rank": first_clock,
              "cold_total_wall_ms": cold_total,
              "cold_phase_wall_sum_ms": preload["wall_ms"] + first_clock["wall_ms"]
                  + (build["wall_ms"] if build is not None else 0.),
              "allocator_before": before, "allocator_cold_scope": memory_cold,
              "allocator_warmed_scope": memory_warmed,
              "logical_cache_bytes": cache.bytes if cache else 0}
    del resident, cache
    return first, clocks


def summary(values):
    return {"median": float(np.median(values)), "min": min(values), "max": max(values),
            "p90": float(np.quantile(values, .9))}


def break_even(delta, extra):
    if delta <= 0.:
        return None
    return math.floor(extra / delta) + 1 if extra >= 0. else 0


def warm_measure(case, clock, references, brackets):
    clock.clear_allocator()
    resident = Resident(case, clock.device)
    cache = resident.build()
    for lane in LANES:
        for _ in range(WARMUPS):
            need(repeated(references[lane], resident.score_and_rank(lane, cache)), "unrepeatable-warm-reference")
    runs, pairs = [], []
    for i in range(brackets):
        order = ("stock", "cached", "cached", "stock") if i % 2 == 0 else ("cached", "stock", "stock", "cached")
        record = []
        for pos, lane in enumerate(order):
            value, timing = clock.measure(lambda: resident.score_and_rank(lane, cache))
            need(repeated(references[lane], value), "unrepeatable-measured-endpoint")
            record.append(timing)
            runs.append({"bracket": i, "position": pos, "lane": lane, **timing})
        for l, r in ((0, 1), (2, 3)):
            stock_i, cache_i = (l, r) if order[l] == "stock" else (r, l)
            stock, cached = record[stock_i], record[cache_i]
            pairs.append({"bracket": i, "order": [order[l], order[r]],
                          "stock_minus_cached_wall_ms": stock["wall_ms"] - cached["wall_ms"],
                          "stock_minus_cached_cuda_event_ms": stock["cuda_event_ms"] - cached["cuda_event_ms"]
                            if clock.cuda else None,
                          "stock_over_cached_wall_ratio": stock["wall_ms"] / cached["wall_ms"]})
    return runs, pairs


def case_geometry(case):
    c = case.corpus
    widths = c.sizes
    padded = sum(len(rows) * int(widths[rows].max())
                 for start in range(0, c.scope.questions, BATCH)
                 for rows in (np.arange(start, min(start + BATCH, c.scope.questions)),))
    return {"queries": c.scope.questions, "unique_queries": len(c.query_vectors),
            "key_occurrences": len(c.kref), "unique_keys": len(c.key_vectors),
            "padded_key_occurrences": padded, "min_width": int(widths.min()), "max_width": int(widths.max()),
            "batches": math.ceil(c.scope.questions / BATCH),
            "shape": {"feature_width": WIDTH, "residual_rank": RANK, "max_batch": BATCH}}


def run(case, device, brackets=BRACKETS):
    clock = Stopwatch(device)
    if clock.cuda:
        torch.empty(1, device=device)
        clock.sync()
    serial_order = LANES if int(case.case_sha256[-1], 16) % 2 == 0 else tuple(reversed(LANES))
    outputs, cold = {}, {}
    for lane in serial_order:
        outputs[lane], cold[lane] = cold_measure(case, lane, clock)
    runs, pairs = warm_measure(case, clock, outputs, brackets)
    checks = parity(outputs["stock"], outputs["cached"], case.corpus)
    wall = {lane: [r["wall_ms"] for r in runs if r["lane"] == lane] for lane in LANES}
    events = {lane: [r["cuda_event_ms"] for r in runs if r["lane"] == lane] for lane in LANES}
    gains = [p["stock_minus_cached_wall_ms"] for p in pairs]
    delta = float(np.median(gains))
    extra = cold["cached"]["cold_total_wall_ms"] - cold["stock"]["cold_total_wall_ms"]
    build = cold["cached"]["build"]["wall_ms"]
    bound = break_even(delta, extra)
    independent_gates = dict(checks)
    independent_gates["cold_and_warm_all_per_lane_repeat"] = True
    independent_gates["qualified_as_bit_exact_full_ranking"] = (
        checks["raw_score_bits_exact"] and checks["exact_full_stable_ranks"] and checks["exact_ordered_top3"])
    return {
        "layout": case.layout, "canonical_case_sha256": case.case_sha256,
        "case_geometry": case_geometry(case), "cold_measurement_order": serial_order,
        "cold": cold, "warm_order": runs, "warm_matched_pairs": pairs,
        "warm_summary_wall_ms": {lane: summary(vals) for lane, vals in wall.items()},
        "warm_summary_cuda_event_ms": {lane: summary(vals) for lane, vals in events.items()} if clock.cuda else None,
        "warm_paired_savings_wall_ms": summary(gains),
        "warm_median_of_paired_speed_ratio": float(np.median([p["stock_over_cached_wall_ratio"] for p in pairs])),
        "amortization_from_measured_paired_median": {
            "strict_warm_reuses_to_pay_explicit_cache_build": break_even(delta, build),
            "strict_future_warm_passes_after_first_cold_pass": bound,
            "strict_total_uses_including_first_cold_pass": bound + 1 if bound is not None else None,
            "cached_minus_stock_cold_total_ms": extra,
            "fixed_device_workload_estimate_only": True,
        },
        "decision": independent_gates,
    }


def runtime(device):
    out = {"device_type": device.type, "torch": str(torch.__version__), "numpy": np.__version__,
           "fp32_precision": torch.get_float32_matmul_precision(),
           "tf32_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
           "threads": torch.get_num_threads(), "deterministic": torch.are_deterministic_algorithms_enabled()}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        out |= {"cuda_runtime": torch.version.cuda, "accelerator": p.name, "accelerator_bytes": p.total_memory,
                "compute_capability": [p.major, p.minor]}
    return out


def write(path, value):
    need(path.is_absolute() and path.parent == path.parent.resolve(), "output-path")
    raw = (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return sha(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    panel = parser.add_mutually_exclusive_group(required=True)
    panel.add_argument("--case", choices=(*CASES, "all"))
    panel.add_argument("--owner-input", type=Path)
    parser.add_argument("--input-sha256")
    parser.add_argument("--seal-only", action="store_true")
    parser.add_argument("--canonical-case-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        verify_source(args.stage_sha256)
        if args.seal_only:
            need(args.owner_input is not None and args.device == "cpu" and is_pin(args.input_sha256)
                 and args.canonical_case_sha256 is None, "owner-case-seal-only-scope")
            case = owner_case(args.owner_input, args.input_sha256)
            print(write(args.output, {"study": STUDY, "purpose": "owner-case-seal-only",
                "stage_sha256": args.stage_sha256, "protocol_sha256": PROTOCOL,
                "binary_input_sha256": args.input_sha256, "canonical_case_sha256": case.case_sha256,
                "case_geometry": case_geometry(case), "scoring_or_cuda_started": False}))
            return
        torch.set_float32_matmul_precision("highest")
        original.torch_policy()
        need(not torch.backends.cuda.matmul.allow_tf32 and torch.get_num_threads() == 1,
             "deterministic-fp32-policy")
        device = torch.device(args.device)
        if device.type == "cuda":
            need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "requires-single-cuda-device")
        if args.owner_input is not None:
            need(is_pin(args.input_sha256) and is_pin(args.canonical_case_sha256), "owner-exact-two-case-seals")
            case = owner_case(args.owner_input, args.input_sha256)
            need(case.case_sha256 == args.canonical_case_sha256, "owner-canonical-case-pin")
            cases = [case]
        else:
            need(args.input_sha256 is None and args.canonical_case_sha256 is None, "unexpected-native-input-pin")
            cases = [generated_case(c) for c in (CASES if args.case == "all" else (args.case,))]
            pins = json.loads((ROOT / "GENERATED_FIXTURE.safe.json").read_bytes())["generated_profiles"]
            need(all(case.case_sha256 == pins[case.layout]["canonical_case_sha256"] for case in cases),
                 "generated-canonical-case-pin")
        rows = [run(c, device) for c in cases]
        print(write(args.output, {
            "study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": args.stage_sha256,
            "inherited_stock_scorer_sha256": ORIGINAL, "binary_input_sha256": args.input_sha256,
            "generated_only": args.owner_input is None, "safe_aggregate_only": True,
            "runtime": runtime(device), "warm_brackets": BRACKETS, "warmups_per_lane": WARMUPS, "cases": rows,
        }))
    except (ValueError, KeyError, OSError, TypeError, OverflowError):
        print("e432 stopped at input, custody, exact replay or timing invariant")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
