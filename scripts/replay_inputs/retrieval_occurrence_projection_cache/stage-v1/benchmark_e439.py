"""Exact-shape padded occurrence-projection cache with matched E432 stock clocks."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "inherited_e432"
sys.path.insert(0, str(SOURCE))
import benchmark_e432 as e

torch = e.torch
original = e.original
STUDY = "kam-e439-exact-padded-occurrence-cache-v1"
PROTOCOL = "5d9cc7e9f26f7dc6e8487257e7e920800049570c008a820e38cd5b473d6ce0e8"
E432_STAGE = "00d2c56cbd5de88ec87f704c8f9317201486c03be89fcebd0c1e21d86f658b97"
MANIFEST = "E439_STAGE.sha256"
FILES = {"PROSPECTIVE_E439.md", "benchmark_e439.py", "fixture_e439.py", "README_E439.md",
         "GENERATED_E439.safe.json", "inherited_e432/E432_STAGE.sha256"}
NATIVE = {
    "finqa-test": {"binary": "1dc5690dd3bf21fa5ee28bac4ee8205e7825dc7cf7863181a29205854cc16a80",
                   "canonical": "36c3745e21aceded858cbd81799ceee47d068eadf7d82171a339694e8dbdc01c",
                   "queries": 1147, "key_occurrences": 35862, "padded_key_occurrences": 110758},
    "contractnli-test": {"binary": "0d04386d0b92e372e936248d6a76497deeb6e0c06cce4650f973e3b9837e9dd7",
                         "canonical": "1d9b93ecccc8e718e611d8e4b85d79d6e626482a45a0c1dab6181f7a4a0fed6f",
                         "queries": 128, "key_occurrences": 11030, "padded_key_occurrences": 27232},
}
WARM_BRACKETS = 6
COLD_BRACKETS = 4
WARMUPS = e.WARMUPS
LANES = ("stock", "cached")
RTX_PRO = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def verify_source(manifest_pin):
    raw = e.read(ROOT / MANIFEST, manifest_pin, 5000)
    actual = {}
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split("  ", maxsplit=1)
        e.need(name in FILES and name not in actual and e.is_pin(pin), "e439-stage-member")
        actual[name] = pin
    e.need(set(actual) == FILES and actual["PROSPECTIVE_E439.md"] == PROTOCOL
           and actual["inherited_e432/E432_STAGE.sha256"] == E432_STAGE, "e439-stage-inherited-lock")
    for name, wanted in actual.items():
        e.read(ROOT / name, wanted, 512 * 1024)
    e.verify_source(E432_STAGE)


def batches(corpus):
    for first in range(0, corpus.scope.questions, e.BATCH):
        yield np.arange(first, min(first + e.BATCH, corpus.scope.questions))


@dataclass(frozen=True)
class Projection:
    query: torch.Tensor
    keys: torch.Tensor

    @property
    def bytes(self):
        return (self.query.numel() * self.query.element_size()
                + self.keys.numel() * self.keys.element_size())


@dataclass(frozen=True)
class OccurrenceCache:
    owner: object
    padded: tuple[Projection, ...]

    @property
    def bytes(self):
        return sum(k.bytes for k in self.padded)


class Resident(e.Resident):
    def __init__(self, case, device):
        super().__init__(case, device)
        self.creation_token = object()

    @torch.no_grad()
    def build(self):
        stored = []
        for rows in batches(self.case.corpus):
            offsets, _ = self.panel.coordinates(rows)
            query, keys, kinds = self.panel.features(rows, offsets)
            # Same original advanced gather, GEMM operand layout, and factor operation order.
            key_projection = keys @ self.model.v
            query_projection = query @ self.model.u
            e.need(key_projection.shape == (*kinds.shape, e.RANK)
                   and query_projection.shape == (len(rows), e.RANK)
                   and key_projection.dtype == query_projection.dtype == torch.float32,
                   "e439-padded-original-matmul-shapes")
            stored.append(Projection(query_projection, key_projection))
        return OccurrenceCache(self.creation_token, tuple(stored))

    @torch.no_grad()
    def scores_cached(self, cache):
        e.need(isinstance(cache, OccurrenceCache) and cache.owner is self.creation_token,
               "e439-fixed-resident-cache-binding")
        c = self.case.corpus
        result = np.empty(int(c.offsets[-1]), dtype=np.float32)
        for rows, proj in zip(batches(c), cache.padded, strict=True):
            occurrence, valid = self.panel.coordinates(rows)
            query, keys, kinds = self.panel.features(rows, occurrence)
            e.need(kinds.shape == keys.shape[:2], "matched-candidate-kind-transfer")
            cosine = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)
            values = 20 * (cosine + (proj.keys * proj.query.unsqueeze(1)).sum(-1))
            host = values.cpu().numpy()
            result[occurrence[valid]] = host[valid]
        e.need(result.dtype == np.float32 and np.isfinite(result).all(), "e439-finite-original-score-buffer")
        return result

    def score_and_rank(self, lane, cache=None):
        if lane == "stock":
            return super().score_and_rank("stock")
        e.need(lane == "cached", "e439-comparison-lane")
        logits = self.scores_cached(cache)
        return logits, original.stable_ranks(logits, self.case.corpus.offsets)


def bracket_order(bracket):
    if bracket % 2 == 0:
        return ("stock", "cached", "cached", "stock")
    return ("cached", "stock", "stock", "cached")


def paired_order(order):
    for left, right in ((0, 1), (2, 3)):
        if order[left] == "stock":
            yield left, right
        else:
            yield right, left


def cold_measure(case, lane, clock):
    # Exact E432 measurement boundaries, fresh residence for each measured position.
    clock.clear_allocator()
    clock.reset_peak()
    before = clock.memory()
    began = perf_counter_ns()
    resident, preload = clock.measure(lambda: Resident(case, clock.device))
    cache, build = clock.measure(resident.build) if lane == "cached" else (None, None)
    first, first_measure = clock.measure(lambda: resident.score_and_rank(lane, cache))
    total = (perf_counter_ns() - began) / 1_000_000
    cold_memory = clock.memory()
    clock.reset_peak()
    for _ in range(WARMUPS):
        warm = resident.score_and_rank(lane, cache)
        e.need(e.repeated(first, warm), "e439-unrepeatable-cold-to-warm-scope")
    clock.sync()
    warm_memory = clock.memory()
    output = {"preload": preload, "build": build, "first_score_rank": first_measure,
              "cold_total_wall_ms": total,
              "cold_phase_wall_sum_ms": preload["wall_ms"] + first_measure["wall_ms"]
                  + (build["wall_ms"] if build is not None else 0.),
              "allocator_before": before, "allocator_cold_scope": cold_memory,
              "allocator_warmed_scope": warm_memory, "logical_cache_bytes": cache.bytes if cache is not None else 0}
    del resident, cache
    return first, output


def cold_runs(case, clock, brackets):
    all_rows, pairs, refs = [], [], {}
    for bracket in range(brackets):
        order = bracket_order(bracket)
        by_position = []
        for pos, lane in enumerate(order):
            value, record = cold_measure(case, lane, clock)
            e.need(e.repeated(refs.setdefault(lane, value), value), "e439-cold-same-lane-bit-replay")
            by_position.append(record)
            row = {"bracket": bracket, "position": pos, "lane": lane, **record,
                   "scores_and_full_ranks_equal_stock_reference": e.repeated(refs["stock"], value)}
            all_rows.append(row)
        for a, b in paired_order(order):
            stock, cached = by_position[a], by_position[b]
            pairs.append({"bracket": bracket, "order": [order[i] for i in sorted((a, b))],
                          "cached_minus_stock_cold_total_ms": cached["cold_total_wall_ms"] - stock["cold_total_wall_ms"],
                          "cached_minus_stock_first_score_rank_wall_ms": (
                              cached["first_score_rank"]["wall_ms"] - stock["first_score_rank"]["wall_ms"])})
    return all_rows, pairs, refs


def warm_runs(case, clock, refs, brackets):
    clock.clear_allocator()
    resident = Resident(case, clock.device)
    cache = resident.build()
    untimed_match = True
    for lane in LANES:
        for _ in range(WARMUPS):
            replay = resident.score_and_rank(lane, cache)
            e.need(e.repeated(refs[lane], replay), "e439-unrepeatable-warm-reference")
            untimed_match &= e.repeated(refs["stock"], replay)
    clock.sync()
    rows, pairs = [], []
    for bracket in range(brackets):
        order = bracket_order(bracket)
        timed = []
        for pos, lane in enumerate(order):
            result, elapsed = clock.measure(lambda: resident.score_and_rank(lane, cache))
            e.need(e.repeated(refs[lane], result), "e439-unrepeatable-measured-warm-endpoint")
            timed.append(elapsed)
            rows.append({"bracket": bracket, "position": pos, "lane": lane, **elapsed,
                         "scores_and_full_ranks_equal_stock_reference": e.repeated(refs["stock"], result)})
        for a, b in paired_order(order):
            stock, cached = timed[a], timed[b]
            pairs.append({"bracket": bracket, "order": [order[i] for i in sorted((a, b))],
                          "stock_minus_cached_wall_ms": stock["wall_ms"] - cached["wall_ms"],
                          "stock_minus_cached_cuda_event_ms": stock["cuda_event_ms"] - cached["cuda_event_ms"]
                          if clock.cuda else None, "stock_over_cached_wall_ratio": stock["wall_ms"] / cached["wall_ms"]})
    return rows, pairs, untimed_match


def summarize_rows(rows, measured):
    return {lane: e.summary([measured(row) for row in rows if row["lane"] == lane])
            for lane in LANES}


def run(case, device, cold=COLD_BRACKETS, warm=WARM_BRACKETS):
    e.need(type(cold) is type(warm) is int and cold > 0 and warm > 0, "e439-clock-bracket-count")
    clock = e.Stopwatch(device)
    if clock.cuda:
        torch.empty(1, device=device)
        clock.sync()
    cold_rows, cold_pairs, references = cold_runs(case, clock, cold)
    warm_rows, pairs, untimed_match = warm_runs(case, clock, references, warm)
    checks = e.parity(references["stock"], references["cached"], case.corpus)
    exact_all = all(r["scores_and_full_ranks_equal_stock_reference"] for r in (*cold_rows, *warm_rows))
    exact = bool(checks["raw_score_bits_exact"] and checks["exact_full_stable_ranks"]
                 and checks["exact_ordered_top3"] and exact_all and untimed_match)
    checks.update(cold_and_warm_all_per_lane_repeat=True,
                  every_cold_warm_and_untimed_score_and_full_rank_equal_stock=bool(exact_all and untimed_match),
                  qualified_as_bit_exact_full_ranking=exact)
    geo = e.case_geometry(case)
    byte_count = (geo["queries"] + geo["padded_key_occurrences"]) * e.RANK * 4
    e.need(all(r["logical_cache_bytes"] == (byte_count if r["lane"] == "cached" else 0) for r in cold_rows),
           "e439-logical-padded-byte-accounting")
    savings = [p["stock_minus_cached_wall_ms"] for p in pairs]
    cold_penalty = [p["cached_minus_stock_cold_total_ms"] for p in cold_pairs]
    startup, delta = (float(np.median(x)) for x in (cold_penalty, savings))
    build = float(np.median([row["build"]["wall_ms"] for row in cold_rows if row["lane"] == "cached"]))
    total_uses, reuse = (e.break_even(delta, startup), e.break_even(delta, build)) if exact else (None, None)
    return {"layout": case.layout, "canonical_case_sha256": case.case_sha256, "case_geometry": geo,
            "cold_order_and_scopes": cold_rows, "cold_matched_pairs": cold_pairs,
            "warm_order": warm_rows, "warm_matched_pairs": pairs,
            "cold_summary_wall_ms": {
                "preload": summarize_rows(cold_rows, lambda row: row["preload"]["wall_ms"]),
                "build_cached": e.summary([row["build"]["wall_ms"] for row in cold_rows if row["lane"] == "cached"]),
                "first_score_rank": summarize_rows(cold_rows, lambda row: row["first_score_rank"]["wall_ms"]),
                "total": summarize_rows(cold_rows, lambda row: row["cold_total_wall_ms"]),
                "cold_paired_startup_overhead": e.summary(cold_penalty)},
            "warm_summary_wall_ms": summarize_rows(warm_rows, lambda row: row["wall_ms"]),
            "warm_summary_cuda_event_ms": summarize_rows(warm_rows, lambda row: row["cuda_event_ms"]) if clock.cuda else None,
            "warm_median_of_paired_speed_ratio": float(np.median([p["stock_over_cached_wall_ratio"] for p in pairs])),
            "warm_paired_savings_wall_ms": e.summary(savings), "logical_cached_projection_bytes": byte_count,
            "amortization_from_measured_paired_median": {
                "strict_warm_reuses_to_pay_explicit_cache_build": reuse,
                "strict_future_warm_passes_after_first_cold_pass": total_uses,
                "strict_total_uses_including_first_cold_pass": total_uses + 1 if total_uses is not None else None,
                "cached_minus_stock_cold_total_median_paired_ms": startup,
                "favorable_median_warm_saving": delta > 0.,
                "gate_requires_exact_parity_and_favorable_warm_saving": True},
            "decision": checks}


def policy(device):
    torch.set_float32_matmul_precision("highest")
    original.torch_policy()
    e.need(torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32
           and torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == 1, "e439-original-deterministic-fp32")
    if device.type == "cuda":
        e.need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "e439-one-visible-cuda-device")
        e.need(torch.cuda.get_device_properties(device).name == RTX_PRO and str(torch.__version__) == "2.8.0+cu128",
               "e439-e432-matched-rtx-runtime")


def main(args):
    verify_source(args.stage_sha256)
    device = torch.device(args.device)
    policy(device)
    committed_input = None
    if args.native_role:
        e.need(args.owner_input is not None, "e439-fixed-native-case-requires-owner-input")
        bind = NATIVE[args.native_role]
        case = e.owner_case(args.owner_input, bind["binary"])
        geometry = e.case_geometry(case)
        e.need(case.case_sha256 == bind["canonical"] and all(geometry[k] == bind[k] for k in
                                   ("queries", "key_occurrences", "padded_key_occurrences")), "e439-exact-e432-native-numeric")
        cases = [case]
        committed_input = bind["binary"]
    else:
        e.need(args.owner_input is None, "e439-generated-servo-no-owner-input")
        cases = [e.generated_case(name) for name in (e.CASES if args.case == "all" else (args.case,))]
        pins = json.loads((SOURCE / "GENERATED_FIXTURE.safe.json").read_bytes())["generated_profiles"]
        e.need(all(case.case_sha256 == pins[case.layout]["canonical_case_sha256"] for case in cases),
               "e439-exact-e432-generated-canonical")
    study = [run(case, device) for case in cases]
    exact = all(row["decision"]["qualified_as_bit_exact_full_ranking"] for row in study)
    print(e.write(args.output, {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": args.stage_sha256,
                                "e432_source_stage_sha256": E432_STAGE, "inherited_stock_scorer_sha256": e.ORIGINAL,
                                "generated_only": args.native_role is None, "native_role": args.native_role,
                                "binary_input_sha256": committed_input, "runtime": e.runtime(device),
                                "warm_brackets": WARM_BRACKETS, "cold_brackets": COLD_BRACKETS,
                                "warmups_per_lane": WARMUPS, "safe_aggregate_only": True,
                                "cache_contains_final_scores_or_ranks": False, "all_cases_exact": exact, "cases": study}))
    return exact


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--case", choices=(*e.CASES, "all"))
    choices.add_argument("--native-role", choices=tuple(NATIVE))
    parser.add_argument("--owner-input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    try:
        if not main(parser.parse_args()):
            raise SystemExit(2)
    except (ValueError, TypeError, RuntimeError, KeyError, OSError):
        raise SystemExit("e439 stopped at device, custody, shape, exact replay or timing invariant") from None
