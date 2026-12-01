#!/usr/bin/env python3
"""Exact opaque CPU ranking with staged and whole-request worker controls."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path
import platform
from statistics import median
from threading import local
from time import perf_counter_ns, process_time_ns

import numpy as np

import prepare


BASE = prepare.BASE
K = 128
BASELINE = "previous_partial_serial"
SINGLE = "native_serial"
WORKERS = {"native_final_pool2": 2, "native_final_pool4": 4}
REQUEST = "native_request_pool4"
FULL = "full_hybrid_after_query_encoding"


class Native:
    def __init__(self, path):
        lib = ctypes.CDLL(str(path))
        ptr, count = ctypes.c_void_p, ctypes.c_size_t
        self.direct = (lib.native_top128, lib.native_top128_fp64)
        for method in self.direct:
            method.argtypes = [ptr, count, count, ptr, ptr]
            method.restype = None
        self.create = lib.new_selector_pool
        self.create.argtypes = [count, count, count, ctypes.c_int]
        self.create.restype = ptr
        self.apply = lib.select_with_pool
        self.apply.argtypes = [ptr, ptr, ptr, ctypes.c_int]
        self.apply.restype = None
        self.destroy = lib.free_selector_pool
        self.destroy.argtypes = [ptr, ctypes.c_int]
        self.destroy.restype = None


class Selector:
    def __init__(self, native, width, batch, dtype, workers=1):
        self.native = native
        self.width = width
        self.batch = batch
        self.dtype = np.dtype(dtype)
        self.fp64 = int(self.dtype == np.float64)
        self.result = np.empty((batch, K), dtype=np.uint32)
        self.pool = native.create(width, batch, workers, self.fp64) if workers > 1 else None
        prepare.require(self.pool or workers == 1, "native capped pool could not start")
        self.scratch = np.empty(width, dtype=np.uint64 if self.fp64 else np.uint32) if workers == 1 else None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        if self.pool:
            self.native.destroy(self.pool, self.fp64)

    def __call__(self, rows):
        prepare.require(rows.dtype == self.dtype and rows.shape == (self.batch, self.width)
                        and rows.flags.c_contiguous, "native selector input changed")
        output = self.result.ctypes.data
        if self.pool:
            self.native.apply(self.pool, rows.ctypes.data, output, self.fp64)
        else:
            self.native.direct[self.fp64](rows.ctypes.data, self.width, self.batch, self.scratch.ctypes.data, output)
        return self.result


def fixture(native):
    rng = np.random.default_rng(982337)
    matched = {}
    for dtype in (np.float32, np.float64):
        checked = 0
        for n in (129, 317, 1029, 37197):
            # Exact f64-reciprocal and neighboring representable cutoffs, including signed zero.
            offset = dtype(1.0 / 61)
            below = np.nextafter(offset, dtype(0))
            above = np.nextafter(offset, dtype(1))
            rows = rng.choice(np.array([offset, below, above, dtype(0.0), dtype(-0.0)], dtype=dtype), (8, n))
            rows[3] = 0.0
            rows[3, ::2] = -0.0
            ref = np.argsort(-rows, axis=1, kind="stable")[:, :K]
            with ExitStack() as stack:
                for workers in (1, 2, 4):
                    arm = stack.enter_context(Selector(native, n, len(rows), dtype, workers))
                    for _ in range(3):
                        prepare.require(np.array_equal(arm(rows), ref), "native exact equality fixture failed")
            checked += len(rows)
        matched[np.dtype(dtype).name] = checked
    return matched


class DataStage:
    def __init__(self, torch, vectors, embeddings, requests, ids, lexical_index, lexical_ranker, ranking):
        self.torch = torch
        self.vectors = vectors
        self.embeddings = embeddings
        self.requests = requests
        self.ids = np.asarray(ids, dtype="S64")
        self.width = len(ids)
        self.lexical = lexical_index
        self.lexical_ranker = lexical_ranker
        self.reference = ranking["reference"]
        self.partial = ranking["partial_stable_descending"]
        self.fuse = ranking["score_fuse"]

    def score(self, positions):
        rows = np.empty((len(positions), self.width), dtype=np.float32)
        with self.torch.inference_mode():
            for dst, position in enumerate(positions):
                rows[dst] = (self.embeddings[position:position + 1] @ self.vectors.T).numpy()[0]
        return rows

    def from_base(self, pair):
        position, scores = pair
        dense = np.argsort(-scores, kind="stable")
        lexical = self.lexical_ranker(self.lexical, self.requests[position])
        return dense[:K].copy(), self.fuse(lexical, dense)

    def transform(self, positions, scores):
        dense, fused = zip(*(self.from_base(pair) for pair in zip(positions, scores, strict=True)), strict=True)
        return np.stack(dense), np.stack(fused)

    def canonical_outputs(self, dense_top, fused, selection):
        return self.ids[dense_top], self.ids[selection(fused)]

    def each(self, scores, method):
        return np.stack([method(row, K) for row in scores])

    def gemm_difference(self, canonical_scores, fused_order):
        width = self.width
        mismatch = {"different_fp32_bits": 0, "different_dense_top128_rows": 0,
                    "different_hybrid_top128_rows": 0, "max_absolute_score_difference": 0.0}
        for pos in range(0, len(canonical_scores), 8):
            with self.torch.inference_mode():
                compared = (self.embeddings[pos:pos + 8] @ self.vectors.T).numpy()
            ref = canonical_scores[pos:pos + 8]
            prepare.require(compared.shape == (len(ref), width) and np.isfinite(compared).all(),
                            "batched diagnostic score shape changed")
            mismatch["different_fp32_bits"] += int(np.count_nonzero(ref.view(np.uint32) != compared.view(np.uint32)))
            max_d = float(np.max(np.abs(ref.astype(np.float64) - compared)))
            mismatch["max_absolute_score_difference"] = max(max_d, mismatch["max_absolute_score_difference"])
            d, f = self.transform(range(pos, pos + len(ref)), compared)
            mismatch["different_dense_top128_rows"] += int(np.count_nonzero(np.any(d != self.each(ref, self.reference), axis=1)))
            mismatch["different_hybrid_top128_rows"] += int(np.count_nonzero(np.any(
                self.each(f, self.reference) != fused_order[pos:pos + len(ref)], axis=1,
            )))
        return mismatch


def exact_return(actual, expected):
    if isinstance(actual, tuple):
        return all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))
    return np.array_equal(actual, expected)


def timed(arms, groups, expected, config, seed):
    names = tuple(arms)
    for i, group in enumerate(groups):
        for arm, entry in arms.items():
            prepare.require(exact_return(entry(group), expected[i]), f"opaque ordered output mismatch in {arm}")
    rng = np.random.default_rng(seed)
    clock = {arm: [] for arm in names}
    process = {arm: [] for arm in names}
    for _ in range(config["paired_blocks"]):
        group_order = rng.permutation(len(groups))
        for arm in rng.permutation(names):
            wall, cpu = perf_counter_ns(), process_time_ns()
            for i in group_order:
                arms[arm](groups[i])
            used = process_time_ns() - cpu
            elapsed = perf_counter_ns() - wall
            clock[arm].append(elapsed / 1e6)
            process[arm].append(used / 1e6)
    out = {"wall_ms_by_block": clock, "process_cpu_ms_by_block": process,
           "median_wall_ms_for_16_requests": {a: median(v) for a, v in clock.items()}}
    out["mean_active_cpu_cores_paired_median"] = {
        a: median([t / s for t, s in zip(process[a], clock[a], strict=True)]) for a in names
    }
    comparisons = {}
    for arm in names[1:]:
        ratios = [a / b for a, b in zip(clock[arm], clock[BASELINE], strict=True)]
        comparisons[arm] = {"paired_median_ratio": median(ratios), "paired_ratios": ratios,
                            "blocks_meeting_10pct": sum(ratio <= .9 for ratio in ratios)}
    out["vs_previous_partial"] = comparisons
    out["ordered_rows_each_arm_verified"] = sum(len(group) for group in groups)
    return out


def measure(stage, native, ordinal, config):
    plan = config["timing"]
    n = len(stage.requests)
    prepare.require(n == len(stage.embeddings) == 16, "benchmark panel shape changed")
    starts = perf_counter_ns()
    ready32 = stage.score(range(n))
    stage1 = perf_counter_ns()
    dense_ref, ready64 = stage.transform(range(n), ready32)
    stage2 = perf_counter_ns()
    prepare.require(ready32.dtype == np.float32 and ready64.dtype == np.float64
                    and np.isfinite(ready32).all() and np.isfinite(ready64).all(), "nonfinite ready scores")
    ref32 = stage.each(ready32, stage.reference)
    ref64 = stage.each(ready64, stage.reference)
    prepare.require(np.array_equal(dense_ref, ref32), "dense rank prefix mismatch")
    diag = stage.gemm_difference(ready32, ref64)
    clocks = {}
    for batch in plan["batch_sizes"]:
        groups = [range(i, i + batch) for i in range(0, n, batch)]
        spans = lambda group: slice(group.start, group.stop)
        prefix = plan["order_seed"] + ordinal * 1007 + batch * 37
        selected_counts = WORKERS if batch > 1 else {}
        components = {}
        for variant, rows, expected in (("dense_fp32_ready", ready32, ref32), ("fused_fp64_ready", ready64, ref64)):
            with ExitStack() as stack:
                sels = {name: stack.enter_context(Selector(native, stage.width, batch, rows.dtype, workers))
                        for name, workers in {SINGLE: 1, **selected_counts}.items()}
                arms = {BASELINE: lambda group: stage.ids[stage.each(rows[spans(group)], stage.partial)]}
                for name, sel in sels.items():
                    arms[name] = lambda group, s=sel: stage.ids[s(rows[spans(group)])]
                components[variant] = timed(arms, groups, [stage.ids[expected[spans(g)]] for g in groups],
                                            plan, prefix + (1 if variant.startswith("dense") else 2))
        with ExitStack() as stack:
            selectors = {
                name: stack.enter_context(Selector(native, stage.width, batch, np.float64, workers))
                for name, workers in {SINGLE: 1, **selected_counts}.items()
            }
            selector_functions = {BASELINE: lambda rows: stage.each(rows, stage.partial), **selectors}

            def stage_out(positions, selector):
                scores = stage.score(positions)
                dense, fused = stage.transform(positions, scores)
                return stage.canonical_outputs(dense, fused, selector)

            arms = {name: (lambda group, selector=selector: stage_out(group, selector))
                    for name, selector in selector_functions.items()}
            if batch > 1:
                executor = stack.enter_context(ThreadPoolExecutor(max_workers=4))
                resources = local()

                def query(pair):
                    dense, f = stage.from_base(pair)
                    if not hasattr(resources, "selection"):
                        resources.selection = Selector(native, stage.width, 1, np.float64)
                    selected = resources.selection(f[None, :])[0].copy()
                    return dense, selected

                def request_workers(group):
                    scores = stage.score(group)
                    results = executor.map(query, zip(group, scores, strict=True))
                    dense, hybrid = zip(*results, strict=True)
                    return stage.ids[np.stack(dense)], stage.ids[np.stack(hybrid)]

                arms[REQUEST] = request_workers
            expected = [(stage.ids[ref32[spans(g)]], stage.ids[ref64[spans(g)]]) for g in groups]
            components[FULL] = timed(arms, groups, expected, plan, prefix + 3)
        clocks[str(batch)] = components
    return {"cutoff_ordinal": ordinal, "candidate_width": stage.width, "coverage": clocks,
            "cross_batch_score_diagnostic": diag,
            "setup_only_prefabrication_components_ms": {"singleton_score_and_pack": (stage1 - starts) / 1e6,
                                                       "lexical_dense_base_sort_and_fusion": (stage2 - stage1) / 1e6}}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture-only", action="store_true")
    options = parser.parse_args()
    lock = prepare.read(BASE / "lock.json")
    for name, digest in lock["source_sha256"].items():
        prepare.require(prepare.digest(BASE / name) == digest, "locked benchmark source changed")
    prepare.require(prepare.digest(options.native) == lock["native_binary_sha256"], "native binary changed")
    native = Native(options.native)
    fixtures = fixture(native)
    if options.fixture_only:
        print(json.dumps({"native_dtype_fixture_rows": fixtures}, sort_keys=True))
        return

    import torch
    from threadpoolctl import threadpool_info

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    flags = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    prepare.require(all(os.environ.get(name) == "1" for name in flags), "inner BLAS thread cap not established")
    pools = threadpool_info()
    prepare.require(all(item["num_threads"] == 1 for item in pools if item["user_api"] in ("blas", "openmp")),
                    "timing would oversubscribe a BLAS or OpenMP runtime")
    plan, commitment = prepare.verified_plan()
    prepare.require(prepare.digest(BASE.parent / "metal_exact_partial_rank" / "native.cc")
                    == plan["source"]["prior_fp32_native_cpp_sha256"], "frozen FP32 native source differs")
    prior = prepare.read_prior()
    paths = prepare.verify_helpers(prior)
    src, lex, ranks = prepare.packed_inputs(prior, paths)
    banks = prepare.blind(prepare.SCOPE / "augmented-banks.json.gz", prior["bank_sha256"])
    by_cue = prepare.by_cutoff(prior)
    chosen = prepare.selected_positions()
    encoded = prepare.read(BASE / "encoding-receipt.json")
    prepare.require(encoded["selection_receipt_sha256"] == prepare.digest(BASE / "selection-receipt.json"),
                    "restricted embeddings selection mismatch")
    cache = prepare.read(paths["cache-manifest.json"])
    prepare.require(cache["candidate_source_sha256"] == prior["bank_sha256"]
                    and cache["asset_manifest_sha256"] == prior["files"]["assets.json"], "cache scope differs")
    vectors_path = prepare.CACHE / "vectors.npy"
    prepare.require(prepare.digest(vectors_path) == cache["vector_sha256"], "cache values changed")
    vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
    texts, partitions = src["content_map"](banks)
    lookup = {key: index for index, (key, _, _) in enumerate(cache["rows"])}
    prepare.require(vectors.dtype == np.float32 and set(lookup) == set(texts), "verified corpus vector layout changed")
    lex_ranker = src["full_ranker"](lex)
    receipts = []
    for i, (bank, (ids, keys)) in enumerate(zip(banks, partitions, strict=True)):
        embeddings_path = BASE / f"query-embeddings-{i}.private.npy"
        prepare.require(prepare.digest(embeddings_path) == encoded["restricted_embedding_sha256_by_cutoff"][i],
                        "unique selected embeddings changed")
        embedding = torch.from_numpy(np.load(embeddings_path, allow_pickle=False))
        before_cache = perf_counter_ns()
        packed = torch.from_numpy(vectors[[lookup[k] for k in keys]])
        cache_ms = (perf_counter_ns() - before_cache) / 1e6
        before_index = perf_counter_ns()
        lex_index = lex.Index(bank["profiles"])
        lex_ms = (perf_counter_ns() - before_index) / 1e6
        prepare.require(ids == lex_index.ids and len(set(ids)) == len(ids)
                        and bool(torch.isfinite(packed).all()), "opaque corpus identity or finite check failed")
        requests = [by_cue[i][j] for j in chosen[i]]
        stage = DataStage(torch, packed, embedding, requests, ids, lex_index, lex_ranker, ranks)
        row = measure(stage, native, i, plan)
        row["one_time_cache_and_packing"] = {"candidate_view_packing_ms": cache_ms, "lexical_index_build_ms": lex_ms,
                                              "packed_candidate_fp32_bytes": packed.numel() * 4}
        receipts.append(row)
    adopted = {}
    b1_pass = all(x["coverage"]["1"][FULL]["vs_previous_partial"][SINGLE]["paired_median_ratio"] <= 1.05
                  for x in receipts)
    for arm in (SINGLE, *WORKERS, REQUEST):
        adopted[arm] = b1_pass and all(
            x["coverage"]["8"][FULL]["vs_previous_partial"][arm]["paired_median_ratio"] <= .9
            and x["coverage"]["8"][FULL]["vs_previous_partial"][arm]["blocks_meeting_10pct"] >= 6
            for x in receipts
        )
    out = {
        "workflow_lock_sha256": prepare.digest(BASE / "lock.json"), "protocol_sha256": commitment,
        "signed_opaque_corpus_used": True, "selection_receipt": prepare.read(BASE / "selection-receipt.json"),
        "encoding_scope_timing": {k: encoded[k] for k in ("query_encoding_seconds_by_cutoff", "offline_model_load_seconds")},
        "runtime": {"platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__,
                    "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                    "blas_runtime_limits": [{k: row[k] for k in ("user_api", "internal_api", "num_threads")} for row in pools]},
        "native_dtype_fixture_rows": fixtures, "cutoff_results": receipts,
        "exact_output_gate": True, "b1_serial_no_more_than_5pct_regression": b1_pass,
        "full_stage_adoption": adopted, "relevance_or_protected_payloads_read": False,
    }
    prepare.write_new(options.output, out)
    print(json.dumps({"exact": True, "full_stage_adoption": adopted}, sort_keys=True))


if __name__ == "__main__":
    main()
