#!/usr/bin/env python3
"""Sealed local CPU retrieval for the qualified development synopsis roster."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import hmac
import importlib.util
from itertools import combinations
import json
import lzma
from math import log1p
import os
from pathlib import Path
import platform
import secrets
import sys
from time import perf_counter_ns
from types import FunctionType

import numpy as np


ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "restricted"
LOCK = ROOT / "run-lock.json"
REPO = Path("__KAM_LAYOUT_REPO__")
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
ARCHIVE = Path("__KAM_LAYOUT_ARCHIVE__")
MATERIAL = Path("__KAM_LAYOUT_MATERIAL__")
REPLAY = Path("__KAM_LAYOUT_REPLAY__")
SIDECAR = Path("__KAM_LAYOUT_SIDECAR__")
PREVIOUS = ROOT.parent / "debian_synopsis_probe/roster-eligible-with-components.json"
DESIGN = ROOT.parent / "uncertain_address_routing_design/development-lexical-scout.md"
SOURCE = REPO / "scripts/replay_inputs/debian_synopsis_roster/roster_synopsis.py"
PUBLIC_RELEASE = RESULTS / "ld-debian-snapshot-fit-development-materialization.json"
PUBLIC_EXPANSION = RESULTS / "ld-debian-snapshot-main-source-expansion.json"
PUBLIC_SYNOPSES = RESULTS / "ld-debian-synopsis-roster-summary.json"
PHASE = "development"
SCOPE = ["sid", "main", "amd64", "Version"]
DEPTHS = (16, 32, 64, 128)
METHODS = ("bm25_trigram_rrf", "mean_token_trigram_dice")
EXPECTED = {"eligible": 749, "witness": 119, "capture_disjoint_witness": 73, "blocks": 4, "captures": 5}
TIMING = {"warmups": 3, "measurements": 8, "batch_sizes": [1, 64]}
PINS = {
    SOURCE: "914d1ec6a08f97a5f4d5e6808593db42f9c34d5b51266be30bee617b52653b44",
    PUBLIC_EXPANSION: "16cea9afecc1c16f0c93b9acaf209192405fb53dca2cd3d0290c6e7a38b0cba9",
    PUBLIC_SYNOPSES: "a80e09f3a562f4ce78aec47ba5ac7b13dcda49a5cb4a03e039a5dd186ce73dfa",
    DESIGN: "01a5b55df1285b37cc00c9f455228fda14584fe18644cc1e5748b43a7b596973",
    SIDECAR / "development-scorer-sidecar.jsonl.gz": "9d3ae7746283a236e595de61a97d80feb4ccd945d64d34981e45de5c8b4a621c",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def packed(data):
    return json.dumps(data, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")


def write_new(path, data, compressed=False):
    content = packed(data) + b"\n"
    if compressed:
        content = gzip.compress(content, mtime=0)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
    os.link(temporary, path)
    temporary.unlink()
    return digest(path)


def read_gzip(path):
    with gzip.open(path, "rb") as stream:
        return json.load(stream)


def roster_api():
    assert digest(SOURCE) == PINS[SOURCE]
    spec = importlib.util.spec_from_file_location("original_roster", SOURCE)
    roster = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(roster)
    return roster


def metadata():
    roster = roster_api()
    plan_path = ARCHIVE / "plan.json"
    signed_path = ARCHIVE / "snapshots/signed-budget.json"
    ledger_path = ARCHIVE / "bounded-fetch-ledger.json"
    source_path = ARCHIVE / "main-qualification.json"
    material_path = MATERIAL / "aggregate-receipt.json"
    readback_path = MATERIAL / "readback-receipt.json"
    plan, signed, ledger, qualified, release = map(read, (plan_path, signed_path, ledger_path, source_path, PUBLIC_RELEASE))
    assert digest(PUBLIC_EXPANSION) == PINS[PUBLIC_EXPANSION]
    assert release["registered_source_qualification"]["sha256"] == digest(PUBLIC_EXPANSION)
    pins = read(PUBLIC_EXPANSION)["immutable_evidence_sha256"]
    assert pins["main-qualification.json"] == digest(source_path)
    assert pins["signed-budget.json"] == qualified["signed_budget_sha256"] == ledger["signed_budget_sha256"] == digest(signed_path)
    assert qualified["plan_sha256"] == signed["plan_sha256"] == digest(plan_path)
    assert pins["bounded-fetch-ledger.json"] == qualified["ledger_sha256"] == digest(ledger_path) and signed["budget_passed"]
    assert release["materialization_receipt_sha256"] == digest(material_path) == roster.MATERIALIZATION_SHA
    assert release["independent_readback_receipt_sha256"] == digest(readback_path) == roster.READBACK_SHA
    days = plan["plan_time_groups"][PHASE]
    assert len(days) == len(set(days)) == EXPECTED["captures"]
    assert not set(days) & set(plan["plan_time_groups"]["evaluation"])
    records = {row["requested_import"]: row for row in signed["releases"]
               if row["requested_import"] in days and row["codename"] == "sid"}
    assert set(records) == set(days)
    captures = []
    for day in days:
        record = records[day]
        pin = record["indexes"][roster.INDEX]
        assert ledger["verified"][pin["sha256"]]["ok"]
        captures.append({"requested": day, "effective": record["effective_import"], **pin})
    assert len({capture["effective"] for capture in captures}) == EXPECTED["captures"]
    files = [DESIGN, SOURCE, PUBLIC_RELEASE, PUBLIC_EXPANSION, PUBLIC_SYNOPSES, PREVIOUS,
             plan_path, signed_path, ledger_path, source_path, material_path, readback_path]
    return roster, plan, release, captures, {str(path): digest(path) for path in files}


def freeze():
    assert not LOCK.exists() and not PRIVATE.exists()
    roster, _, release, captures, pins = metadata()
    for path in [SOURCE, PUBLIC_EXPANSION, PUBLIC_SYNOPSES, DESIGN]:
        assert pins[str(path)] == PINS[path]
    commitment = release["serialized_stream_commitments"]["development_inputs"]
    panel_pin = release["materialization"]["cohorts"][PHASE]["input_receipt_sha256"]
    private_pin = {
        "original_compressed_sha256": panel_pin,
        "shared_canonical_jsonl_sha256": commitment["canonical_jsonl_sha256"],
        "records": commitment["records"],
        "registered_scorer_receipt_sha256": roster.SIDECAR_SHA,
        "registered_development_sidecar_sha256": PINS[SIDECAR / "development-scorer-sidecar.jsonl.gz"],
        "readback_replay_sha256": roster.SIDECAR_REPLAY_SHA,
        "registered_role_witness_sha256": roster.WITNESS_SHA,
    }
    protocol = {
        "name": "kam-ld06-debian-development-lexical-shortlist-scout-v1",
        "scope": PHASE, "cohort": EXPECTED, "build_index": roster.INDEX,
        "dependencies": pins, "inventory": captures, "retained_private_input_pins": private_pin,
        "script_sha256": digest(Path(__file__)), "ranking": list(METHODS),
        "bm25": {"k1": 1.2, "b": .75, "idf": "log1p((n - df + 0.5) / (df + 0.5))", "query_tf": "unique"},
        "dice": "arithmetic mean of token-set and boundary character-trigram-set Dice",
        "rank_fusion": {"offset": 60, "tie_order": "ascending SHA256-HMAC opaque candidate ID"},
        "profile_policy": "same as-of amd64 capture, synopsis tokens only, one row per package ID. For distinct profiles of one package use lexicographically smallest nonempty normalized profile for ranking and keep all profiles in the exact registry. Blank and over-128-token rank profiles are excluded, counted.",
        "bank_query_contract": "query and candidate use scope sid/main/amd64/Version and ordinal cutoff only. Both exact registry and rank inventories come from the entire same eligible as-of signed capture. Typed keys are in a separate process.",
        "query_transform": "deterministic, same text on both dates. Order token positions by SHA256(packed(['debian-scout-omit-v1', tokens, position])) and drop floor(n/4). Rotate retained positions left by 1+SHA256(packed(['debian-scout-rotate-v1', tokens]))[0] mod (remaining_n-1). Independently reviewed wording unavailable.",
        "k": list(DEPTHS), "gate": "100% exact typed and verbatim registry on both dates; joint same-case recall at 64 >=95% on independently reviewed nonliteral singletons. Apply the same numeric rule to the synthetic panel independently for implementation readiness. Mechanical BM25+trigram RRF preregistered as primary, Dice descriptive.",
        "timing": TIMING, "timing_scope": "cold in-process construction from already decoded blind capture profiles; exact query hashing and full two-method retrieval through top-128 opaque output included; I/O and labels excluded. Queries cycle through opaque-ID-sorted requests.",
        "custody": "source curator prepares blind query and candidate projections, restricted typed key inputs and labels. Rank branch never opens separate typed keys or labels. Score joins roles and labels only after both rank and typed result seals are verified.",
        "independent_claims": "full graph one component, descriptive only. Unknown and ambiguous unenrolled. Model evaluation remains blocked until six independently qualified final blocks and independently reviewed classes and wording.",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.system(),
                    "machine": platform.machine(), "thread_limits": {name: os.getenv(name) for name in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    }
    write_new(LOCK, protocol)


def verified_lock():
    lock = read(LOCK)
    assert lock["script_sha256"] == digest(Path(__file__))
    assert lock["runtime"]["numpy"] == np.__version__
    assert lock["runtime"]["python"] == platform.python_version()
    assert all(os.getenv(key) == value == "1" for key, value in lock["runtime"]["thread_limits"].items())
    return lock


def opaque(key, domain, *fields):
    return hmac.new(key, packed((domain, *fields)), "sha256").hexdigest()


def transformed(tokens):
    n = len(tokens)
    assert n >= 4
    order = sorted(range(n), key=lambda position: (hashlib.sha256(packed(["debian-scout-omit-v1", tokens, position])).digest(), position))
    omitted = set(order[:n//4])
    kept = [token for position, token in enumerate(tokens) if position not in omitted]
    r = 1 + hashlib.sha256(packed(["debian-scout-rotate-v1", tokens])).digest()[0] % (len(kept) - 1)
    return kept[r:] + kept[:r]


def read_blind_catalog(path, roster, key):
    variants = defaultdict(set)
    packages = {}
    omitted_empty = 0
    with lzma.open(path, "rb") as incoming:
        data = incoming.read()
    for block in data.split(b"\n\n"):
        item = roster.meaningful_types(block)
        if item is None:
            continue
        name = item[b"Package"].decode("ascii")
        package_id = packages.setdefault(name, opaque(key, "package", name, SCOPE))
        tokens = roster.lexical_tokens(item.get(b"Description", b""))
        if tokens:
            variants[package_id].add(tokens)
        else:
            omitted_empty += 1
    assert len(set(packages.values())) == len(packages)
    all_profiles = {package: sorted(profiles) for package, profiles in sorted(variants.items())}
    return all_profiles, packages, {"catalog_packages": len(packages), "no_normalized_profile_packages": len(packages)-len(variants),
                                    "empty_profile_stanzas": omitted_empty,
                                    "multiple_different_profile_packages": sum(len(p) > 1 for p in all_profiles.values()),
                                    "rank_selected_profiles_over_128_tokens": sum(len(p[0]) > 128 for p in all_profiles.values())}


def prepare():
    lock = verified_lock()
    roster, plan, release, captures, pins = metadata()
    assert captures == lock["inventory"] and pins == lock["dependencies"]
    PRIVATE.mkdir(mode=0o700)
    key = secrets.token_bytes(32)
    load_development = FunctionType(roster.extract_roster.__code__, dict(vars(roster), PHASES=(PHASE,)))
    cases = load_development(MATERIAL, release, plan)
    rows = cases[PHASE]
    assert len(rows) == lock["retained_private_input_pins"]["records"]
    catalogs, blind_banks, typed_banks, stats = {}, [], [], []
    days = [capture["requested"] for capture in captures]
    targets = {day: set() for day in days}
    for package, _, _, _, left, right in rows.values():
        targets[left].add(package)
        targets[right].add(package)
    for ordinal, capture in enumerate(captures):
        path = ARCHIVE / "indexes" / (capture["sha256"] + ".xz")
        assert path.stat().st_size == capture["bytes"] and digest(path) == capture["sha256"]
        day = days[ordinal]
        catalogs[day], expected_packages, expected_normalized = roster.scan(path, targets[day])
        profiles, packages, statistics = read_blind_catalog(path, roster, key)
        assert len(packages) == expected_packages
        assert len({tuple(cue) for values in profiles.values() for cue in values}) == expected_normalized
        blind_banks.append({"ordinal": ordinal, "profiles": profiles})
        typed_banks.append({"ordinal": ordinal, "keys": packages})
        stats.append(statistics)
    eligible, verified = roster.synopsis_gate(cases, catalogs, plan["minimum_components"])
    eligible = eligible[PHASE]
    assert len(eligible) == EXPECTED["eligible"] and len(set(eligible.values())) == EXPECTED["blocks"]
    typed_queries, blind_queries, case_labels = [], [], {}
    fixed_ranking_ids = set()
    for case, row in rows.items():
        if case not in eligible:
            continue
        package, _, _, block, left, right = row
        name = package.decode("ascii")
        words = roster.lexical_tokens(catalogs[left][package][3])
        omitted_reordered = transformed(words)
        assert len(omitted_reordered) >= 3 and len(omitted_reordered) < len(words)
        pair = []
        for day in (left, right):
            ordinal = days.index(day)
            typed, verbatim, changed = (opaque(key, "request", case, ordinal, kind) for kind in ("typed", "verbatim", "synthetic"))
            fixed_ranking_ids.update((verbatim, changed))
            target = typed_banks[ordinal]["keys"][name]
            typed_queries.append([typed, ordinal, name])
            blind_queries.extend(([verbatim, ordinal, words], [changed, ordinal, omitted_reordered]))
            pair.append({"typed": typed, "verbatim": verbatim, "synthetic": changed, "target": target, "capture": ordinal})
        assert pair[0]["target"] == pair[1]["target"]
        case_labels[case] = {"block": block, "known_singleton": True, "pair": pair}
    assert len(fixed_ranking_ids) == 4 * len(eligible)
    assert len({item[0] for item in typed_queries}) == 2 * len(eligible)
    outputs = {
        "blind.json.gz": {"banks": blind_banks, "queries": sorted(blind_queries)},
        "typed-input.json.gz": {"banks": typed_banks, "queries": sorted(typed_queries)},
        "labels.json.gz": {"cases": case_labels, "full_roster_case_ids": sorted(rows)},
    }
    hashes = {name: write_new(PRIVATE / name, payload, compressed=True) for name, payload in outputs.items()}
    write_new(ROOT / "preparation-receipt.json",
              {"lock_sha256": digest(LOCK), "private_projection_sha256": hashes, "capture_profile_counts": stats,
               "qualified_roster": verified[PHASE], "development_only_capture_count": len(captures),
               "heldout_catalogs_or_rows_opened": 0})


def preparation(lock):
    receipt = read(ROOT / "preparation-receipt.json")
    assert receipt["lock_sha256"] == digest(LOCK)
    assert receipt["development_only_capture_count"] == lock["cohort"]["captures"]
    return receipt


def projection(receipt, name):
    path = PRIVATE / name
    assert digest(path) == receipt["private_projection_sha256"][name]
    return read_gzip(path)


def seal(stem, bytes_sha):
    return write_new(ROOT / (stem + "-seal.json"), {"sha256": bytes_sha,
                     "lock_sha256": digest(LOCK), "preparation_receipt_sha256": digest(ROOT / "preparation-receipt.json")})


def typed_controls():
    lock = verified_lock()
    receipt = preparation(lock)
    inputs = projection(receipt, "typed-input.json.gz")
    banks = {row["ordinal"]: row["keys"] for row in inputs["banks"]}
    results = {}
    for request, ordinal, address in inputs["queries"]:
        assert request not in results
        found = banks[ordinal].get(address)
        results[request] = [found] if found is not None else []
    seal("typed", write_new(PRIVATE / "typed-results.json.gz", results, compressed=True))


def grams(tokens):
    phrase = " " + " ".join(tokens) + " "
    return {phrase[i:i+3] for i in range(len(phrase)-2)}


class Index:
    def __init__(self, profiles):
        exact = defaultdict(list)
        ids, lengths, gram_counts, token_counts = [], [], [], []
        terms, characters = defaultdict(list), defaultdict(list)
        for package, variants in profiles.items():
            for profile in variants:
                exact[tuple(profile)].append(package)
            words = variants[0]
            if len(words) > 128:
                continue
            row = len(ids)
            ids.append(package)
            lengths.append(len(words))
            token_counts.append(len(set(words)))
            triplets = grams(words)
            gram_counts.append(len(triplets))
            for term, count in Counter(words).items():
                terms[term].append((row, count))
            for triplet in triplets:
                characters[triplet].append(row)
        assert ids == sorted(ids) and len(set(ids)) == len(ids) and len(ids) >= max(DEPTHS)
        self.ids = ids
        self.exact = exact
        self.token_counts = np.asarray(token_counts, dtype=np.float64)
        self.gram_counts = np.asarray(gram_counts, dtype=np.float64)
        n = len(ids)
        length = np.asarray(lengths, dtype=np.float64)
        normalization = 1.2 * (.25 + .75 * length / length.mean())
        self.terms = {}
        for token, postings in terms.items():
            indices, freq = np.asarray(postings, dtype=np.int32).T.copy()
            idf = log1p((n - len(postings) + .5) / (len(postings) + .5))
            self.terms[token] = (indices, idf * freq * 2.2 / (freq + normalization[indices]))
        self.characters = {triplet: np.asarray(indices, dtype=np.int32) for triplet, indices in characters.items()}
        self.rank_points = 1 / (60 + np.arange(1, n+1, dtype=np.float64))

    def retrieve(self, words):
        n = len(self.ids)
        tok = sorted(set(words))
        ch = sorted(grams(words))
        bm25, token_overlap, gram_overlap = np.zeros((3, n), dtype=np.float64)
        for term in tok:
            posting = self.terms.get(term)
            if posting is not None:
                indices, weight = posting
                bm25[indices] += weight
                token_overlap[indices] += 1
        for gram in ch:
            posting = self.characters.get(gram)
            if posting is not None:
                gram_overlap[posting] += 1
        character_dice = (2 * gram_overlap) / (len(ch) + self.gram_counts)
        token_dice = (2 * token_overlap) / (len(tok) + self.token_counts)
        bm25_order = np.argsort(-bm25, kind="stable")
        gram_order = np.argsort(-character_dice, kind="stable")
        rrf = np.empty(n, dtype=np.float64)
        rrf[bm25_order] = self.rank_points
        rrf[gram_order] += self.rank_points
        orders = (np.argsort(-rrf, kind="stable")[:DEPTHS[-1]],
                  np.argsort(-(token_dice + character_dice), kind="stable")[:DEPTHS[-1]])
        return {"exact": self.exact.get(tuple(words), []),
                **{method: [self.ids[i] for i in order] for method, order in zip(METHODS, orders, strict=True)}}


def interval_ms(samples):
    return {"p50": float(np.percentile(samples, 50)), "p95": float(np.percentile(samples, 95)), "n": len(samples)}


def rank():
    lock = verified_lock()
    receipt = preparation(lock)
    payload = projection(receipt, "blind.json.gz")
    seen, results, timing = set(), {}, []
    for bank in payload["banks"]:
        ordinal = bank["ordinal"]
        assert ordinal not in seen
        seen.add(ordinal)
        queries = [(request, tokens) for request, cutoff, tokens in payload["queries"] if cutoff == ordinal]
        assert list(bank) == ["ordinal", "profiles"] and queries
        start = perf_counter_ns()
        index = Index(bank["profiles"])
        build = (perf_counter_ns() - start) / 1e6
        measures = {}
        for width in TIMING["batch_sizes"]:
            batches = [[queries[(i * width + j) % len(queries)][1] for j in range(width)]
                       for i in range(TIMING["warmups"] + TIMING["measurements"])]
            for request_batch in batches[:TIMING["warmups"]]:
                for request in request_batch:
                    index.retrieve(request)
            measured = []
            for request_batch in batches[TIMING["warmups"]:]:
                start = perf_counter_ns()
                for request in request_batch:
                    index.retrieve(request)
                measured.append((perf_counter_ns() - start)/1e6)
            measures[str(width)] = measured
        for request, query in queries:
            assert request not in results
            results[request] = {"capture": ordinal, **index.retrieve(query)}
        timing.append({"capture_ordinal": ordinal + 1, "build_ms": build, "batches_ms": measures,
                       "raw_request_count": len(queries), "index_width": len(index.ids)})
        del index
    ranks = {"requests": results, "timing": timing}
    seal("ranks", write_new(PRIVATE / "ranks.json.gz", ranks, compressed=True))


def accepted_seal(stem, name):
    receipt = read(ROOT / (stem + "-seal.json"))
    assert receipt["lock_sha256"] == digest(LOCK)
    assert receipt["preparation_receipt_sha256"] == digest(ROOT / "preparation-receipt.json")
    assert receipt["sha256"] == digest(PRIVATE / name)
    return receipt


def witness_subset(lock, labels):
    api = roster_api()
    side_receipt = SIDECAR / "aggregate-receipt.json"
    replay_verification = REPLAY / "replay-verification.json"
    replay_material = REPLAY / "fit-development/aggregate-receipt.json"
    inputs = REPLAY / "fit-development/development-inputs.jsonl.gz"
    locked = lock["retained_private_input_pins"]
    assert digest(side_receipt) == locked["registered_scorer_receipt_sha256"] == api.SIDECAR_SHA
    assert digest(replay_verification) == locked["readback_replay_sha256"] == api.SIDECAR_REPLAY_SHA
    replay = read(replay_verification)
    assert replay["verified"] and replay["stage"] == "materialization" and replay["public_pins_sha256"] == api.PUBLIC_PIN_SHA
    sr = read(side_receipt)
    assert sr["protocol"] == "kam-ld06-debian-scorer-only-dependency-rejoin-v1"
    assert sr["registered_group_witness_sha256"] == locked["registered_role_witness_sha256"] == api.WITNESS_SHA
    assert sr["replayed_materialization_receipt_sha256"] == digest(replay_material)
    material = read(replay_material)
    assert material["registered_source_group_witness_sha256"] == api.WITNESS_SHA
    assert material["registered_source_receipt_sha256"] == lock["dependencies"][str(ARCHIVE / "main-qualification.json")]
    assert digest(inputs) == material["cohorts"][PHASE]["input_receipt_sha256"]
    canonical, count = hashlib.sha256(), 0
    with gzip.open(inputs, "rb") as source:
        for raw in source:
            canonical.update(raw)
            count += 1
    assert canonical.hexdigest() == locked["shared_canonical_jsonl_sha256"]
    assert count == locked["records"]
    pin = sr["phases"][PHASE]
    side_data = SIDECAR / "development-scorer-sidecar.jsonl.gz"
    assert digest(side_data) == pin["sidecar_sha256"] == locked["registered_development_sidecar_sha256"]
    observed, role_ids, eligible_clusters = set(), set(), set()
    witnesses, joined = set(), {}
    roster_cases = set(labels["full_roster_case_ids"])
    by_case = labels["cases"]
    with gzip.open(side_data, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            case = row["case_id"]
            assert case not in observed and case in roster_cases
            observed.add(case)
            if row["registered_role_disjoint_witness_member"]:
                roles = {row["target_group_id"], row["sham_group_id"]}
                assert len(roles) == 2 and not roles.intersection(role_ids)
                role_ids.update(roles)
                witnesses.add(case)
            if case in by_case:
                assert row["publication_block_id"] == by_case[case]["block"]
                eligible_clusters.add(row["conservative_component_id"])
                joined[case] = row
    assert observed == roster_cases and len(observed) == pin["joined_case_count"]
    assert len(witnesses) == pin["joined_role_family_disjoint_witness_count"] == 140
    assert len(role_ids) == pin["role_family_disjoint_witness_group_count"]
    assert set(joined) == set(by_case)
    assert api.component_count(joined) == len(eligible_clusters) == 1
    subset = witnesses.intersection(by_case)
    assert len(subset) == EXPECTED["witness"]
    block_ends = {}
    for case in by_case.values():
        ends = tuple(view["capture"] for view in case["pair"])
        block_ends.setdefault(case["block"], ends)
        assert block_ends[case["block"]] == ends
    chronological = sorted(block_ends, key=block_ends.get)
    gains = Counter(by_case[case]["block"] for case in subset)
    eligible_blocks = [candidate for size in range(1, len(chronological)+1)
                       for candidate in combinations(chronological, size)
                       if len({cutoff for block in candidate for cutoff in block_ends[block]}) == 2 * size]
    best = max(eligible_blocks, key=lambda blocks: (sum(gains[block] for block in blocks), len(blocks)))
    disjoint = {case for case in subset if by_case[case]["block"] in best}
    assert len(disjoint) == EXPECTED["capture_disjoint_witness"] and len(best) == 2
    return subset, disjoint, chronological, best


def score_case_set(case_ids, cases, routed, typed):
    counts, histograms = Counter(), defaultdict(Counter)
    for case in case_ids:
        label = cases[case]
        assert label["known_singleton"]
        pair = label["pair"]
        typed_correct = [typed[view["typed"]] == [view["target"]] for view in pair]
        literal_correct = [routed[view["verbatim"]]["exact"] == [view["target"]] for view in pair]
        for control, flags in (("typed", typed_correct), ("verbatim", literal_correct)):
            for slice_name, correct in zip(("early", "late", "joint"), (*flags, all(flags)), strict=True):
                counts[control, slice_name] += correct
        for wording in ("verbatim", "synthetic"):
            scores = [routed[view[wording]] for view in pair]
            assert all(result["capture"] == view["capture"] for result, view in zip(scores, pair, strict=True))
            for method in METHODS:
                positions = []
                for profile, view in zip(scores, pair, strict=True):
                    found = profile[method]
                    assert len(found) == len(set(found)) == max(DEPTHS)
                    positions.append(found.index(view["target"])+1 if view["target"] in found else max(DEPTHS)+1)
                for slice_name, position in zip(("early", "late", "joint"), (*positions, max(positions)), strict=True):
                    depth_bin = next((str(depth) for depth in DEPTHS if position <= depth), "over_128")
                    histograms[wording, method, slice_name][depth_bin] += 1
                    for depth in DEPTHS:
                        counts[wording, method, slice_name, depth] += position <= depth
    denominator = len(case_ids)
    assert denominator
    return {"pairs": denominator,
            "exact_controls": {control: {slice_name: counts[control, slice_name] for slice_name in ("early", "late", "joint")}
                               for control in ("typed", "verbatim")},
            "recall_numerators": {wording: {method: {slice_name: {str(depth): counts[wording, method, slice_name, depth]
                                             for depth in DEPTHS} for slice_name in ("early", "late", "joint")}
                                  for method in METHODS} for wording in ("verbatim", "synthetic")},
            "rank_depth_bins": {wording: {method: {slice_name: dict(histograms[wording, method, slice_name])
                                for slice_name in ("early", "late", "joint")} for method in METHODS}
                                for wording in ("verbatim", "synthetic")}}


def score(output):
    lock = verified_lock()
    prepared = preparation(lock)
    rank_seal = accepted_seal("ranks", "ranks.json.gz")
    typed_seal = accepted_seal("typed", "typed-results.json.gz")
    labels = projection(prepared, "labels.json.gz")
    by_case = labels["cases"]
    subset, disjoint, block_order, selected = witness_subset(lock, labels)
    ranked = read_gzip(PRIVATE / "ranks.json.gz")
    routed = ranked["requests"]
    typed = read_gzip(PRIVATE / "typed-results.json.gz")
    assert set(routed) == {view[kind] for row in by_case.values() for view in row["pair"] for kind in ("synthetic", "verbatim")}
    assert set(typed) == {view["typed"] for row in by_case.values() for view in row["pair"]}
    full = score_case_set(by_case, by_case, routed, typed)
    witness = score_case_set(subset, by_case, routed, typed)
    capture_disjoint = score_case_set(disjoint, by_case, routed, typed)
    block_stats = [score_case_set([case for case, row in by_case.items() if row["block"] == block], by_case, routed, typed)
                   for block in block_order]
    blocks = [
        {"publication_block_ordinal": index, "pairs": report["pairs"],
         "in_capture_disjoint_sensitivity": block in selected,
         "synthetic_joint_top_64_recovered": {method: report["recall_numerators"]["synthetic"][method]["joint"]["64"] for method in METHODS}}
        for index, (block, report) in enumerate(zip(block_order, block_stats, strict=True), 1)]
    timing = ranked["timing"]
    timings = {"build_ms": interval_ms([row["build_ms"] for row in timing]),
               "batch_ms": {str(size): interval_ms([ms for row in timing for ms in row["batches_ms"][str(size)]])
                            for size in TIMING["batch_sizes"]},
               "by_capture": [{"capture_ordinal": row["capture_ordinal"], "cold_build_ms": row["build_ms"],
                               "ranked_candidate_count": row["index_width"], "probe_query_count": row["raw_request_count"],
                               "warm_batch_ms": {size: interval_ms(samples) for size, samples in row["batches_ms"].items()}}
                              for row in timing]}
    exact_pass = all(full["exact_controls"][control]["joint"] == full["pairs"] for control in ("typed", "verbatim"))
    synthetic_n = full["recall_numerators"]["synthetic"][METHODS[0]]["joint"]["64"]
    no_other_collisions = Counter()
    for case in by_case.values():
        for view in case["pair"]:
            exact = routed[view["synthetic"]]["exact"]
            no_other_collisions["synthetic_phrase_matches_an_exact_profile"] += bool(exact)
            no_other_collisions["synthetic_phrase_matches_a_wrong_exact_profile"] += any(found != view["target"] for found in exact)
    assert exact_pass
    summary = {
        "protocol": lock["name"], "scope": "Development only. Native signed synopsis candidates; synthetic omission/reordering queries reuse native wording.",
        "lock_sha256": digest(LOCK), "script_sha256": digest(Path(__file__)),
        "rank_bytes_sha256": rank_seal["sha256"], "typed_result_bytes_sha256": typed_seal["sha256"],
        "development_readback_and_source_pins_rechecked": True, "labels_joined_after_rank_bytes_verified": True,
        "natural_evaluation_catalogs_rows_and_outcomes_opened": 0, "models_fit_or_tested": 0,
        "dependency_components": 1, "role_disjoint_witness": witness, "capture_disjoint_role_disjoint_witness": capture_disjoint,
        "all_eligible": full, "by_block": blocks, "timing": timings,
        "profile_counts": prepared["capture_profile_counts"], "synthetic_exact_registry_matches": dict(no_other_collisions),
        "absent_class_status": "unenrolled", "ambiguous_class_status": "unenrolled",
        "gates": {
            "exact_typed_and_verbatim_registry": exact_pass,
            "synthetic_primary_joint_recall_at_64_95pct": exact_pass and 100 * synthetic_n >= 95 * full["pairs"],
            "synthetic_primary_joint_recovered": synthetic_n, "synthetic_primary_joint_total": full["pairs"],
            "independent_nonliteral_shortlist_readiness": "unqualified: independently reviewed query wording or cohort unavailable",
            "learned_natural_scaling": "no-go: independent class cohorts, dependency structure and final block qualification unresolved",
        }}
    write_new(output, summary)


def fixture():
    profiles = {f"{i:064x}": [[f"x{i}", "control", "fixture", "topic"]] for i in range(130)}
    profiles[f"{0:064x}"] = [["alpha", "capital", "punctuation", "term"], ["omega", "collision"]]
    profiles[f"{1:064x}"] = [["omega", "collision"]]
    index = Index(profiles)
    result = index.retrieve(["alpha", "capital", "punctuation", "term"])
    assert result["exact"] == [f"{0:064x}"] and all(result[method][0] == f"{0:064x}" for method in METHODS)
    assert index.retrieve(["omega", "collision"])["exact"] == [f"{0:064x}", f"{1:064x}"]
    query = ["alpha", "beta", "gamma", "delta", "epsilon"]
    assert 3 <= len(transformed(query)) < len(query) and transformed(query) == transformed(query)
    assert len(index.retrieve(["missingtoken"])["exact"]) == 0


def main():
    assert __debug__
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fixture", "freeze", "prepare", "typed", "rank", "score"])
    parser.add_argument("--result", type=Path, default=ROOT / "aggregate-receipt.json")
    args = parser.parse_args()
    if args.stage == "score":
        score(args.result)
    else:
        {"fixture": fixture, "freeze": freeze, "prepare": prepare, "typed": typed_controls, "rank": rank}[args.stage]()


if __name__ == "__main__":
    main()
