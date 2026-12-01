#!/usr/bin/env python3
"""Sealed, development-only lexical lookup on authenticated alternate body wording."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import inspect
import json
import os
from pathlib import Path
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "restricted"
E040 = ROOT.parent / "debian_development_lexical_scout"
SOURCE = ROOT.parent / "debian_translation_en_feasibility"
LOCK = ROOT / "run-lock.json"
N = 163
PINNED = {
    "e040/scout.py": "02b3e9ee35b7ebd38ad25a325cdb69a71f777d015af31dc457dfbdcc58ce8815",
    "e040/run-lock.json": "8d45a5be4dfc629502f3be5561177f58ccf7a91ba63bccce86e12cb31b3be955",
    "e040/preparation-receipt.json": "e5bd89be2dceb1af82bd1099ab3f2a540029ad197aae10e9beca9d0e0503eb96",
    "e040/ranks-seal.json": "20927e5965525ccdf61ce5bc97f41aaa847f9f5144c88a49ca1c132bd1843d9f",
    "e040/typed-seal.json": "c76c17831fd6f543aa885c8733939af0a55e4bc0ffd122afe5f188296f1751f2",
    "e040/aggregate-receipt.json": "7b46292e81d06c5358939ec055cb7f626b7d347603b3ebaaa9cce708a277fd80",
    "source/probe.py": "bbfb90bc0556933042fec005e1b52b76b7f9a14498ef0363168f7dda7d651262",
    "source/run-lock.json": "60f0bc5ac9256fc1fdf056e528d108520d2d5a3c1f6e2478e6868c04c845f5fd",
    "source/acquisition-receipt.json": "72dab15c3eeb2b059821e37f0aff32b3b1c47b3b305eaca2aed78388cb1aec7d",
    "source/source-aggregate.json": "5dfe5684c4dc53e59a210133609e40cabf1645c5ad986a2abc7a9a15b07f688d",
}


def apis():
    locations = {"e040": E040, "source": SOURCE}
    for label, expected in PINNED.items():
        base, name = label.split("/", 1)
        path = locations[base] / name
        assert sha256(path.read_bytes()).hexdigest() == expected
    modules = []
    for name, path in (("lexical_e040", E040 / "scout.py"), ("translation_source", SOURCE / "probe.py")):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


def freeze(lexical):
    assert not LOCK.exists() and not PRIVATE.exists()
    timing = {"warmups": 3, "measurements": 8, "widths": [1, 64], "form": "published body queries only, same two methods and depth 128"}
    whole = lexical.read(E040 / "run-lock.json")
    source = lexical.read(SOURCE / "source-aggregate.json")
    assert source["source_join_counts"]["one_published_alternate_qualified"] == N
    contract = {
        "protocol": "kam-ld06-debian-development-body-lexical-extension-v1",
        "scope": "First signed development block only. Exactly 163 source-qualified naturally authored alternate body queries at both dates.",
        "dependencies": PINNED,
        "script_sha256": lexical.digest(Path(__file__)), "body_query_count": N, "cutoff_ordinals": [0, 1],
        "method": whole["ranking"], "depths": whole["k"], "timing": timing,
        "profile_contract": "Original E040 opaque IDs, synopsis-only normalized candidate profiles and ordinal cutoffs, using original E040 lexical Index and stable opaque-ID tie order. Signed body text is available only in the query stream.",
        "case_enrollment": "Exact original source qualifier with a callback at each admitted body cue; compare source-only aggregate byte for byte before deriving queries. The same selected body wording supplies both dates.",
        "comparison": "Both-date recovery at 16/32/64/128 for each of the two frozen lexical methods. Paired synthetic results on the same 163 plus aggregate first-block synthetic matched conventions. Rerun exact verbatim and record typed parity from independently sealed E040.",
        "custody": "Separate blind queries/banks and restricted labels. Scorer opens case labels and E040 ranked values only after verifying new rank bytes.",
        "interpretation": "Descriptive one-block data, ascertainment by source-only filter. Wording shares source authorship and remains unadjudicated. No model learning, evaluation catalog, or new acquisition.",
        "n_labels_possible": 2 * N,
    }
    lexical.write_new(LOCK, contract)


def qualified_body_tokens(lexical, source):
    observed, recreated = {}, {}
    def on_alternate(case, words):
        assert case not in observed
        observed[case] = words
    def write_to_memory(path, data):
        assert path.name == "source-aggregate.json" and not recreated
        recreated.update(data)
    program = inspect.getsource(source.qualify)
    anchor = "            lengths.append(len(alternate))\n"
    assert program.count(anchor) == 1
    program = program.replace(anchor, anchor + "            on_alternate(case, alternate)\n")
    context = dict(vars(source), on_alternate=on_alternate, write=write_to_memory)
    exec(compile(program, "source-qualifier-with-observer", "exec"), context)
    context["qualify"]()
    assert len(observed) == N
    assert json.dumps(recreated, sort_keys=True, indent=2).encode() + b"\n" == (SOURCE / "source-aggregate.json").read_bytes()
    return observed


def check_lock(lexical):
    lock = lexical.read(LOCK)
    assert lock["script_sha256"] == lexical.digest(Path(__file__))
    assert lock["dependencies"] == PINNED
    return lock


def prepare(lexical, source):
    lock = check_lock(lexical)
    old_lock = lexical.verified_lock()
    prepared = lexical.preparation(old_lock)
    alternates = qualified_body_tokens(lexical, source)
    old_payload = lexical.projection(prepared, "blind.json.gz")
    labels = lexical.projection(prepared, "labels.json.gz")["cases"]
    original_queries = {request: (capture, words) for request, capture, words in old_payload["queries"]}
    banks = [bank for bank in old_payload["banks"] if bank["ordinal"] in lock["cutoff_ordinals"]]
    first_block = {case for case, row in labels.items() if [view["capture"] for view in row["pair"]] == lock["cutoff_ordinals"]}
    assert len(first_block) == 168 and set(alternates) <= first_block
    blind_queries, paired_labels = {}, {}
    for case, body in alternates.items():
        old = labels[case]
        single = {"block": old["block"], "known_singleton": old["known_singleton"], "pair": []}
        for view in old["pair"]:
            control, capture = view["verbatim"], view["capture"]
            original_capture, words = original_queries[control]
            assert original_capture == capture and tuple(words) != tuple(body)
            request = sha256(("published-body-v1:" + control).encode("ascii")).hexdigest()
            assert request not in blind_queries and control not in blind_queries
            blind_queries[request] = [capture, body]
            blind_queries[control] = [capture, words]
            single["pair"].append(dict(view, body=request))
        paired_labels[case] = single
    assert len(blind_queries) == N * 4
    assert len(banks) == 2 and [bank["ordinal"] for bank in banks] == lock["cutoff_ordinals"]
    PRIVATE.mkdir(mode=0o700)
    projections = {
        "banks.json.gz": banks,
        "blind-queries.json.gz": blind_queries,
        "paired-labels.json.gz": paired_labels,
    }
    pins = {name: lexical.write_new(PRIVATE / name, data, compressed=True) for name, data in projections.items()}
    lexical.write_new(ROOT / "preparation-receipt.json", {
        "lock_sha256": lexical.digest(LOCK), "private_projection_sha256": pins,
        "source_qualification_aggregate_reproduced_byte_exact": True,
        "e040_bank_projection_sha256": sha256(lexical.packed(banks)).hexdigest(),
        "body_qualified_case_count": len(paired_labels), "original_first_block_eligible": len(first_block),
    })


def preparation(lexical):
    receipt = lexical.read(ROOT / "preparation-receipt.json")
    assert receipt["lock_sha256"] == lexical.digest(LOCK)
    return receipt


def projection(lexical, receipt, name):
    path = PRIVATE / name
    assert lexical.digest(path) == receipt["private_projection_sha256"][name]
    return lexical.read_gzip(path)


def rank(lexical):
    lock = check_lock(lexical)
    lexical.verified_lock()
    prep = preparation(lexical)
    banks = projection(lexical, prep, "banks.json.gz")
    inputs = projection(lexical, prep, "blind-queries.json.gz")
    assert sha256(lexical.packed(banks)).hexdigest() == prep["e040_bank_projection_sha256"]
    results, timing = {}, []
    for bank in banks:
        ordinal = bank["ordinal"]
        queries = [(request, words) for request, (capture, words) in inputs.items() if capture == ordinal]
        assert len(queries) == 2 * N
        begin = perf_counter_ns()
        index = lexical.Index(bank["profiles"])
        build_ms = (perf_counter_ns() - begin) / 1e6
        # Exact-lookup exclusion is inferred from the blind bank. The scorer still checks this had
        # selected only the published-body lane before accepting this timing population.
        timing_queries = [(request, words) for request, words in queries if tuple(words) not in index.exact]
        assert len(timing_queries) == N
        waits = lock["timing"]
        warm_ms = {}
        for width in waits["widths"]:
            samples = []
            for i in range(waits["warmups"] + waits["measurements"]):
                batch = [timing_queries[(i * width + offset) % N][1] for offset in range(width)]
                begin = perf_counter_ns()
                for words in batch:
                    index.retrieve(words)
                if i >= waits["warmups"]:
                    samples.append((perf_counter_ns() - begin) / 1e6)
            warm_ms[str(width)] = samples
        for request, words in queries:
            assert request not in results
            results[request] = {"capture": ordinal, **index.retrieve(words)}
        timing.append({"capture_ordinal": ordinal + 1, "index_build_ms": build_ms,
                       "index_width": len(index.ids), "batches_ms": warm_ms,
                       "timed_requests_sha256": sha256(lexical.packed(sorted(request for request, _ in timing_queries))).hexdigest()})
        del index
    rank_file = PRIVATE / "ranks.json.gz"
    digest = lexical.write_new(rank_file, {"results": results, "timing": timing}, compressed=True)
    lexical.write_new(ROOT / "rank-seal.json", {"lock_sha256": lexical.digest(LOCK),
                      "preparation_sha256": lexical.digest(ROOT / "preparation-receipt.json"),
                      "rank_bytes_sha256": digest})


def hit_pair(view_pair, kind, lane, method, depth):
    return all(view["target"] in lane[view[kind]][method][:depth] for view in view_pair)


def score(lexical, output):
    lock = check_lock(lexical)
    prep = preparation(lexical)
    seal = lexical.read(ROOT / "rank-seal.json")
    assert seal["lock_sha256"] == lexical.digest(LOCK)
    assert seal["preparation_sha256"] == lexical.digest(ROOT / "preparation-receipt.json")
    fresh = PRIVATE / "ranks.json.gz"
    assert seal["rank_bytes_sha256"] == lexical.digest(fresh)
    new = lexical.read_gzip(fresh)
    labels = projection(lexical, prep, "paired-labels.json.gz")
    lexical.accepted_seal("ranks", "ranks.json.gz")
    lexical.accepted_seal("typed", "typed-results.json.gz")
    old = lexical.read_gzip(E040 / "restricted/ranks.json.gz")["requests"]
    typed = lexical.read_gzip(E040 / "restricted/typed-results.json.gz")
    assert len(labels) == N
    current = new["results"]
    assert set(current) == {view[kind] for row in labels.values() for view in row["pair"] for kind in ("verbatim", "body")}
    assert all(current[view["verbatim"]] == old[view["verbatim"]] for row in labels.values() for view in row["pair"])
    assert all(not current[view["body"]]["exact"] for row in labels.values() for view in row["pair"])
    for entry in new["timing"]:
        taken = sorted(view["body"] for row in labels.values() for view in row["pair"]
                       if view["capture"] + 1 == entry["capture_ordinal"])
        assert len(taken) == N and sha256(lexical.packed(taken)).hexdigest() == entry["timed_requests_sha256"]
    old_counts = lexical.score_case_set(labels, labels, old, typed)
    body_labels = {case: dict(row, pair=[dict(view, synthetic=view["body"]) for view in row["pair"]])
                   for case, row in labels.items()}
    body_counts = lexical.score_case_set(body_labels, body_labels, current, typed)
    assert old_counts["exact_controls"] == body_counts["exact_controls"]
    assert all(value == N for counts in body_counts["exact_controls"].values() for value in counts.values())
    discordant = {}
    for method in lexical.METHODS:
        by_depth = {}
        for depth in lexical.DEPTHS:
            direction = Counter()
            for row in labels.values():
                flags = (hit_pair(row["pair"], "body", current, method, depth),
                         hit_pair(row["pair"], "synthetic", old, method, depth))
                direction[flags] += 1
            assert sum(direction.values()) == N
            by_depth[str(depth)] = {"both": direction[True, True], "body_only": direction[True, False],
                                    "synthetic_only": direction[False, True], "neither": direction[False, False]}
        discordant[method] = by_depth
    previous_block = lexical.read(E040 / "aggregate-receipt.json")["by_block"][0]
    assert previous_block["publication_block_ordinal"] == 1 and previous_block["pairs"] == 168
    timing = new["timing"]
    batch_stats = {width: lexical.interval_ms([ms for row in timing for ms in row["batches_ms"][width]]) for width in ("1", "64")}
    report = {
        "protocol": lock["protocol"], "lock_sha256": lexical.digest(LOCK), "build_sha256": lexical.digest(Path(__file__)),
        "sealed_new_rank_sha256": seal["rank_bytes_sha256"], "development_block_ordinal": 1, "paired_cases": N,
        "body_wording": "Naturally authored alternate from the signed Description-en body. Shared source and no independent adjudication.",
        "frozen_profile_and_lexical_methods_unchanged": True,
        "exact_registry_counts": body_counts["exact_controls"], "body_exact_registry_matches": 0,
        "verbatim_request_rank_records_reproduced_exactly": 2 * N,
        "body_only_query_recall": body_counts["recall_numerators"]["synthetic"],
        "old_synthetic_recall_on_same_cases": old_counts["recall_numerators"]["synthetic"],
        "full_original_block_synthetic_top64": previous_block["synthetic_joint_top_64_recovered"],
        "body_against_synthetic_joint_discordance": discordant,
        "warm_body_only_ms": batch_stats,
        "bank_construction_and_timing_by_capture": [{"capture_ordinal": row["capture_ordinal"],
            "bank_construction_ms": row["index_build_ms"], "candidates": row["index_width"],
            "warmed_body_batch_ms": {lane: lexical.interval_ms(ms) for lane, ms in row["batches_ms"].items()}}
            for row in timing],
        "all_counts_descriptive_for_one_block": True,
        "unknown_or_ambiguous_enrolled": False, "new_objects_acquired": 0, "semantic_encoders_fit": 0,
        "models_fit_or_evaluated": 0, "natural_evaluation_catalogs_rows_or_outcomes_opened": 0,
    }
    lexical.write_new(output, report)


def main():
    assert __debug__
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "prepare", "rank", "score"))
    parser.add_argument("--result", type=Path, default=ROOT / "aggregate-receipt.json")
    args = parser.parse_args()
    lexical, source = apis()
    if args.stage == "freeze":
        freeze(lexical)
    elif args.stage == "prepare":
        prepare(lexical, source)
    elif args.stage == "rank":
        rank(lexical)
    else:
        score(lexical, args.result)


if __name__ == "__main__":
    main()
