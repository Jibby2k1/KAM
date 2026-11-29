#!/usr/bin/env python3
"""Report the fixed-suffix width effect on matched Flash and protected readers."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_compact_retrieve_read import CHUNKS as SHORT_CHUNKS, WIDTH as SHORT_WIDTH
from prepare_kam_compact_width import CHUNKS, DIRECTORY, PROTOCOL, SELECTION, WIDTH
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from summarize_kam_answer_abstention_fit import GROUNDED, receipts
from summarize_kam_candidate_free_deletion import metrics

READERS = ("protected", "flash")
WIDTHS = {"original_1k": SHORT_WIDTH, "padded_8k": WIDTH}


def assemble(work, seed, reader, fit, width, expected, fixture_hash, hashes):
    short = width == SHORT_WIDTH
    spans = SHORT_CHUNKS if short else CHUNKS
    records, times = [], []
    for shard, (begin, end) in enumerate(spans):
        label = "compact-retrieve-read" if short else "compact-width-padding"
        path = work / f"{label}-eval-{seed}-{GROUNDED}-{shard}-{reader}.json"
        receipt = read(path)
        hashes[path.stem] = digest(path)
        assert all(receipt[k] == v for k, v in fit.items() if k != "protocol")
        assert receipt["fit_protocol"] == fit["protocol"]
        assert (receipt["test_fixture_sha256"], receipt["shard"], receipt["width"],
                receipt["decode_cap"], receipt["batch"]) == (fixture_hash, shard, width, 24, 4)
        if short:
            assert receipt["protocol"] == "kam-native-compact-retrieve-read-v1"
            assert receipt["split_policy"] == reader
            mode = receipt["results"][SELECTION][reader]
        else:
            assert receipt["protocol"] == PROTOCOL and receipt["reader"] == reader
            mode = receipt["results"]
        assert mode["exact_future_mutation_logits"] == 513024
        assert [(r["id"], r["status"]) for r in mode["records"]] == expected[begin:end]
        assert len(mode["elapsed_seconds_by_batch"]) == (end - begin) // 4
        records.extend(mode["records"])
        times.extend(mode["elapsed_seconds_by_batch"])
    return metrics(records), times


def summarize(work):
    sources = {SHORT_WIDTH: work / "compact-retrieve-read" / "manifest.json",
               WIDTH: work / DIRECTORY / "manifest.json"}
    original, spec = (read(sources[w]) for w in WIDTHS.values())
    assert spec["protocol"] == PROTOCOL and spec["compact_reference_sha256"] == digest(sources[SHORT_WIDTH])
    assert spec["exact_extension_checks"] == 232 and spec["added_reference_tokens"] == WIDTH - SHORT_WIDTH
    docs = spec["cases"]
    assert len(docs) == len(original["cases"]) == 116
    assert [(r["id"], r["family"], r["depth"], r["terminal_missing"]) for r in docs] == [
        (r["id"], r["family"], r["depth"], r["terminal_missing"]) for r in original["cases"]]
    expected = [(r["id"], status) for r in docs for status in CLASSES]
    keys, _, hashes = receipts(work, work / "answer-abstention-fit" / "manifest.json")
    families = np.asarray([r["family"] for r in docs])
    filters = {"all": np.ones(len(docs), dtype=bool), "two_hop": np.asarray([r["depth"] == 2 for r in docs]),
               "three_hop": np.asarray([r["depth"] == 3 for r in docs]),
               "terminal_retained": np.asarray([not r["terminal_missing"] for r in docs])}
    data, latency = {}, {}
    key_metrics = ("answer_em_present", "answer_f1_present", "pair_correct", "abstain_missing",
                   "false_abstain_present", "gold_emission_missing", "tokens_present", "tokens_missing")
    for reader in READERS:
        data[reader], latency[reader] = {}, {}
        for name, width in WIDTHS.items():
            values = [assemble(work, seed, reader, keys[seed, GROUNDED], width, expected, digest(sources[width]), hashes)
                      for seed in SEEDS]
            data[reader][name] = {k: np.stack([score[k] for score, _ in values]) for k in key_metrics}
            latency[reader][name] = np.quantile([t for _, timing in values for t in timing], [.5, .95]).tolist()
    results, interaction = {}, {}
    for cohort, mask in filters.items():
        results[cohort], deltas = {}, {}
        for reader in READERS:
            a, b = ({k: v[:, mask] for k, v in scores.items()} for scores in data[reader].values())
            deltas[reader] = {k: a[k] - b[k] for k in a}
            results[cohort][reader] = {"count": int(mask.sum()),
                "metrics": {label: {k: {"mean": float(v.mean()), "by_seed": v.mean(axis=1).tolist()} for k, v in arm.items()}
                            for label, arm in zip(WIDTHS, (a, b), strict=True)},
                "one_k_minus_eight_k": {k: continuous_interval(v, families[mask]) for k, v in deltas[reader].items()}}
        interaction[cohort] = {k: continuous_interval(deltas["protected"][k] - deltas["flash"][k], families[mask])
                               for k in key_metrics}
    effect = results["all"]["protected"]["one_k_minus_eight_k"]["answer_em_present"]
    primary = (effect["mean_delta"] >= .05 and effect["paired_family_bootstrap95_given_seeds"][0] > 0
               and sum(v > 0 for v in effect["by_seed"]) >= 2)
    return {"protocol": PROTOCOL, "primary_gate": primary, "results": results, "b4_seconds_p50_p95": latency,
            "drop_protected_minus_flash": interaction, "raw_sha256": hashes,
            "manifest_sha256": {str(w): digest(path) for w, path in sources.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
