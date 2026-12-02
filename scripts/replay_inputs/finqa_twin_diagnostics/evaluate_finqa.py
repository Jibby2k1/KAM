"""Seal a blind lexical comparator, then independently grade sealed FinQA ranks."""
import argparse
from collections import Counter
import hashlib
import json
from math import fsum, log1p
import os
from pathlib import Path
import re
import stat
from time import perf_counter

import numpy as np

SOURCE = "b831f786c0a5be0c17d6e93a60bc0a9481c101beef96151e502130129702e873"
DEV_FEATURE = "22d7ce30bd6bc78d35575b6c3bc4827b44d940e3276483f747a24401cd79b959"
SEEDS = (424013, 424031, 424043, 424057, 424069)
METHODS = ("frozen_cosine", "true", "permuted", "type_calibrated", "query_blind")
RANK_ROWS = [(METHODS[0], 0)] + [(m, s) for m in METHODS[1:] for s in SEEDS]
DRAWS = 20000
BOOTSTRAP = 424091
WORD = re.compile(r"[\w]+", re.UNICODE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def private_pin(path, pin):
    meta = path.stat(follow_symlinks=False)
    require(stat.S_ISREG(meta.st_mode) and stat.S_IMODE(meta.st_mode) == 0o600
            and meta.st_uid == os.getuid() and digest(path) == pin,
            "private artifact authorization or digest differs")
    return path


def source(root):
    file = root / "source.safe.json"
    require(digest(file) == SOURCE, "development source commitment differs")
    value = json.loads(file.read_bytes())
    require(value["status"] == "complete_development_source_projection"
            and value["source_role"] == "official-development"
            and value["census"]["questions"] == 883, "source role differs")
    return value


def sealed_json(path, value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as file:
        file.write(payload)
    return digest(path)


def lexical_scores(query, passages):
    terms = sorted(set(WORD.findall(query.casefold())))
    docs = [Counter(WORD.findall(p.casefold())) for p in passages]
    frequency = Counter(t for t in terms for doc in docs if doc[t])
    weights = {t: log1p((len(docs) - frequency[t] + .5) / (frequency[t] + .5)) for t in terms}
    avg = max(1., fsum(sum(doc.values()) for doc in docs) / len(docs))
    scores = []
    for doc in docs:
        normalization = .3 + .9 * sum(doc.values()) / avg
        scores.append(fsum(weights[t] * 2.2 * doc[t] / (doc[t] + normalization) for t in terms))
    return scores


def rank_rows(scores, indptr):
    result = np.empty(scores.shape, dtype=np.int32)
    for start, stop in zip(indptr[:-1], indptr[1:], strict=True):
        result[..., start:stop] = np.argsort(-scores[..., start:stop], kind="stable", axis=-1)
    return result


def ordered_candidate_scores(rows):
    scores, indptr = [], [0]
    for ordinal, row in enumerate(rows):
        require(type(row) is dict and set(row) == {"ordinal", "question", "candidates"}
                and row["ordinal"] == ordinal and type(row["question"]) is str and row["candidates"],
                "lexical candidate row differs")
        passages = []
        for i, item in enumerate(row["candidates"]):
            require(item["ordinal"] == i and item["kind"] in ("text", "table"),
                    "lexical candidate occurrence differs")
            text = item["text"] if item["kind"] == "text" else item["author_text"]
            require(type(text) is str, "lexical candidate surface differs")
            passages.append(text)
        scores.extend(lexical_scores(row["question"], passages))
        indptr.append(len(scores))
    return np.asarray(scores, dtype=np.float64)[None, :], np.asarray(indptr, dtype=np.int64)


def lexical(args):
    t0 = perf_counter()
    receipt = source(args.projection)
    pin = receipt["artifacts"]["blind-wire.jsonl"]
    wire = private_pin(args.projection / "owner-private" / "blind-wire.jsonl", pin)
    with wire.open() as stream:
        scores, indptr = ordered_candidate_scores(map(json.loads, stream))
    require(len(indptr) == 884 and scores.shape == (1, 26834)
            and np.isfinite(scores).all(), "lexical denominator differs")
    ranks = rank_rows(scores, indptr)
    args.output.mkdir(mode=0o700)
    out = args.output / "lexical-rank.private.npz"
    with os.fdopen(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        np.savez(stream, scores=scores, candidate_indptr=indptr, ranked_ordinals=ranks)
    print(sealed_json(args.output / "lexical.safe.json", {
        "study": "e424-finqa-bm25-blind-v1",
        "source_safe_sha256": SOURCE, "blind_wire_sha256": pin,
        "rank_sha256": digest(out), "candidate_instances": int(indptr[-1]),
        "questions": len(indptr) - 1, "ranking_wall_s": perf_counter() - t0,
        "gold_opened": False, "implementation_sha256": digest(Path(__file__)),
    }))


def load_ranking(file, n_arms, precision, questions, candidates):
    with np.load(file, allow_pickle=False) as data:
        require(set(data.files) == {"scores", "candidate_indptr", "ranked_ordinals"},
                "blind rank fields differ")
        scores, indptr, ranks = (data[k] for k in ("scores", "candidate_indptr", "ranked_ordinals"))
    require(scores.shape == ranks.shape == (n_arms, candidates)
            and scores.dtype == precision and ranks.dtype == np.int32
            and indptr.dtype == np.int64 and indptr.shape == (questions + 1,)
            and indptr[0] == 0 and indptr[-1] == candidates and (np.diff(indptr) > 0).all()
            and np.isfinite(scores).all() and np.array_equal(rank_rows(scores, indptr), ranks),
            "rank, totals, numeric data or tie policy differs")
    return scores, indptr, ranks


def row_metrics(indptr, ranks, gold):
    output = {f"{metric}@{k}": np.empty((len(ranks), len(gold)), dtype=np.float64)
              for k in (3, 5) for metric in ("recall", "complete")}
    for i, targets in enumerate(gold):
        length = int(indptr[i + 1] - indptr[i])
        require(bool(targets) and max(targets) < length and min(targets) >= 0,
                "owner support ordinal differs")
        for k in (3, 5):
            hit = np.isin(ranks[:, indptr[i]:indptr[i] + min(k, length)], list(targets)).sum(axis=1)
            output[f"recall@{k}"][:, i] = hit / len(targets)
            output[f"complete@{k}"][:, i] = hit == len(targets)
    return output


def twin_metrics(scores, indptr, gold, pairs, complete):
    whole = np.empty((len(scores), len(pairs)), dtype=np.float64)
    strict_only = np.empty_like(whole)
    for j, (a, b) in enumerate(pairs):
        require(indptr[a + 1] - indptr[a] == indptr[b + 1] - indptr[b] and len(gold[a]) == len(gold[b]),
                "twin inventory shape differs")
        own, rival = sorted(gold[a] - gold[b]), sorted(gold[b] - gold[a])
        require(bool(own) and bool(rival), "twin lacks two exclusive sides")
        sa, sb = scores[:, indptr[a]:indptr[a + 1]], scores[:, indptr[b]:indptr[b + 1]]
        strict = ((sa[:, own].min(axis=1) > sa[:, rival].max(axis=1)) &
                  (sb[:, rival].min(axis=1) > sb[:, own].max(axis=1)))
        strict_only[:, j] = strict
        whole[:, j] = strict & complete[:, a].astype(bool) & complete[:, b].astype(bool)
    return {"twin_strict_exclusive": strict_only, "twin_strict_and_complete@3": whole}


class ClusterBootstrap:
    def __init__(self, components):
        _, self.index, self.size = np.unique(components, return_inverse=True, return_counts=True)
        require(len(self.size) > 1, "cluster interval needs at least two groups")
        rng = np.random.Generator(np.random.PCG64(BOOTSTRAP))
        self.counts = rng.multinomial(len(self.size), np.ones(len(self.size)) / len(self.size), size=DRAWS)
        self.denominator = self.counts @ self.size
        other = np.random.Generator(np.random.PCG64(BOOTSTRAP + 1))
        self.seed_counts = other.multinomial(len(SEEDS), np.full(len(SEEDS), 1. / len(SEEDS)), size=DRAWS)

    def interval(self, diff):
        by_group = np.stack([np.bincount(self.index, weights=x, minlength=len(self.size)) for x in diff])
        conditional = (self.counts @ by_group.mean(axis=0)) / self.denominator
        crossed = None
        if len(diff) == len(SEEDS):
            by_seed = self.counts @ by_group.T
            crossed = 100 * np.quantile((by_seed * self.seed_counts).sum(axis=1)
                                       / (len(SEEDS) * self.denominator), [.025, .975])
        return {
            "point_pp": float(100 * diff.mean()),
            "per_seed_pp": list(100 * diff.mean(axis=1)),
            "fixed_seed_report_cluster95_pp": (100 * np.quantile(conditional, [.025, .975])).tolist(),
            "crossed_report_seed_cluster95_pp": None if crossed is None else crossed.tolist(),
        }


def native_keys(projection, receipt, indptr):
    private = projection / "owner-private"
    names = ("address-only-intervention.json", "owner-group-index.jsonl")
    addresses, group_file = [private_pin(private / name, receipt["artifacts"][name]) for name in names]
    target = json.loads(addresses.read_bytes())
    with group_file.open() as stream:
        groups = list(map(json.loads, stream))
    require(len(groups) == len(target["rows"]) == len(indptr) - 1
            and target["blind_wire_sha256"] == receipt["artifacts"]["blind-wire.jsonl"],
            "owner key and frozen pool differ")
    gold, component = [], []
    for i, (a, g) in enumerate(zip(target["rows"], groups, strict=True)):
        support = a["support_ordinals"]
        require(a["ordinal"] == g["ordinal"] == i and support == sorted(set(support))
                and all(type(x) is int for x in support)
                and len(g["candidate_ids"]) == indptr[i + 1] - indptr[i]
                and type(g["component"]) is int, "owner ordinal or group geometry differs")
        gold.append(set(support))
        component.append(g["component"])
    pairs = target["structural_twin_ordinal_pairs"]
    require(len({i for pair in pairs for i in pair}) == 2 * len(pairs)
            and all(0 <= a < b < len(groups) and component[a] == component[b]
                    and groups[a]["page"] == groups[b]["page"]
                    and groups[a]["candidate_pool_sha256"] == groups[b]["candidate_pool_sha256"]
                    and groups[a]["candidate_ids"] == groups[b]["candidate_ids"] for a, b in pairs)
            and len(pairs) == receipt["census"]["native_twins"]["greedy_disjoint_pairs"],
            "frozen twin role geometry differs")
    return gold, component, pairs


def metrics_report(metrics, components):
    bootstrap = ClusterBootstrap(components)
    selectors = {m: [i for i, (name, _) in enumerate(RANK_ROWS) if name == m] for m in METHODS}
    selectors["bm25"] = [len(RANK_ROWS)]
    return {
        "scores": {
            metric: {name: {"pooled_mean": float(values[indices].mean()),
                            "row_score_sums_by_seed": values[indices].sum(axis=1).tolist(),
                            "row_means_by_seed": values[indices].mean(axis=1).tolist()}
                     for name, indices in selectors.items()}
            for metric, values in metrics.items()
        },
        "true_against_baseline": {
            metric: {name: bootstrap.interval(values[selectors["true"]] - values[indices])
                     for name, indices in selectors.items() if name != "true"}
            for metric, values in metrics.items()
        },
    }


def positive_pin(pin):
    return type(pin) is str and re.fullmatch(r"[0-9a-f]{64}", pin) is not None


def read_release(args):
    require(all(positive_pin(p) for p in (args.rank_pin, args.lexical_pin, args.selection_pin)),
            "release pins must be SHA-256 values")
    require(digest(args.selection) == args.selection_pin and digest(args.rank_receipt) == args.rank_pin
            and digest(args.lexical_receipt) == args.lexical_pin, "sealed rank or selection receipt differs")
    rank = json.loads(args.rank_receipt.read_bytes())
    lexical = json.loads(args.lexical_receipt.read_bytes())
    selection = json.loads(args.selection.read_bytes())
    require(rank["selection_sha256"] == args.selection_pin
            and rank["encoding_receipt_sha256"] == DEV_FEATURE
            and rank["token_receipt_sha256"] == "3b5c59254df59aa10134b389c454c0395318c6e25ebd049d9847beb84ec86fa2"
            and rank["blind_input_sha256"] == "5ddf9db8db8771430e999140a47faab339bf692b2b2a7922881075601c87759b"
            and rank["source_safe_sha256"] == SOURCE and rank["stage_sha256"] == selection["stage_sha256"]
            and rank["protocol_sha256"] == selection["protocol_sha256"]
            and selection["native_dev_opened"] is False
            and rank["arms"] == [{"arm": m, "seed": s} for m, s in RANK_ROWS]
            and rank["rows"] == 883 and rank["candidates"] == 26834
            and rank["native_gold_opened"] is False, "blind dense scoring commitment differs")
    require(lexical["study"] == "e424-finqa-bm25-blind-v1" and lexical["source_safe_sha256"] == SOURCE
            and lexical["questions"] == 883 and lexical["candidate_instances"] == 26834
            and lexical["gold_opened"] is False, "blind lexical scoring commitment differs")
    rich = load_ranking(private_pin(args.rank_data, rank["ranking_sha256"]), len(RANK_ROWS), np.float32, 883, 26834)
    word = load_ranking(private_pin(args.lexical_data, lexical["rank_sha256"]), 1, np.float64, 883, 26834)
    require(np.array_equal(rich[1], word[1]), "lexical and dense rank pools differ")
    return np.concatenate([rich[0], word[0]], axis=0), rich[1], np.concatenate([rich[2], word[2]], axis=0)


def grade(args):
    scores, indptr, rankings = read_release(args)
    receipt = source(args.projection)
    gold, components, twins = native_keys(args.projection, receipt, indptr)
    require(len(set(components)) == receipt["census"]["groups"]["strict_report_components"],
            "report grouping changed after scoring")
    row = row_metrics(indptr, rankings, gold)
    twins_report = twin_metrics(scores, indptr, gold, twins, row["complete@3"])
    prior = [i for i, (name, _) in enumerate(RANK_ROWS) if name == "query_blind"]
    for a, b in twins:
        require(np.array_equal(scores[prior, indptr[a]:indptr[a + 1]],
                               scores[prior, indptr[b]:indptr[b + 1]]),
                "query-blind score differed within the same candidate inventory")
    support_budget = sum(len(g) <= 3 for g in gold)
    require(len(gold) - support_budget == receipt["census"]["questions_gold_arity_exceeds_three"],
            "three-slot support budget differs")
    pooled = metrics_report(row, components)
    twin = metrics_report(twins_report, [components[a] for a, _ in twins])
    primary = pooled["true_against_baseline"]["complete@3"]["frozen_cosine"]
    gate = {
        "allocation": "fixed five fit seeds, paired report resampling",
        "baseline": "frozen_cosine",
        "metric": "complete@3",
        "plus_five_pp": primary["point_pp"] >= 5.,
        "improving_seed_count": sum(bool(x > 0.) for x in primary["per_seed_pp"]),
        "positive_cluster_lower": primary["fixed_seed_report_cluster95_pp"][0] > 0.,
    }
    gate["passes"] = gate["plus_five_pp"] and gate["improving_seed_count"] >= 4 and gate["positive_cluster_lower"]
    result = {
        "study": "e424-finqa-native-owner-support-v1",
        "fixed_dev_projection_sha256": SOURCE,
        "fixed_dev_encoder_receipt_sha256": DEV_FEATURE,
        "lexical_rank_receipt_sha256": args.lexical_pin,
        "dense_rank_receipt_sha256": args.rank_pin,
        "selection_seal_sha256": args.selection_pin,
        "evaluation_source_sha256": digest(Path(__file__)),
        "denominator": {
            "questions": len(gold), "candidates": int(indptr[-1]), "report_components": len(set(components)),
            "support_arity_count": dict(sorted(Counter(map(len, gold)).items())),
            "three_slot_reachable_questions": support_budget,
            "three_slot_oracle_complete_ceiling": support_budget / len(gold),
            "twins": len(twins), "twin_report_components": len({components[a] for a, _ in twins}),
        },
        "primary_registered_learning_gate": gate,
        "ordinary": pooled,
        "twin": twin,
        "twin_query_blind_same_full_score_replay": True,
        "training_seeds": SEEDS,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP,
        "program_answer_keys_opened": False,
        "reported_outcomes_aggregate_only": True,
    }
    print(sealed_json(args.output, result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    bm = commands.add_parser("lexical")
    bm.set_defaults(run=lexical)
    bg = commands.add_parser("grade")
    bg.set_defaults(run=grade)
    for cmd in (bm, bg):
        cmd.add_argument("--projection", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    for arg in ("rank-receipt", "rank-data", "lexical-receipt", "lexical-data", "selection"):
        bg.add_argument("--" + arg, type=Path, required=True)
    for arg in ("rank-pin", "lexical-pin", "selection-pin"):
        bg.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
