"""Score historical SciFact stance outputs with shared blind rationale ranking."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import tarfile
from time import perf_counter
import unicodedata

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = "kam-e304-scifact-standard-rationales-v1"
PROTOCOL_PIN = "a90a66e02c328d482079dee951d6e2710bf235b6ac432e6cdb0020608e6f6245"
SOURCE_PIN = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
STANCE_PIN = "be3508a46283c971b6cfe63d7623b73c582f8fa41a18164e398497b5eb0e88cf"
SUMMARY_PIN = "0002b14e9aca47153ec9e0be942cfe254953d5b21935aee758499f10f8d9232f"
PUBLISHER_REVISION = "68b98a56d93e0f9da0d2aab4e6c3294699a0f72e"
AUTHORS = {
    "verisci/evaluate/lib/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "verisci/evaluate/lib/data.py": "b413aedc068d980520e9a54870591738d9833ca6e24614742ad070b7edcc3ca5",
    "verisci/evaluate/lib/metrics.py": "ffda621f72cf3f1c557cc88be1e02fdee49b3966f5892f9f08db49f1ed29200b",
    "verisci/evaluate/pipeline.py": "6003cf8b258abaaad4934996d9ac5c4ebd4e15f1cf2ea6b133053bf7f9be1b1d",
}
SEEDS = (731201, 731211, 731221)
ARMS = ((0, "pretrained"), *(item for s in SEEDS for item in ((s, "kam"), (s, "dot"))))
LABELS = ("SUPPORT", "CONTRADICT", "NEI")
METRICS = {"abstract_label_only": (2, 0, 1), "abstract_rationalized": (3, 0, 1),
           "sentence_selection": (6, 4, 5), "sentence_label": (7, 4, 5)}
SELECTORS = ("first_three", "bm25_three")
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def digest(raw):
    return sha256(raw).hexdigest()


def read_checked(path, pin):
    raw = path.read_bytes()
    assert digest(raw) == pin, path.name
    return raw


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def new_file(path, data):
    with path.open("xb") as f:
        f.write(data)


def tokens(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


def source(path):
    read_checked(path, SOURCE_PIN)
    with tarfile.open(path, mode="r:gz") as bundle:
        data = {}
        for member in ("corpus", "claims_dev"):
            f = bundle.extractfile(f"data/{member}.jsonl")
            assert f is not None
            data[member] = f.read()
    corpus = {row["doc_id"]: row for row in map(json.loads, data["corpus"].splitlines())}
    claims = sorted(map(json.loads, data["claims_dev"].splitlines()), key=lambda row: row["id"])
    assert len(corpus) == 5183 and len({c["id"] for c in claims}) == len(claims) == 300
    return corpus, claims, data


def frozen_stance(path, summary, claims):
    history = json.loads(gzip.decompress(read_checked(path, STANCE_PIN)))
    assert set(history) == set(summary["raw_sha256"])
    assert all(digest(archive.encode()) == summary["raw_sha256"][name] for name, archive in history.items())
    manifest = json.loads(history["scifact-manifest"])
    assert manifest["publisher_sha256"] == SOURCE_PIN and manifest["corpus"] == 5183
    assert [(c["id"], digest(c["claim"].encode())) for c in claims] == [
        (c["id"], c["claim_sha256"]) for c in manifest["claims"]]
    pools = {c["id"]: c["ranking"]["rrf"][:4] for c in manifest["claims"]}
    assert all(len(set(v)) == 4 for v in pools.values())
    outputs = {}
    for index, (seed, arm) in enumerate(ARMS):
        stance = {c["id"]: {} for c in claims}
        for shard in range(3):
            packet = json.loads(history[f"scifact-reader-{index}-{shard}"])
            assert (packet["index"], packet["shard"], packet["seed"], packet["arm"]) == (index, shard, seed, arm)
            assert packet["manifest_sha256"] == summary["raw_sha256"]["scifact-manifest"]
            subset = manifest["claims"][100 * shard:100 * (shard + 1)]
            assert [(row["id"], row["doc"]) for row in packet["records"]] == [
                (c["id"], d) for c in subset for d in c["candidate_ids"]]
            for row in packet["records"]:
                cid, doc = row["id"], row["doc"]
                if doc not in pools[cid]:
                    continue
                score = np.asarray(row["canonical_logits"], dtype=np.float64)
                assert score.shape == (3, 3) and np.isfinite(score).all()
                a, b, none = score.mean(axis=0)
                if max(a, b) > none and a != b:
                    stance[cid][doc] = LABELS[int(b > a)]
        outputs[seed, arm] = stance
    return pools, outputs


def rank_sentences(corpus, queries, pools):
    start = perf_counter()
    index = {}
    frequency = Counter()
    total = n_sentences = 0
    for doc, row in corpus.items():
        sentences = tuple(Counter(tokens(s)) for s in row["abstract"])
        assert sentences
        index[doc] = tuple((s, s.total()) for s in sentences)
        frequency.update(set().union(*(set(s) for s in sentences)))
        total += sum(n for s, n in index[doc])
        n_sentences += len(sentences)
    typical = total / n_sentences
    idf = {w: math.log1p((len(corpus) - n + 0.5) / (n + 0.5)) for w, n in frequency.items()}
    prepare_s = perf_counter() - start
    ranked = {name: {} for name in SELECTORS}
    elapsed = {name: [] for name in SELECTORS}
    for cid, claim in queries.items():
        for name in SELECTORS:
            started = perf_counter()
            words = sorted(set(tokens(claim)).intersection(idf)) if name == "bm25_three" else ()
            pool_ranks = {}
            for doc in pools[cid]:
                sentences = index[doc]
                if name == "first_three":
                    order = list(range(len(sentences)))
                else:
                    scores = []
                    for bag, count in sentences:
                        damp = 1.2 * (0.25 + 0.75 * count / typical)
                        scores.append(math.fsum(idf[w] * 2.2 * bag[w] / (bag[w] + damp)
                                                for w in words if bag[w]))
                    order = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
                pool_ranks[str(doc)] = order[:3]
            elapsed[name].append(perf_counter() - started)
            ranked[name][str(cid)] = pool_ranks
    clocks = {k: dict(zip(("p50_ms", "p95_ms"), (np.quantile(v, (.5, .95)) * 1000).tolist(), strict=True))
              for k, v in elapsed.items()}
    return ranked, {"corpus_sentence_index_prepare_s": prepare_s, "selector_per_claim": clocks,
                    "unlabeled_corpus_sentences": n_sentences}


def rows_for(stance, ranked):
    return [{"id": cid, "evidence": {str(doc): {"label": label, "sentences": ranked[str(cid)][str(doc)]}
                                     for doc, label in sorted(documents.items())}}
            for cid, documents in sorted(stance.items())]


def count_one(claim, prediction):
    gold, found = claim["evidence"], prediction["evidence"]
    n_gold_sentences = sum(len(item["sentences"]) for options in gold.values() for item in options)
    counts = [len(found), len(gold), 0, 0, sum(len(o["sentences"]) for o in found.values()), n_gold_sentences, 0, 0]
    for doc, entry in found.items():
        if doc not in gold:
            continue
        wanted = gold[doc]
        sets = [set(item["sentences"]) for item in wanted]
        present = set(entry["sentences"])
        assert len(present) == len(entry["sentences"]) and len(present) <= 3
        correct_label = all(item["label"] == entry["label"] for item in wanted)
        credited = set().union(*(rationale for rationale in sets if rationale <= present))
        counts[2] += int(correct_label)
        counts[3] += int(correct_label and bool(credited))
        counts[6] += len(credited)
        counts[7] += len(credited) if correct_label else 0
    return counts


def prf(correct, found, relevant):
    return {"precision": correct / found if found else 0.0,
            "recall": correct / relevant if relevant else 0.0,
            "f1": 2 * correct / (found + relevant) if found + relevant else 0.0}


def metrics(counts):
    return {name: prf(*(int(counts[i]) for i in offsets)) for name, offsets in METRICS.items()}


def s2orc_components(claims):
    parent = list(range(len(claims)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    earlier = {}
    for i, claim in enumerate(claims):
        keys = [("claim", " ".join(tokens(claim["claim"]))),
                *( ("doc", doc) for doc in claim["cited_doc_ids"])]
        for key in keys:
            old = earlier.setdefault(key, i)
            parent[root(i)] = root(old)
    roots = [root(i) for i in range(len(claims))]
    return np.unique(roots, return_inverse=True)[1]


def paired_uncertainty(columns, components):
    n = int(components.max()) + 1
    aligned = np.zeros((2, 3, n, 3), dtype=np.int64)
    for arm_index, arm in enumerate(("kam", "dot")):
        for seed_index, seed in enumerate(SEEDS):
            for component, row in zip(components, columns[seed, arm], strict=True):
                aligned[arm_index, seed_index, component] += row[[7, 4, 5]]
    rng = np.random.default_rng(304271)
    draws = []
    for _ in range(8192):
        selected = rng.integers(0, n, n)
        fit_seeds = rng.integers(0, 3, 3)
        x = aligned[:, fit_seeds][:, :, selected, :].sum(axis=2)
        totals = x[:, :, 1] + x[:, :, 2]
        f1 = np.divide(2 * x[:, :, 0], totals, out=np.zeros_like(totals, dtype=float), where=totals != 0)
        draws.append(float((f1[0] - f1[1]).mean()))
    return {"components": n, "draws": len(draws), "seed_and_component_paired_95": np.quantile(draws, (.025, .975)).tolist()}


def check_authors(publisher):
    for name, pin in AUTHORS.items():
        read_checked(publisher / name, pin)
    sys.path.insert(0, str(publisher.resolve()))
    from verisci.evaluate.lib.data import GoldDataset, PredictedDataset
    from verisci.evaluate.lib.metrics import compute_metrics
    return GoldDataset, PredictedDataset, compute_metrics


def run(a):
    read_checked(HERE / "PROSPECTIVE_E304.md", PROTOCOL_PIN)
    Gold, Predicted, assess = check_authors(a.publisher)
    summary = json.loads(read_checked(a.summary, SUMMARY_PIN))
    docs, claims, source_bytes = source(a.source)
    pools, stance = frozen_stance(a.outcomes, summary, claims)
    queries = {c["id"]: c["claim"] for c in claims}
    rank, clock = rank_sentences(docs, queries, pools)
    rank_pin = digest(canonical(rank))
    a.work.mkdir(mode=0o700)
    new_file(a.work / "shared-ranking.sha256", (rank_pin + "\n").encode())
    for name, raw in source_bytes.items():
        new_file(a.work / f"{name}.jsonl", raw)
    original_gold = Gold(a.work / "corpus.jsonl", a.work / "claims_dev.jsonl")
    result = {"study": STUDY, "role": "previously-exposed-complete-official-development", "claims": len(claims),
              "dataset_sha256": SOURCE_PIN, "stance_archive_sha256": STANCE_PIN, "author_grader_revision": PUBLISHER_REVISION,
              "shared_rationale_ranking_sha256": rank_pin, "prep_and_rank_clocks": clock, "author_grade_max_abs_delta": 0.0,
              "source_member_sha256": {k: digest(v) for k, v in source_bytes.items()}, "by_selector": {}}
    components = s2orc_components(claims)
    comparisons = 0
    for method in SELECTORS:
        cells, array, pins = {}, {}, {}
        for seed, arm in ARMS:
            tag = f"{seed}-{arm}"
            output = rows_for(stance[seed, arm], rank[method])
            path = a.work / f"{method}-{tag}.jsonl"
            payload = b"".join(map(canonical, output))
            new_file(path, payload)
            pins[tag] = digest(payload)
            individual = np.asarray([count_one(g, p) for g, p in zip(claims, output, strict=True)])
            array[seed, arm] = individual
            totals = individual.sum(axis=0)
            ours = metrics(totals)
            theirs = assess(Predicted(original_gold, path)).to_dict()
            assert set(ours) == set(theirs)
            for row in ours:
                for field, v in ours[row].items():
                    delta = abs(theirs[row][field] - v)
                    assert delta <= 1e-12
                    result["author_grade_max_abs_delta"] = max(delta, result["author_grade_max_abs_delta"])
                    comparisons += 1
            cells[tag] = {"counts": totals.tolist(), "standard_metrics": ours}
        group = {}
        for arm in ("pretrained", "kam", "dot"):
            seeds = (0,) if arm == "pretrained" else SEEDS
            group[arm] = {name: {m: float(np.mean([cells[f"{seed}-{arm}"]["standard_metrics"][name][m] for seed in seeds]))
                                 for m in ("precision", "recall", "f1")} for name in METRICS}
            inherited = summary["matched_readers"]["rrf"]["pooled"][arm]["abstract_stance_only_f1"]
            assert math.isclose(group[arm]["abstract_label_only"]["f1"], inherited, abs_tol=1e-12)
        info = paired_uncertainty(array, components)
        info["kam_minus_dot_sentence_label_f1"] = group["kam"]["sentence_label"]["f1"] - group["dot"]["sentence_label"]["f1"]
        result["by_selector"][method] = {"seeds": cells, "architecture_seed_means": group,
                                         "predictions_sha256": pins, "paired_uncertainty": info}
    assert comparisons == 168
    result["total_official_metric_parity_checks"] = comparisons
    new_file(a.output, canonical(result))
    print(digest(a.output.read_bytes()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "outcomes", "summary", "publisher", "work", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())
