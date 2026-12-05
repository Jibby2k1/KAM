"""Replay the frozen WikiFactDiff payload-veto diagnostic."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

SHA = "f570626179f1955b4e3fcbbd2bdf2eb3ecb9ef13c855d92fdeb02fbc9e0dec58"
TEST = {"P1087", "P6", "P2295", "P1346", "P2046", "P1113"}
DEV = {"P3872", "P35", "P8477", "P1128"}
KINDS = ("change", "exact", "format", "alternate")


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def typed(value):
    return ("entity", value["id"]) if value["id"] else ("literal", normalize(value["label"]))


def read_source(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("WikiFactDiff archive digest mismatch")
    columns = [
        "subject", "relation", "is_replace", "subject_is_ph_new",
        "relation_is_temp_func", "objects", "update_prompt", "generalization_prompts",
    ]
    all_rows = defaultdict(list)
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        for row in batch.to_pylist():
            if row["is_replace"] and row["relation_is_temp_func"] and not row["subject_is_ph_new"]:
                all_rows[row["subject"]["id"], row["relation"]["id"]].append(row)

    raw = defaultdict(list)
    for key, rows in sorted(all_rows.items()):
        if len(rows) != 1:
            continue
        row = rows[0]
        objects = {value["decision"]: value for value in row["objects"]}
        if len(row["objects"]) != 2 or set(objects) != {"obsolete", "new"}:
            continue
        old, new = (objects[name] for name in ("obsolete", "new"))
        if not old["label"] or not new["label"] or typed(old) == typed(new):
            continue
        if normalize(old["label"]) == normalize(new["label"]):
            continue
        prompt = row["update_prompt"] or ""
        if prompt.count("____") != 1:
            continue
        alternatives = sorted({
            p for p in row["generalization_prompts"] or ()
            if p and p.count("____") == 1 and normalize(p) != normalize(prompt)
        })
        rendered = prompt.replace("____", old["label"])
        panels = {
            "change": prompt.replace("____", new["label"]),
            "exact": rendered,
            "format": "  " + "  ".join(rendered.swapcase().split()) + " !  ",
        }
        if alternatives:
            panels["alternate"] = alternatives[0].replace("____", old["label"])
        split = "test" if key[1] in TEST else "dev" if key[1] in DEV else "train"
        raw[split].append((key, old, new, rendered, panels))

    claimed = set()
    splits = {}
    for split in ("test", "dev", "train"):
        splits[split] = [r for r in raw[split] if r[0][0] not in claimed]
        claimed.update(r[0][0] for r in splits[split])
    return splits


def features(left, right):
    def compact(text):
        return re.sub(r"\s+", "", normalize(text).rstrip("!").strip())

    tokens_left = set(re.findall(r"\w+", normalize(left)))
    tokens_right = set(re.findall(r"\w+", normalize(right)))
    a, b = compact(left), compact(right)
    char_overlap = sum((Counter(a) & Counter(b)).values())
    return [
        SequenceMatcher(None, left, right, autojunk=False).ratio(),
        SequenceMatcher(None, a, b, autojunk=False).ratio(),
        len(tokens_left & tokens_right) / max(1, len(tokens_left | tokens_right)),
        2 * char_overlap / max(1, len(a) + len(b)),
        min(len(a), len(b)) / max(1, len(a), len(b)),
    ]


def matrix(rows):
    items = [(i, kind, features(text, p)) for i, (_, _, _, text, panels) in enumerate(rows)
             for kind, p in panels.items()]
    return np.array([item[2] for item in items]), [item[:2] for item in items]


def train_model(x, y, width, seed):
    # The constant feature implements the first-layer bias.
    x = np.column_stack((x, np.ones(len(x))))
    d = x.shape[1]
    init = np.random.default_rng(seed).normal(0, 0.15, d * width + width + 1) if width else np.zeros(d)

    def evaluate(params, design, gradient=False):
        if width:
            w = params[:d * width].reshape(d, width)
            v = params[d * width:-1]
            z = design @ w
            s = expit(z)
            h = z * s
            logit = h @ v + params[-1]
        else:
            logit = design @ params
        if not gradient:
            return expit(logit)
        error = (expit(logit) - y) / len(y)
        if width:
            hidden_grad = error[:, None] * v * (s + z * s * (1 - s))
            deriv = np.r_[(design.T @ hidden_grad).ravel(), error @ h, error.sum()]
        else:
            deriv = error @ design
        penalty = 1e-4
        loss = np.mean(np.logaddexp(0, logit) - y * logit)
        return loss + penalty * (params @ params) / 2, deriv + penalty * params

    fit = minimize(evaluate, init, args=(x, True), jac=True, method="L-BFGS-B",
                   options={"maxiter": 300, "ftol": 1e-10})
    if not np.isfinite(fit.fun):
        raise ValueError(f"non-finite training loss for seed {seed}")
    return (lambda batch: evaluate(fit.x, np.column_stack((batch, np.ones(len(batch))))),
            {"seed": seed, "converged": bool(fit.success), "iterations": int(fit.nit),
             "loss": float(fit.fun), "parameters": len(fit.x)})


def cutoff(scores, kinds):
    # Walk distinct score groups in descending order, evaluating each attainable threshold.
    counts = Counter(kinds)
    best = (0.0, 2.0)
    joined = sorted(zip(scores.tolist(), kinds), reverse=True)
    hits = Counter()
    i = 0
    while i < len(joined):
        score = joined[i][0]
        while i < len(joined) and joined[i][0] == score:
            hits[joined[i][1]] += 1
            i += 1
        if hits["change"] * 100 > counts["change"]:
            break
        recall = [hits[kind] / counts[kind] for kind in KINDS[1:] if counts[kind]]
        best = max(best, (sum(recall) / len(recall), score))
    return best[1]


def latest_probability(arm, panel, candidate_merge):
    if panel == "early":
        return 0.5
    if arm == "latest":
        return 3 / 4
    groups = [["old"], ["new"]]
    if arm == "origin" or (arm in {"edit", "logistic", "silu"} and candidate_merge["change"]):
        groups = [["old", "new"]]
    if panel != "clean":
        def connects(member):
            if arm == "origin":
                return True
            if arm == "typed":
                return member == "old"
            if arm == "exact":
                return member == "old" and panel == "exact"
            if arm not in {"edit", "logistic", "silu"}:
                return False
            return candidate_merge[panel] if member == "old" else candidate_merge["new:" + panel]

        group = next((g for g in groups if all(connects(member) for member in g)), None)
        if group is None:
            groups.append(["copy"])
        else:
            group.append("copy")
    weights = {"old": 1, "new": 3, "copy": 1}
    total = 1 + sum(sum(weights[m] for m in g) / len(g) for g in groups)
    numerator = next(weights["new"] / len(g) for g in groups if "new" in g)
    return numerator / total


def bootstrap(values):
    # Resample subjects with every relation observation for that subject attached.
    groups = defaultdict(list)
    for subject, value in values:
        groups[subject].append(value)
    points = np.array([(sum(v), len(v)) for v in groups.values()])
    rng = np.random.default_rng(7231)
    effects = []
    for _ in range(200):
        resampled = points[rng.integers(0, len(points), size=(20, len(points)))]
        effects.extend(resampled[:, :, 0].sum(axis=1) / resampled[:, :, 1].sum(axis=1))
    return [float(x) for x in np.quantile(effects, [0.025, 0.975])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    splits = read_source(args.source)
    result = {"source_sha256": SHA, "splits": {}}
    for split, rows in splits.items():
        keys = [key for key, *_ in rows]
        result["splits"][split] = {
            "count": len(keys), "subjects": len({key[0] for key in keys}),
            "relations": dict(Counter(key[1] for key in keys)),
            "keys_sha256": hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest(),
            "panels": dict(Counter(k for *_, panels in rows for k in panels)),
        }
    matrices = {split: matrix(splits[split]) for split in ("train", "dev")}
    train_x, train_items = matrices["train"]
    is_duplicate = np.array([kind != "change" for _, kind in train_items])
    logistic, receipt = train_model(train_x, is_duplicate, 0, 0)
    result["fit"] = {"logistic": receipt, "silu": []}
    ensemble = []
    for seed in (13, 37, 79):
        head, receipt = train_model(train_x, is_duplicate, 8, seed)
        ensemble.append(head)
        result["fit"]["silu"].append(receipt)

    scorers = {
        "edit": lambda x: x[:, 0],
        "logistic": logistic,
        "silu": lambda x: np.mean([head(x) for head in ensemble], axis=0),
    }
    dev_x, dev_items = matrices["dev"]
    freezes = {name: cutoff(f(dev_x), [kind for _, kind in dev_items]) for name, f in scorers.items()}
    result["cutoffs"] = freezes
    result["dev_pairs"] = {}
    for name, f in scorers.items():
        pred = f(dev_x) >= freezes[name]
        result["dev_pairs"][name] = dict(Counter(k for (_, k), accept in zip(dev_items, pred) if accept))

    test = splits["test"]
    test_x, test_items = matrix(test)
    test_pair = {"typed": {(i, kind): kind != "change" for i, kind in test_items}}
    for name, f in scorers.items():
        test_pair[name] = dict(zip(test_items, (f(test_x) >= freezes[name]).tolist()))
    result["test_pairs"] = {
        name: {kind: sum(j == kind and active for (_, j), active in hits.items()) for kind in KINDS}
        for name, hits in test_pair.items()
    }
    result["test_by_relation"] = {
        relation: {
            name: {
                kind: sum(j == kind and active and test[i][0][1] == relation
                          for (i, j), active in hits.items())
                for kind in KINDS
            }
            for name, hits in test_pair.items()
        }
        for relation in sorted(TEST)
    }
    result["decisions"] = {}
    totals = result["splits"]["test"]["panels"]
    for name, hits in result["test_pairs"].items():
        result["decisions"][name] = (
            hits["change"] * 100 <= totals["change"]
            and all(hits[k] / totals[k] >= 0.8 for k in KINDS[1:] if totals[k])
        )
    same_value = defaultdict(set)
    for (subject, relation), old, new, *_ in test:
        for value in old, new:
            same_value[relation, typed(value)].add(subject)
    result["same_typed_value_distinct_subjects"] = {
        "value_types": sum(len(origins) > 1 for origins in same_value.values()),
        "distinct_origin_pairs": sum(math.comb(len(origins), 2) for origins in same_value.values()),
    }
    test_read_pairs = [(i, kind, features(panels["change"], panels[kind]))
                       for i, (*_, panels) in enumerate(test) for kind in panels if kind != "change"]
    cross_x = np.array([row[2] for row in test_read_pairs])
    cross = {name: dict(zip([(i, k) for i, k, _ in test_read_pairs], f(cross_x) >= freezes[name]))
             for name, f in scorers.items()}
    result["read"] = {}
    typed_copy_checks = []
    for arm in ("flat", "origin", "exact", "edit", "logistic", "silu", "typed", "latest"):
        losses = defaultdict(list)
        for i, ((subject, _), _, _, _, panels) in enumerate(test):
            decisions = {k: test_pair[arm][i, k] for k in panels} if arm in scorers else {}
            if arm in scorers:
                decisions.update({"new:" + k: cross[arm][i, k] for k in panels if k != "change"})
            clean = latest_probability(arm, "clean", decisions)
            for k in ("early", "clean", *(kind for kind in KINDS[1:] if kind in panels)):
                p = latest_probability(arm, k, decisions)
                if arm == "typed" and k in KINDS[1:]:
                    typed_copy_checks.append(p == clean)
                losses[k].append((subject, -math.log(p), p, -math.log(p / clean)))
        result["read"][arm] = {
            k: {"n": len(rows), "nll": float(np.mean([r[1] for r in rows])),
                "mean_probability": float(np.mean([r[2] for r in rows])),
                **({"delta_vs_clean_nll": float(np.mean([r[3] for r in rows])),
                    "delta_vs_clean_ci95": bootstrap([(r[0], r[3]) for r in rows])}
                   if k not in {"early", "clean"} else {})}
            for k, rows in losses.items()
        }
    result["typed_copy_invariance"] = all(typed_copy_checks)
    result["typed_copy_checks"] = len(typed_copy_checks)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
