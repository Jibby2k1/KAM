"""License-pinned training metadata census for directed relation endpoint roles."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize


def letters(s):
    return "".join(c for c in normalize("NFKC", s).casefold() if c.isalnum())


def compact_tokens(tokens):
    return tuple(word for token in tokens if (word := letters(token)))


def count_subseq(sentence, mention):
    return sum(sentence[i:i + len(mention)] == mention for i in range(len(sentence) - len(mention) + 1))


@dataclass(frozen=True)
class Row:
    order: int
    widths: tuple[int, int]
    keys: frozenset[str]
    fingerprint: str
    order_key: str


def check(row, pid, offset):
    tokens = row["tokens"]
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        return "token_schema", None
    records = [row["h"], row["t"]]
    if any(len(item) != 3 or not isinstance(item[0], str) or not isinstance(item[1], str)
           or not re.fullmatch(r"Q[1-9][0-9]*", item[1]) for item in records):
        return "entity_schema", None
    if records[0][1] == records[1][1]:
        return "same_entity", None
    if any(len(item[2]) != 1 or not item[2][0] for item in records):
        return "not_one_mention", None
    spans = [item[2][0] for item in records]
    if any(any(type(t) is not int for t in span)
           or span[0] < 0 or span[-1] >= len(tokens)
           or span != list(range(span[0], span[-1] + 1)) for span in spans):
        return "noncontiguous_or_invalid", None
    if set(spans[0]) & set(spans[1]):
        return "intersecting", None
    rendered = [tokens[span[0]:span[-1] + 1] for span in spans]
    if any(not letters(item[0]) or letters(item[0]) != letters(" ".join(form))
           for item, form in zip(records, rendered, strict=True)):
        return "span_text_mismatch", None
    normalized = compact_tokens(tokens)
    words = [compact_tokens(term) for term in rendered]
    if not all(words) or any(count_subseq(normalized, word) != 1 for word in words):
        return "ambiguous_surface", None
    fp = sha256(json.dumps(normalized, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    keys = frozenset([f"entity:{item[1]}" for item in records] + [f"sentence:{fp}"])
    order_key = sha256(f"fewrel-role-source-v1|{pid}|{offset}|{fp}".encode()).hexdigest()
    return "admitted", Row(int(spans[0][0] > spans[1][0]), tuple(map(len, spans)), keys, fp, order_key)


def greedily_balance(pools, *, equal_width):
    used = set()
    accepted = {}
    all_pairs = []
    for pid, pool in pools.items():
        rows = sorted((r for r in pool if not equal_width or r.widths[0] == r.widths[1]),
                      key=lambda row: row.order_key)
        first = [row for row in rows if not row.order]
        second = [row for row in rows if row.order]
        pairs = []
        for a in first:
            if a.keys & used:
                continue
            b = next((b for b in second if not b.keys & (used | a.keys)), None)
            if b is None:
                continue
            used.update(a.keys, b.keys)
            pairs.append((a, b))
        all_pairs.extend(pairs)
        accepted[pid] = pairs
    key_sets = [row.keys for pair in all_pairs for row in pair]
    assert sum(map(len, key_sets)) == len(set().union(*key_sets))
    digests = [[a.order_key, b.order_key] for a, b in all_pairs]
    commit = sha256(json.dumps(digests, separators=(",", ":")).encode()).hexdigest()
    return accepted, commit


def canaries():
    row = {"tokens": ["Ada", "was", "born", "in", "London", "."],
           "h": ["ada", "Q1", [[0]]], "t": ["London", "Q2", [[4]]]}
    assert check(row, "P19", 1)[1].order == 0
    opposite = row | {"h": row["t"], "t": row["h"]}
    assert check(opposite, "P20", 1)[1].order == 1
    assert check(row | {"tokens": row["tokens"] + ["London"]}, "P19", 1)[0] == "ambiguous_surface"
    assert check(row | {"h": ["wrong", "Q1", [[0]]]}, "P19", 1)[0] == "span_text_mismatch"
    assert check(row | {"h": ["Ada", "Q1", [[0, 2]]]}, "P19", 1)[0] == "noncontiguous_or_invalid"
    assert check(row | {"h": ["Ada", "Q1", [[0], [1]]]}, "P19", 1)[0] == "not_one_mention"
    pool = [check(row, "P19", 1)[1], check(opposite, "P19", 2)[1]]
    assert not greedily_balance({"P19": pool}, equal_width=False)[0]["P19"]
    other = opposite | {"tokens": ["Eva", "was", "born", "in", "Paris", "."],
                        "h": ["Paris", "Q3", [[4]]], "t": ["Eva", "Q4", [[0]]]}
    pool.append(check(other, "P19", 3)[1])
    assert len(greedily_balance({"P19": pool}, equal_width=True)[0]["P19"]) == 1


def run(path, output):
    canaries()
    d = lambda name: (path / name).read_bytes()
    protocol = json.loads(d("protocol.json"))
    inputs = list(map(json.loads, d("source-members.jsonl").splitlines()))
    receipt = json.loads(d("download-receipt.json"))
    for item, captured in zip(inputs, receipt, strict=True):
        raw = d(item["name"])
        assert item["name"] == captured["name"]
        assert len(raw) == item["size"] == captured["bytes"]
        assert sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == item["sha"] == captured["git_blob"]
        assert sha256(raw).hexdigest() == captured["sha256"]
    training, metadata = json.loads(d("train_wiki.json")), json.loads(d("pid2name.json"))
    pools, statistics = {}, {}
    for relations in protocol["fixed_roles"].values():
        for key in relations:
            assert key in metadata and isinstance(metadata[key][0], str)
            rows = training.get(key, [])
            pools[key] = []
            stats = Counter()
            for j, raw in enumerate(rows):
                category, row = check(raw, key, j)
                stats[category] += 1
                if row is not None:
                    pools[key].append(row)
            balanced = Counter(r.order for r in pools[key])
            equal = Counter(r.order for r in pools[key] if r.widths[0] == r.widths[1])
            statistics[key] = {"training_rows": len(rows), "geometry": dict(stats),
                               "by_order": [balanced[0], balanced[1]], "equal_width_by_order": [equal[0], equal[1]],
                               "distinct_entity_codes": len({k for r in pools[key] for k in r.keys if k.startswith("entity:")}),
                               "distinct_sentences": len({r.fingerprint for r in pools[key]})}
    packed, main_sha = greedily_balance(pools, equal_width=False)
    size_matched, equal_sha = greedily_balance(pools, equal_width=True)
    families = {}
    for name, relations in protocol["fixed_roles"].items():
        capacity = {p: len(packed[p]) for p in relations}
        equal = {p: len(size_matched[p]) for p in relations}
        present = sum(bool(statistics[p]["training_rows"]) for p in relations)
        accepted_properties = sum(count > 0 for count in capacity.values())
        families[name] = {"present_relations": present, "relations_with_accepted_pairs": accepted_properties,
                          "balanced_pairs": sum(capacity.values()), "balanced_equal_width_pairs": sum(equal.values()),
                          "qualifies": accepted_properties >= 2 and sum(capacity.values()) >= 12,
                          "per_relation": {p: statistics[p] | {"balanced_pairs": capacity[p], "balanced_equal_width_pairs": equal[p]}
                                           for p in relations}}
    result = {"protocol_sha256": sha256(d("protocol.json")).hexdigest(),
              "size_amendment_sha256": sha256(d("protocol-source-size-amendment.json")).hexdigest(),
              "source_receipt": receipt, "source_commit": d("commit.txt").decode().strip(),
              "training_relations_total": len(training), "training_rows_total": sum(map(len, training.values())),
              "preselected_relations": len(pools), "preselected_present_relations": sum(bool(x["training_rows"]) for x in statistics.values()),
              "admitted_rows": sum(map(len, pools.values())),
              "upper_before_disjointness": sum(min(x["by_order"]) for x in statistics.values()),
              "upper_equal_width_before_disjointness": sum(min(x["equal_width_by_order"]) for x in statistics.values()),
              "accepted_joint_pairs": sum(map(len, packed.values())),
              "accepted_joint_equal_width_pairs": sum(map(len, size_matched.values())),
              "private_selection_commitments": {"primary": main_sha, "width_sensitivity": equal_sha},
              "families": families, "geometry_gate_passed": sum(f["qualifies"] for f in families.values()) >= 3,
              "official_validation_or_test_used": False, "reader_scores_computed": False}
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
