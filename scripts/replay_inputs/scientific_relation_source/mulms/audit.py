"""Count natural directed role pairs in a pinned public train member."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import unicodedata
import warnings

LOCK = "da2dbc2aefe80ba6e070d71b858f285f822f846933fc586e9e00efaf1125cdae"
METADATA_COMPATIBILITY_LOCK = "385afbe51147ae481ba14e6de7f18b29fb5032abe27aa1a9741f6092990b274d"
COLUMNS = ("doc_id", "docFileName", "data_split", "category", "sentence", "tokens",
           "beginOffset", "endOffset", "NER_labels", "relations")


def pack(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(pack(value)).hexdigest()


def canonical(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def structs(value, keys):
    if isinstance(value, list):
        for item in value:
            yield tuple(item[key] for key in keys)
    elif isinstance(value, dict):
        yield from zip(*(value[key] for key in keys), strict=True)
    else:
        raise ValueError("unexpected public annotation structure")


def align_tokens(sentence, tokens):
    spans = []
    cursor = 0
    for token in tokens:
        if not isinstance(token, str) or not token.strip():
            return None
        start = sentence.find(token, cursor)
        if start == -1 or sentence[cursor:start].strip():
            return None
        cursor = start + len(token)
        spans.append((start, cursor))
    return spans if not sentence[cursor:].strip() else None


def endpoint(text, entity_type, begin, end, indices, sentence, spans):
    try:
        begin, end = int(begin), int(end)
        first, last = indices
    except (TypeError, ValueError):
        return None, "malformed_annotation_geometry"
    if not (0 <= begin < end <= len(sentence)) or sentence[begin:end] != text:
        return None, "character_text_mismatch"
    if spans is None or not (0 <= first <= last < len(spans)):
        return None, "publisher_token_alignment_mismatch"
    if spans[first][0] != begin or spans[last][1] != end:
        return None, "not_exact_full_token_boundaries"
    return (begin, end, first, last, entity_type, canonical(text)), None


@dataclass(frozen=True)
class Candidate:
    key: str
    article: str
    category: str
    fold: str
    sentence_hash: str
    endpoint_hashes: tuple
    role_cell: tuple
    orientation: int
    family: str


def article_projection(rows, expected_folds):
    sentences = defaultdict(list)
    meta = {}
    for row in rows:
        doc = row["doc_id"]
        fold, category = row["data_split"], row["category"]
        if not doc or doc != row["docFileName"] or fold not in expected_folds:
            raise ValueError("source article identity or train-only inner fold failed")
        if meta.setdefault(doc, (fold, category)) != (fold, category):
            raise ValueError("conflicting source article fold/category")
        sentences[doc].append((row["beginOffset"], row["endOffset"], digest(canonical(row["sentence"]))))
    fingerprints = {}
    for doc, entries in sentences.items():
        offsets = {(begin, end) for begin, end, _ in entries}
        if len(entries) != len(offsets):
            raise ValueError("repeated source sentence coordinates in article")
        fingerprints[doc] = digest([entry[2] for entry in sorted(entries)])
    return fingerprints, meta


def collect(rows, families, expected_folds):
    family_for = {label: family for family, labels in families.items() for label in labels}
    docs, meta = article_projection(rows, expected_folds)
    census = Counter()
    labeled = Counter()
    for row in rows:
        sentence, tokens = row["sentence"], row["tokens"]
        by_id = {}
        duplicated = set()
        spans = align_tokens(sentence, tokens)
        for text, id_, type_, begin, end, indices in structs(
            row["NER_labels"], ("text", "id", "value", "begin", "end", "tokenIndices")
        ):
            if id_ in by_id:
                duplicated.add(id_)
            by_id[id_] = endpoint(text, type_, begin, end, indices, sentence, spans)
        exact = {}
        for gov_id, dep_id, label in structs(row["relations"], ("ne_id_gov", "ne_id_dep", "label")):
            labeled[label] += 1
            if label not in family_for:
                continue
            if (gov_id == dep_id or gov_id in duplicated or dep_id in duplicated
                    or gov_id not in by_id or dep_id not in by_id):
                census["missing_or_nonunique_endpoint_id"] += 1
                continue
            gov, gov_error = by_id[gov_id]
            dep, dep_error = by_id[dep_id]
            if gov_error or dep_error:
                census[gov_error or dep_error] += 1
                continue
            gov_before = gov[1] <= dep[0] and gov[3] < dep[2]
            dep_before = dep[1] <= gov[0] and dep[3] < gov[2]
            if not (gov_before or dep_before):
                census["endpoint_span_overlap"] += 1
                continue
            if not gov[5] or not dep[5] or gov[5] == dep[5]:
                census["empty_or_identical_normalized_endpoint_texts"] += 1
                continue
            key = (label, gov, dep)
            if key in exact:
                census["same_sentence_same_direction_duplicate"] += 1
                continue
            exact[key] = gov_before
        doc, category, fold = row["doc_id"], row["category"], row["data_split"]
        for (label, gov, dep), gov_before in exact.items():
            if (label, dep, gov) in exact:
                census["same_span_relation_has_both_directions"] += 1
                continue
            key = digest(("mulms-role-source-v1", doc, row["beginOffset"], row["endOffset"], label,
                          gov[:5], dep[:5]))
            yield Candidate(key, docs[doc], category, fold, digest(canonical(sentence)),
                            (digest(gov[5]), digest(dep[5])), (label, gov[4], dep[4]),
                            1 if gov_before else -1, family_for[label])
    yield {"excluded_primary_annotations": dict(census), "publisher_annotation_counts": dict(labeled),
           "document_count": len(docs), "unique_ordered_normalized_document_fingerprints": len(set(docs.values())),
           "documents_by_publisher_inner_folds": dict(Counter(fold for fold, _ in meta.values())),
           "documents_by_category": dict(Counter(category for _, category in meta.values()))}


def capacity_rows(rows, family_spec):
    by_label = defaultdict(list)
    for row in rows:
        by_label[row.role_cell[0]].append(row)
    result = {}
    for label in (label for labels in family_spec.values() for label in labels):
        left = [row for row in by_label[label] if row.orientation == 1]
        right = [row for row in by_label[label] if row.orientation == -1]
        left_docs = {row.article for row in left}
        right_docs = {row.article for row in right}
        cell_side = Counter((row.role_cell, row.orientation) for row in left + right)
        type_cells = {row.role_cell for row in left + right}
        count_cap = sum(min(cell_side[cell, 1], cell_side[cell, -1]) for cell in type_cells)
        cap = min(len(left_docs), len(right_docs), len(left_docs | right_docs) // 2, count_cap)
        result[label] = {"rows_governor_first": len(left), "rows_governor_second": len(right),
                         "articles_first": len(left_docs), "articles_second": len(right_docs),
                         "ordered_type_cells_with_both_native_orders": sum(
                             cell_side[cell, 1] > 0 and cell_side[cell, -1] > 0 for cell in type_cells),
                         "relaxed_document_pair_upper_bound": cap}
    return result


def validate_witness(rows, families, min_pairs, min_labels):
    def unique(items):
        items = list(items)
        return len(set(items)) == len(items)

    if not (unique(row.key for row in rows) and unique(row.article for row in rows)
            and unique(row.sentence_hash for row in rows)
            and unique(item for row in rows for item in row.endpoint_hashes)):
        raise ArithmeticError("witness violated exact source isolation")
    by_cell = Counter((row.role_cell, row.orientation) for row in rows)
    by_label = Counter(row.role_cell[0] for row in rows if row.orientation == 1)
    if any(by_cell[cell, order] != by_cell[cell, -order] for cell, order in by_cell):
        raise ArithmeticError("witness does not balance same relation and type signature")
    rows_by_cell_order = defaultdict(list)
    for row in rows:
        rows_by_cell_order[row.role_cell, row.orientation].append(row.key)
    pairs = []
    for cell in sorted({row.role_cell for row in rows}):
        pairs.extend(zip(sorted(rows_by_cell_order[cell, 1]),
                         sorted(rows_by_cell_order[cell, -1]), strict=True))
    counts = {family: {"pairs": sum(by_label[label] for label in labels),
                       "pairs_by_label": {label: by_label[label] for label in labels},
                       "labels_with_pair": sum(by_label[label] > 0 for label in labels)}
              for family, labels in families.items()}
    passed = all(item["pairs"] >= min_pairs and item["labels_with_pair"] >= min_labels
                 for item in counts.values())
    return {"gate_passed": passed, "pairs": len(pairs), "distinct_articles": len(rows),
            "pairs_by_family": counts, "selected_articles_by_category": dict(Counter(row.category for row in rows)),
            "selected_articles_by_inner_fold": dict(Counter(row.fold for row in rows)),
            "disjoint_paired_geometry_sha256": digest(pairs)}


def solve(rows, families, min_pairs, min_labels, maximize=False):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    side = {(row.role_cell, row.orientation) for row in rows}
    rows = sorted((row for row in rows if (row.role_cell, -row.orientation) in side),
                  key=lambda row: row.key)
    by_article = defaultdict(list)
    by_sentence = defaultdict(list)
    by_endpoint = defaultdict(list)
    by_cell = defaultdict(list)
    by_family = defaultdict(list)
    by_label = defaultdict(list)
    for idx, row in enumerate(rows):
        by_article[row.article].append(idx)
        by_sentence[row.sentence_hash].append(idx)
        for text_hash in row.endpoint_hashes:
            by_endpoint[text_hash].append(idx)
        by_cell[row.role_cell].append((idx, row.orientation))
        by_family[row.family].append(idx)
        by_label[row.role_cell[0]].append(idx)

    pub_labels = [label for labels in families.values() for label in labels]
    label_index = {label: len(rows) + i for i, label in enumerate(pub_labels)}
    data, row_ids, col_ids, lower, upper = [], [], [], [], []

    def constraint(terms, lo, hi):
        for idx, coefficient in terms:
            data.append(coefficient)
            row_ids.append(len(lower))
            col_ids.append(idx)
        lower.append(lo)
        upper.append(hi)

    for sets in (by_article, by_sentence, by_endpoint):
        for indices in sets.values():
            if len(indices) > 1:
                constraint(((idx, 1) for idx in indices), 0, 1)
    for terms in by_cell.values():
        constraint(terms, 0, 0)
    if not maximize:
        for family, labels in families.items():
            constraint(((idx, 1) for idx in by_family[family]), 2 * min_pairs, np.inf)
            constraint(((label_index[label], 1) for label in labels), min_labels, np.inf)
        for label, flag in label_index.items():
            terms = [(idx, 1) for idx in by_label[label]]
            constraint(terms + [(flag, -2)], 0, np.inf)
            constraint(terms + [(flag, -len(by_article))], -np.inf, 0)

    n = len(rows) + len(label_index)
    matrix = coo_matrix((data, (row_ids, col_ids)), shape=(len(lower), n)).tocsc()
    objective = np.zeros(n)
    direction = -1 if maximize else 1
    objective[:len(rows)] = direction + np.arange(len(rows)) / (len(rows) + 1) ** 2
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
        result = milp(objective, integrality=np.ones(n), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options={"time_limit": 15.0, "threads": 1, "mip_rel_gap": 0.0})
    witness = []
    if result.x is not None:
        if np.max(np.abs(result.x - np.rint(result.x))) > 1e-5:
            raise ArithmeticError("integer source assembly returned a fractional incumbent")
        witness = [row for row, selected in zip(rows, result.x[:len(rows)], strict=True) if selected > 0.5]
    checked = validate_witness(witness, families, min_pairs, min_labels)
    if result.status == 0 and not maximize and not checked["gate_passed"]:
        raise ArithmeticError("optimal source assembly violated the registered gate")
    checked["solver_status"] = int(result.status)
    checked["target"] = "maximum aggregate pairs" if maximize else "registered joint gate"
    return checked


def self_test():
    sentence = "ab cd"
    spans = align_tokens(sentence, ["ab", "cd"])
    assert endpoint("cd", "MAT", "3", "5", [1, 1], sentence, spans)[1] is None
    assert endpoint("d", "MAT", "4", "5", [1, 1], sentence, spans)[1] == "not_exact_full_token_boundaries"
    assert endpoint("d", "MAT", "3", "5", [1, 1], sentence, spans)[1] == "character_text_mismatch"
    families = {"x": ["f", "g"]}
    rows = []
    for i, label in enumerate(("f", "f", "g", "g")):
        rows.append(Candidate(str(i), f"doc-{i}", "a", "tune1", f"sent-{i}", (f"a-{i}", f"b-{i}"),
                              (label, "q", "q"), 1 if i % 2 else -1, "x"))
    assert solve(rows, families, 2, 2)["gate_passed"]
    insufficient = solve(rows[:-1], families, 2, 2)
    assert not insufficient["gate_passed"] and insufficient["solver_status"] == 2
    rows[3] = Candidate("3", "doc-2", "a", "tune1", "sent-3", ("a-3", "b-3"), ("g", "q", "q"), 1, "x")
    assert not solve(rows, families, 2, 2)["gate_passed"]


def run(path):
    import pyarrow
    import pyarrow.parquet as parquet
    import scipy

    protocol_raw = Path(__file__).with_name("protocol.json").read_bytes()
    if hashlib.sha256(protocol_raw).hexdigest() != LOCK:
        raise ValueError("source protocol hash mismatch")
    config = json.loads(protocol_raw)
    source = config["source"]
    if path.name != Path(source["parquet"]).name or path.stat().st_size != source["member_bytes"]:
        raise ValueError("input is outside the exact train file boundary")
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["member_sha256"]:
        raise ValueError("input is outside the exact train digest boundary")
    table = parquet.read_table(path, columns=list(COLUMNS), use_threads=False)
    if table.num_rows != source["card_training_rows"]:
        raise ValueError("publisher split row count mismatch")
    families = config["primary_families"]
    compatibility_raw = Path(__file__).with_name("metadata-compatibility.json").read_bytes()
    if hashlib.sha256(compatibility_raw).hexdigest() != METADATA_COMPATIBILITY_LOCK:
        raise ValueError("training fold metadata compatibility hash mismatch")
    compatibility = json.loads(compatibility_raw)
    train_roles = compatibility["verified_training_fold_aliases"]
    if set(train_roles) != set(source["inner_training_roles"]):
        raise ValueError("training fold metadata compatibility changed registered roster")
    rows = list(collect(table.to_pylist(), families, train_roles.values()))
    aggregate = rows.pop()
    recognized = {label for labels in families.values() for label in labels} | set(config["excluded_relation_types"])
    if set(aggregate["publisher_annotation_counts"]) - recognized:
        raise ValueError("an unlabeled source relation appeared outside predeclared inventory")
    primary_total = sum(count for label, count in aggregate["publisher_annotation_counts"].items()
                        if label not in config["excluded_relation_types"])
    if primary_total != len(rows) + sum(aggregate["excluded_primary_annotations"].values()):
        raise ArithmeticError("primary annotation exclusions do not reconcile")
    same_type_rows = [row for row in rows if row.role_cell[1] == row.role_cell[2]]
    min_pairs = config["capacity_gate"]["min_opposite_order_pairs_per_family"]
    min_labels = config["capacity_gate"]["min_labels_per_family_with_a_pair"]
    aggregate.update({"protocol": config["protocol"], "protocol_sha256": LOCK,
                      "source_training_only": source, "sentences": table.num_rows,
                      "train_fold_compatibility_sha256": METADATA_COMPATIBILITY_LOCK,
                      "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "pyarrow_version": pyarrow.__version__, "scipy_version": scipy.__version__,
                      "all_type_candidates": len(rows), "same_type_candidates": len(same_type_rows),
                      "all_type_label_capacity": capacity_rows(rows, families),
                      "same_type_label_capacity": capacity_rows(same_type_rows, families),
                      "all_type_registered_joint": solve(rows, families, min_pairs, min_labels),
                      "same_type_registered_joint": solve(same_type_rows, families, min_pairs, min_labels),
                      "same_type_aggregate_maximum": solve(same_type_rows, families, min_pairs, min_labels, maximize=True)})
    return aggregate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Generated span, balance, and cross-source isolation fixture passed")
    else:
        if args.train is None or args.out is None:
            parser.error("exact author train input and aggregate output required")
        result = run(args.train)
        with args.out.open("x") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
