"""E666 owner-local source-only matched-observation census."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
import json
import os
from pathlib import Path
import stat
import sys
import unicodedata


ROOT = Path(__file__).resolve().parent
PARENT = ROOT / "parents" / "e658-v2"
sys.path.insert(0, str(PARENT))
import qualify_e658 as g


TRAIN = "official-train"
DEV = "official-development-reserved"
TEST = "official-test"
ORIGINAL_ROLES = {TRAIN: "train", DEV: "dev", TEST: "test"}
STAGE_MANIFEST = "E666_STAGE.sha256"
STAGE_FILES = {"SOURCE_LOCK_E666.json", "PROSPECTIVE_E666.md", "census_e666.py",
               "fixture_e666.py", "fixture.safe.json", "README.md"}
HISTORY_SPACES = {"table-id", "file-literal", "file-normalized", "source-origin",
                  "complete-bank-literal", "complete-bank-normalized", "complete-layout-content",
                  "type-role-merge-geometry", "question-id", "question-normalized"}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def key_hash(namespace, value):
    return g.sha256(namespace.encode("ascii") + b"\0" + compact(value))


def normalized(string):
    return " ".join(unicodedata.normalize("NFKC", string).casefold().split())


def normalize_bank(value):
    if type(value) is str:
        return " ".join(unicodedata.normalize("NFC", value).split())
    return value


def require_source_string(value):
    g.require(g.present_string(value) and normalized(value), "publisher-exact-source-string")


def stage(pin):
    raw = g.checked_bytes(ROOT / STAGE_MANIFEST, 8192)
    g.require(g.hash_pin(pin) and g.sha256(raw) == pin, "e666-stage-pin")
    try:
        pairs = [line.split("  ") for line in raw.decode("ascii").splitlines()]
        manifest = g.distinct_dict((name, digest) for digest, name in pairs)
    except ValueError:
        raise g.ScopeStop("e666-stage-manifest-shape") from None
    g.require(manifest.keys() == STAGE_FILES, "e666-stage-members")
    for name, digest in manifest.items():
        g.require(g.hash_pin(digest) and g.sha256(g.checked_bytes(ROOT / name, 262144)) == digest,
                  "e666-stage-member-pin")
    lock = g.decode(g.checked_bytes(ROOT / "SOURCE_LOCK_E666.json", 8192))
    return lock, g.verify_stage(PARENT, lock["e658_stage_sha256"])


def check_dir(path):
    try:
        info = path.lstat()
    except OSError:
        raise g.ScopeStop("owner-source-directory-unavailable") from None
    g.require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
              and info.st_uid == os.getuid(), "owner-source-directory-custody")


def check_object(path, oak, sha):
    payload = g.checked_bytes(path, oak["bytes"], private=True)
    g.require(len(payload) == oak["bytes"] and g.git_blob_sha1(payload) == oak["git_blob_sha1"]
              and g.sha256(payload) == sha, "e666-publisher-native-byte-pin")
    return payload


def load_acquired(directory, pin, lock):
    check_dir(directory)
    raw = g.checked_bytes(directory / "source-manifest.json", 8192, private=True)
    g.require(g.hash_pin(pin) and g.sha256(raw) == pin, "e666-native-capture-manifest-pin")
    received = g.decode(raw)
    fixed = {"study": lock["study"], "scope": "original-train-and-test-source-census",
             "publisher_commit": lock["publisher_commit"], "c_uda_computational_use_confirmed": True}
    g.require(type(received) is dict and received.keys() == {*fixed, "objects"}
              and all(received[k] == v for k, v in fixed.items())
              and received["c_uda_computational_use_confirmed"] is True, "e666-capture-scope")
    expected = {name: obj for name, obj in lock["published_objects"].items() if obj["new_capture"]}
    objects = received["objects"]
    g.require(type(objects) is dict and objects.keys() == expected.keys(), "e666-exact-new-object-set")
    for name, spec in expected.items():
        observed = objects[name]
        g.require(type(observed) is dict and observed.keys() == {"url", "bytes", "git_blob_sha1", "sha256"}
                  and type(observed["bytes"]) is int and observed["bytes"] == spec["bytes"]
                  and observed["git_blob_sha1"] == spec["git_blob_sha1"]
                  and observed["url"] == lock["publisher_raw_base"] + name
                  and g.hash_pin(observed["sha256"]), "e666-new-object-publisher-metadata")
    return {name: check_object(directory / name, spec, objects[name]["sha256"])
            for name, spec in expected.items()}


def load_inherited(dev, train, lock, parent):
    census = g.checked_bytes(dev / "dev-census-v2" / "census.safe.json", 16384, private=True)
    g.require(g.sha256(census) == lock["e658_development_census_sha256"], "e666-reserved-e658-census-pin")
    bodies, observed = g.verified_capture(dev, lock["e658_owner_dev_manifest_sha256"], parent)
    for name in (g.QUESTIONS, g.TABLES):
        g.require(observed[name] == lock["published_objects"][name]["sha256"],
                  "e666-reserved-e658-native-pin")
    check_dir(train)
    closed = g.checked_bytes(train / "geometry-v1" / "geometry.safe.json", 16384, private=True)
    g.require(g.sha256(closed) == lock["e660_stop_sha256"], "e666-e660-stop-pin")
    obj = lock["published_objects"]["train_tables.json"]
    bodies["train_tables.json"] = check_object(train / "train_tables.json", obj, obj["sha256"])
    return bodies


def history_from(raw, slug):
    item = g.decode(raw)
    g.require(type(item) is dict and item.keys() == {
        "study", "scope", "all_known_comparable_cases_addressed", "audited_scopes",
        "known_keys", "attested_origin_links",
    } and item["study"] == slug and item["scope"] == "owner-exact-key-history"
        and item["all_known_comparable_cases_addressed"] is True,
        "e666-owner-history-scope")
    scope = item["audited_scopes"]
    g.require(type(scope) is list and {"e658-dev", "e660-train-geometry", "e665-dev"} <= set(scope)
              and all(g.present_string(k) for k in scope) and len(scope) == len(set(scope)),
              "e666-owner-history-audit-coverage")
    keys = set()
    for record in item["known_keys"]:
        g.require(type(record) is list and len(record) == 2 and record[0] in HISTORY_SPACES
                  and g.hash_pin(record[1]), "e666-owner-history-key-shape")
        keys.add(tuple(record))
    g.require(len(keys) == len(item["known_keys"]), "e666-owner-history-key-duplicate")
    links = defaultdict(set)
    for record in item["attested_origin_links"]:
        g.require(type(record) is list and len(record) == 3 and record[0] in ORIGINAL_ROLES,
                  "e666-attested-origin-link-shape")
        role, source_table_id, origin = record
        require_source_string(source_table_id)
        require_source_string(origin)
        links[(role, source_table_id)].add(origin)
    return keys, links, len(scope)


def table_provenance(row, types):
    g.require(g.present_string(row["table_id"]), "e666-source-table-id")
    require_source_string(row["file_name"])
    clean = {**row, **dict.fromkeys(g.ROLES, [])}
    table = g.parse_table(clean, types)
    ordinal = {idx: i for i, idx in enumerate(table.cells)}
    physical = tuple(tuple(ordinal[v] for v in slots) for slots in table.original_grid)
    values = [row["chinese_cell_value_list"][idx] for idx in table.cells]
    for value in values:
        if type(value) is str:
            try:
                value.encode("utf-8")
            except UnicodeError:
                raise g.ScopeStop("unsupported-native-cell-scalar") from None
    memberships = defaultdict(set)
    anomalies = Counter()
    for role in g.ROLES:
        lane = row[role]
        g.require(type(lane) is list, "e666-publisher-role-list-schema")
        for idx in lane:
            if type(idx) is not int or idx not in table.cells:
                anomalies["unresolved_role_id"] += 1
                continue
            anomalies["idempotent_within_role_repeats"] += role in memberships[idx]
            memberships[idx].add(role)
    anomalies["multi_role_cells"] = sum(len(tags) > 1 for tags in memberships.values())
    bad = bool(anomalies["unresolved_role_id"] or anomalies["multi_role_cells"])
    role_sets = tuple(tuple(tuple(sorted(memberships[v])) for v in slots)
                      for slots in table.original_grid)
    coarse = (table.kind, role_sets)
    links = {
        ("table-id", key_hash("table-id", row["table_id"])),
        ("file-literal", key_hash("file-literal", row["file_name"])),
        ("file-normalized", key_hash("file-normalized", normalized(row["file_name"]))),
        ("complete-bank-literal", key_hash("complete-bank-literal", values)),
        ("complete-bank-normalized", key_hash("complete-bank-normalized",
                                              [normalize_bank(v) for v in values])),
        ("complete-layout-content", key_hash("complete-layout-content", [physical, values])),
        ("type-role-merge-geometry", key_hash("type-role-merge-geometry", [coarse, physical])),
    }
    return (None if bad else g.parse_table(row, types)), bad, anomalies, links, (
        table.kind, physical), key_hash("coarse-position-roles", coarse)


def source_graph_inputs(bodies, lock, history_links):
    tables = {}
    keys = defaultdict(set)
    question_data = defaultdict(list)
    shape_nodes = defaultdict(set)
    unresolved_shape = set()
    invalid = set()
    anomalies = {role: Counter() for role in ORIGINAL_ROLES}
    coarse_sets = defaultdict(set)
    for role, prefix in ORIGINAL_ROLES.items():
        types = lock["published_table_type_counts"][role]
        tfile = prefix + "_tables.json"
        qfile = prefix + "_questions.json"
        table_rows, _ = g.author_records(g.decode(bodies[tfile]), "table_id", g.TABLE_FIELDS,
                                         lock["published_objects"][tfile]["rows"])
        questions, _ = g.author_records(g.decode(bodies[qfile]), "question_id", g.QUESTION_FIELDS,
                                        lock["published_objects"][qfile]["rows"])
        g.require(Counter(row["table_type"] for row in table_rows.values()) == types,
                  "e666-published-table-type-marginals")
        numbers = anomalies[role]
        for idx, row in table_rows.items():
            node = (role, idx)
            table, bad, defects, seen, shape, coarse = table_provenance(row, types)
            tables[node] = table
            shape_nodes[shape].add(node)
            coarse_sets[role].add(coarse)
            keys[node].update(seen)
            keys[node].update(("source-origin", key_hash("source-origin", value))
                              for value in history_links.get(node, ()))
            numbers.update(defects)
            if bad:
                invalid.add(node)
                numbers["tables_with_unusable_role_annotations"] += 1
            if defects["unresolved_role_id"]:
                unresolved_shape.add(shape)
        for ordinal, (query_id, row) in enumerate(questions.items()):
            idx = row["table_id"]
            g.require(type(idx) is str and idx in table_rows
                      and row["file_name"] == table_rows[idx]["file_name"], "e666-native-table-question-join")
            q = row["chinese_question"]
            require_source_string(q)
            kind = row["question_type"]
            label = row["answer_cell_list"]
            g.require(type(kind) is str and kind in g.QUESTION_TYPES and type(label) is list
                      and all(type(cell) is int for cell in label), "e666-author-answer-schema")
            node = (role, idx)
            keys[node].add(("question-id", key_hash("question-id", query_id)))
            keys[node].add(("question-normalized", key_hash("question-normalized", normalized(q))))
            question_data[node].append((ordinal, query_id, q, kind, tuple(label)))

    g.require(set(history_links) <= tables.keys(), "e666-unresolved-attested-history-table")
    for shape in unresolved_shape:
        key = ("unresolved-role-exact-layout-envelope", key_hash("unresolved-role-exact-layout-envelope", shape))
        for node in shape_nodes[shape]:
            keys[node].add(key)
    overlap = {r1 + ":" + r2: len(coarse_sets[r1] & coarse_sets[r2])
               for r1, r2 in combinations(ORIGINAL_ROLES, 2)}
    return tables, keys, question_data, invalid, anomalies, overlap


def components_for(keys):
    inverted = defaultdict(list)
    parent = {node: node for node in keys}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for node, typed in keys.items():
        for key in typed:
            inverted[key].append(node)
    adjacent = defaultdict(list)
    counts = Counter()
    for (space, _), nodes in inverted.items():
        if len(nodes) < 2:
            continue
        counts[space] += 1
        for node in nodes[1:]:
            lo, hi = sorted((root(nodes[0]), root(node)))
            parent[hi] = lo
            adjacent[nodes[0]].append(node)
            adjacent[node].append(nodes[0])

    comp = defaultdict(set)
    for node in parent:
        comp[root(node)].add(node)
    rebuilt = []
    pending = set(keys)
    while pending:
        seen = set()
        stack = [next(iter(pending))]
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(adjacent[node])
        pending -= seen
        rebuilt.append(frozenset(seen))
    g.require(set(rebuilt) == {frozenset(group) for group in comp.values()},
              "e666-independent-provenance-partitions")
    return comp, counts


def nominate_roles(groups, keys, invalid, history, lock):
    output = {}
    reason_counts = Counter()
    for nodes in groups.values():
        roles = {node[0] for node in nodes}
        seen_history = any(keys[node] & history for node in nodes)
        reasons = []
        if DEV in roles:
            reasons.append("development-reserved")
        if seen_history:
            reasons.append("prior-kam-match")
        if invalid & nodes:
            reasons.append("unusable-role-annotations")
        if TRAIN in roles and TEST in roles:
            reasons.append("mixed-official-train-test")
        if reasons:
            reason_counts.update(reasons)
            reason_counts["excluded-distinct-components"] += 1
            continue
        if roles == {TEST}:
            bucket = "assessment"
        else:
            g.require(roles == {TRAIN}, "e666-invalid-component-publisher-role")
            core = key_hash(lock["fit_tune_assignment_domain"], sorted(node[1] for node in nodes))
            bucket = "tune" if int(core[:16], 16) % 4 == 0 else "fit"
        group = min(nodes)
        output.update((node, (bucket, group)) for node in nodes)
    seen = {}
    for node, (bucket, _) in output.items():
        for key in keys[node]:
            g.require(seen.setdefault(key, bucket) == bucket, "e666-exact-cross-role-key-replay")
    return output, reason_counts


def endpoints(table, questions):
    query_groups = defaultdict(list)
    for row in questions:
        query_groups[normalized(row[2])].append(row)
    out = []
    for records in query_groups.values():
        if len({(r[3], frozenset(r[4])) for r in records}) != 1:
            continue
        ordinal, source_id, _, kind, answers = records[0]
        if kind != "single_cell" or len(answers) != 1:
            continue
        answer = answers[0]
        target = table.cells.get(answer)
        if target is None or target.role != "pure_data" or not target.nonblank:
            continue
        row, col, row_h, col_h = g.target_geometry(table, target)
        if not row or not col or not all(g.unique_nearest(options)[0] is not None
                                        for options in (row_h, col_h)):
            continue
        out.append((ordinal, source_id, answer, row, col))
    return out


def edge_gadgets(node, winners, lock):
    best_edge = []
    for a, b in combinations(winners, 2):
        qa, ia, g1, ar, ac = a
        qb, ib, g2, br, bc = b
        if g1 == g2:
            continue
        yr, yc = set(ar) & set(bc), set(ac) & set(br)
        options = []
        for r, c in product(yr, yc):
            if len({g1, g2, r, c}) != 4:
                continue
            row = (node[1], ia, ib, g1, g2, r, c)
            digest = key_hash(lock["gadget_choice_domain"], row)
            options.append((digest, qa, qb, row))
        if options:
            best_edge.append(min(options))

    # Literal source has at most five questions per table. Exhaustively select
    # independent edges to avoid the order-dependence of a greedy matching.
    possible = []
    for n in range(1, len(winners) // 2 + 1):
        for edges in combinations(best_edge, n):
            if len({ordinal for _, a, b, _ in edges for ordinal in (a, b)}) == 2 * n:
                possible.append(tuple(sorted(edges)))
    chosen = min(possible, key=lambda x: (-len(x), x)) if possible else ()
    return [row for _, _, _, row in chosen]


def match_role(items, lock, tables):
    ordered = sorted(items, key=lambda item: (key_hash(lock["mixed_choice_domain"], item[2]), item))
    if len(ordered) % 2:
        ordered.pop()
    n = len(ordered)
    counts = [Counter(), Counter(), Counter()]
    for ordinal, (node, _, gadget) in enumerate(ordered):
        table, q1, q2, g1, g2, r, c = gadget
        g.require(node[1] == table and len({g1, g2, r, c}) == 4, "e666-gadget-recheck")
        row_edges = ((q1, g1, r), (q2, g2, c))
        col_edges = ((q1, g1, c), (q2, g2, r))
        for arm, edges in enumerate((row_edges, col_edges, row_edges if ordinal < n // 2 else col_edges)):
            counts[arm].update(("query", node, q) for q, _, _ in edges)
            counts[arm].update(("gold", node, gold) for _, gold, _ in edges)
            counts[arm].update(("negative", node, neg) for _, _, neg in edges)
    g.require(counts[0] == counts[1] == counts[2], "e666-matched-supervision-exposure")
    return {"gadgets": n, "tables": len({x[0] for x in ordered}),
            "components": len({x[1] for x in ordered}),
            "labeled_observations_per_arm": 2 * n,
            "complete_query_candidate_occurrences_per_arm":
                sum(2 * len(tables[node].cells) for node, _, _ in ordered),
            "mixed_row_gadgets": n // 2,
            "mixed_column_gadgets": n // 2, "odd_gadgets_omitted_all_arms": len(items) - n,
            "whole_query_gold_negative_exposures_exactly_match": True}


def audit(bodies, lock, history, links):
    tables, keys, questions, invalid, anomalies, coarse = source_graph_inputs(bodies, lock, links)
    groups, edges = components_for(keys)
    roles, exclusions = nominate_roles(groups, keys, invalid, history, lock)
    sizes = Counter(len(group) for group in groups.values())
    candidates = {role: [] for role in ("fit", "tune", "assessment")}
    before = {role: Counter() for role in candidates}
    for node, (role, component) in roles.items():
        use = endpoints(tables[node], questions[node])
        before[role]["tables"] += 1
        before[role]["original_rows"] += len(questions[node])
        before[role]["eligible_endpoints"] += len(use)
        if role == "assessment":
            candidates[role].extend((node, component, row) for row in use)
        else:
            candidates[role].extend((node, component, gadget)
                                    for gadget in edge_gadgets(node, use, lock))
    held = candidates["assessment"]
    rows = {role: match_role(candidates[role], lock, tables) for role in ("fit", "tune")}
    rows["assessment"] = {"endpoints": len(held), "tables": len({x[0] for x in held}),
                          "components": len({x[1] for x in held}),
                          "complete_candidate_occurrences": sum(len(tables[x[0]].cells) for x in held)}
    checks = {role: {name: rows[role][name] >= floor for name, floor in bounds.items()}
              for role, bounds in lock["minimum"].items()}
    return {
        "status": "source-capacity-census",
        "complete_original_tables": len(tables),
        "complete_original_questions": sum(map(len, questions.values())),
        "source_role_geometry_annotations": anomalies, "project_graph_components": len(groups),
        "project_component_table_size_histogram": sizes, "shared_graph_key_counts": edges,
        "coarse_position_group_intersections_descriptive": coarse,
        "preeligibility_component_exclusion_reasons_nonexclusive": exclusions,
        "original_rows_in_each_admitted_role_before_eligibility": before,
        "role_capacities": rows, "scientific_source_floors": checks,
        "complete_capacity_passed": all(all(lane.values()) for lane in checks.values()),
        "independent_graph_replay_and_cross_role_exact_key_exclusion": True,
        "publisher_group_memberships_attested": False, "native_materialized_for_model": False,
        "any_owner_rows_or_keys_emitted": False,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage-sha256", required=True)
    cli.add_argument("--new-capture", type=Path, required=True)
    cli.add_argument("--new-manifest-sha256", required=True)
    cli.add_argument("--e658-dev-owner", type=Path, required=True)
    cli.add_argument("--e660-train-table-owner", type=Path, required=True)
    cli.add_argument("--history", type=Path, required=True)
    cli.add_argument("--history-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    try:
        lock, parent = stage(args.stage_sha256)
        g.require(not args.output.exists() and not args.output.is_symlink(), "fresh-output-required")
        hist_raw = g.checked_bytes(args.history, 8 * 1024 * 1024, private=True)
        g.require(g.hash_pin(args.history_sha256) and g.sha256(hist_raw) == args.history_sha256,
                  "e666-owner-history-pin")
        history, links, audited = history_from(hist_raw, lock["study"])
        bodies = load_acquired(args.new_capture, args.new_manifest_sha256, lock)
        bodies.update(load_inherited(args.e658_dev_owner, args.e660_train_table_owner, lock, parent))
        safe = {"study": lock["study"], "stage_sha256": args.stage_sha256,
                "history_sha256": args.history_sha256, "history_scopes_audited": audited,
                "new_capture_manifest_sha256": args.new_manifest_sha256,
                "inherited_e658_census_sha256": lock["e658_development_census_sha256"],
                "inherited_e660_source_stop_sha256": lock["e660_stop_sha256"],
                "e658_e660_admission_changed": False, "model_executed": False,
                "all_case_rows_and_keys_stayed_local": True,
                "source_sha256_by_fixed_object": {name: g.sha256(raw) for name, raw in bodies.items()}}
        try:
            safe.update(audit(bodies, lock, history, links))
        except g.ScopeStop as exc:
            safe.update(status="source-schema-stop", stop_reason=str(exc), complete_capacity_passed=False)
        args.output.mkdir(mode=0o700, exist_ok=False)
        raw = g.canonical_json(safe)
        fd = os.open(args.output / "capacity.safe.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
        print(json.dumps({"status": safe["status"], "capacity_receipt_sha256": g.sha256(raw)}))
        return 2 if safe["status"] == "source-schema-stop" else 0
    except g.ScopeStop as exc:
        print(json.dumps({"status": "pre-source-stop", "stop_reason": str(exc)}))
        return 2
    except (TypeError, KeyError, AttributeError, ValueError, OSError, RecursionError):
        print(json.dumps({"status": "pre-source-stop", "stop_reason": "e666-artifact-shape-or-io"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
