"""Owner-local source projection for the sealed IM-TQA E666 study."""

import argparse
from collections import Counter
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "parents" / role) for role in ("e666", "e665")]
import census_e666 as e666
import source_e665 as e665
from rank_e665 import doc_text


g = e666.g
STUDY = "kam-e668-imtqa-native-learning-projection-v1"
ROLES = ("fit", "tune", "assessment")
ARMS = ("row-rival-only", "column-rival-only", "mixed")
ROLE_RECEIPT = "role.safe.json"
CANDIDATES = "candidates.private.json"
SUPERVISION = "supervision.private.json"
KEY_RECEIPT = "key.safe.json"
KEY = "key.private.json"
REFERENCE = "native-reference.private.json"
PROJECT_RECEIPT = "projection.safe.json"
STAGE_MANIFEST = "E668_SOURCE_STAGE.sha256"
STAGE_FILES = {"SOURCE_LOCK_E668.json", "SOURCE_ABI_E668.md", "PROSPECTIVE_E668.md", "project_e668.py",
               "fixture_e668.py", "fixture.safe.json", "README.md", "SOURCE_FORMAT_REPLAY_V2.md"}
PUBLIC_FIELDS = {
    "study", "status", "role", "source_stage_sha256", "protocol_sha256", "authorization_sha256",
    "e666_stage_sha256", "e666_capacity_sha256", "e665_stage_sha256",
    "geometry", "candidates", "supervision", "owner_key_in_worker", "held_truth_in_worker",
}
MAX_PRIVATE = 8 * 1024 * 1024


def wire(item):
    return e665.wire(item)


def verify_stage(pin):
    raw = g.checked_bytes(HERE / STAGE_MANIFEST, 8192)
    g.require(g.hash_pin(pin) and g.sha256(raw) == pin, "e668-source-stage-pin")
    try:
        manifest = g.distinct_dict((name, digest)
                                   for digest, name in (line.split("  ")
                                       for line in raw.decode("ascii").splitlines()))
    except ValueError:
        raise g.ScopeStop("e668-source-stage-shape") from None
    g.require(manifest.keys() == STAGE_FILES, "e668-source-stage-membership")
    for name, digest in manifest.items():
        g.require(g.hash_pin(digest) and g.sha256(g.checked_bytes(HERE / name, MAX_PRIVATE)) == digest,
                  "e668-source-stage-member-pin")
    lock = g.decode(g.checked_bytes(HERE / "SOURCE_LOCK_E668.json", 8192))
    g.require(lock["study"] == STUDY and manifest["PROSPECTIVE_E668.md"] == lock["protocol_sha256"],
              "e668-source-study-or-protocol")
    e666.stage(lock["e666_stage_sha256"])
    e665.selected_stage(lock["e665_stage_sha256"])
    return lock


def verified_bytes(path, pin, cap, *, private):
    g.require(g.hash_pin(pin), "e668-external-pin-format")
    raw = g.checked_bytes(path, cap, private=private)
    g.require(g.sha256(raw) == pin, "e668-external-pin-mismatch")
    return raw


def authorize(protocol, protocol_sha, authorization, authorization_sha, stage_sha, lock):
    g.require(protocol_sha == lock["protocol_sha256"], "e668-frozen-owner-protocol-pin")
    verified_bytes(protocol, protocol_sha, 131072, private=False)
    item = g.decode(verified_bytes(authorization, authorization_sha, 16384, private=True))
    expected = {"study": STUDY, "status": "approved-owner-local-projection",
                "scope": lock["scope"], "source_stage_sha256": stage_sha,
                "protocol_sha256": protocol_sha, "e666_capacity_sha256": lock["e666_capacity_sha256"],
                "no_remote_transfer": True}
    g.require(type(item) is dict and item == expected and item["no_remote_transfer"] is True,
              "e668-explicit-owner-authorization")
    return {"protocol_sha256": protocol_sha, "authorization_sha256": authorization_sha}


def audit_replay_bytes(audit):
    """Use the same persisted JSON value domain as the sealed E666 receipt."""
    return g.canonical_json(g.decode(g.canonical_json(audit)))


def exact_capacity_replay(capacity, replay):
    required_fields = {name: capacity[name] for name in replay if name in capacity}
    g.require(audit_replay_bytes(required_fields) == audit_replay_bytes(replay),
              "e668-complete-e666-source-audit-replay")


def authenticated_native(args, lock):
    capacity = g.decode(verified_bytes(args.e666_capacity, lock["e666_capacity_sha256"], 65536,
                                       private=True))
    g.require(capacity["status"] == "source-capacity-census" and capacity["complete_capacity_passed"] is True
              and capacity["stage_sha256"] == lock["e666_stage_sha256"]
              and capacity["any_owner_rows_or_keys_emitted"] is False
              and capacity["native_materialized_for_model"] is False, "e668-sealed-capacity-parent")
    e666_lock, parent = e666.stage(lock["e666_stage_sha256"])
    history = verified_bytes(args.history, capacity["history_sha256"], MAX_PRIVATE, private=True)
    hkeys, hlinks, count = e666.history_from(history, e666_lock["study"])
    g.require(count == capacity["history_scopes_audited"], "e668-sealed-history-scope")
    bodies = e666.load_acquired(args.new_capture, capacity["new_capture_manifest_sha256"], e666_lock)
    bodies.update(e666.load_inherited(args.e658_dev_owner, args.e660_train_table_owner, e666_lock, parent))
    pins = {name: g.sha256(raw) for name, raw in bodies.items()}
    g.require(pins == capacity["source_sha256_by_fixed_object"], "e668-native-reference-byte-replay")
    replay = e666.audit(bodies, e666_lock, hkeys, hlinks)
    exact_capacity_replay(capacity, replay)
    return bodies, e666_lock, hkeys, hlinks, capacity


def build_source_rosters(bodies, lock, history, links, exact_caps):
    tables, keys, questions, invalid, _, _ = e666.source_graph_inputs(bodies, lock, links)
    groups, _ = e666.components_for(keys)
    membership, _ = e666.nominate_roles(groups, keys, invalid, history, lock)
    roster = {role: [] for role in ROLES}
    all_gadgets = {role: [] for role in ROLES[:2]}
    query_by_node = {}
    eligible = {}
    for node, (bucket, component) in membership.items():
        by_query = {row[1]: row for row in questions[node]}
        endpoints = e666.endpoints(tables[node], questions[node])
        query_by_node[node] = by_query
        eligible[node] = {row[1]: row for row in endpoints}
        if bucket == "assessment":
            roster[bucket].extend((node, component, row[1]) for row in endpoints)
        else:
            all_gadgets[bucket].extend((node, component, row)
                                       for row in e666.edge_gadgets(node, endpoints, lock))

    selected_gadgets = {}
    for role, items in all_gadgets.items():
        # Rebuild the parent ordering and independently check its exact counters.
        inherited = e666.match_role(items, lock, tables)
        g.require(inherited == exact_caps[role], "e668-frozen-gadget-counts-replay")
        order = sorted(items, key=lambda pair: (e666.key_hash(lock["mixed_choice_domain"], pair[2]), pair))
        if len(order) % 2:
            order.pop()
        selected_gadgets[role] = order
        for node, component, gadget in order:
            roster[role].extend((node, component, q) for q in gadget[1:3])

    scope_nodes, scope_components, scope_questions = set(), set(), set()
    for role, rows in roster.items():
        current_nodes = {item[0] for item in rows}
        current_components = {item[1] for item in rows}
        current_questions = {item[2] for item in rows}
        g.require(not current_nodes & scope_nodes and not current_components & scope_components
                  and not current_questions & scope_questions and len(rows) == len(current_questions),
                  "e668-disjoint-source-role-requests")
        scope_nodes |= current_nodes
        scope_components |= current_components
        scope_questions |= current_questions
        g.require(len(current_nodes) == exact_caps[role]["tables"]
                  and len(current_components) == exact_caps[role]["components"],
                  "e668-replayed-source-roster-denominators")
    return tables, query_by_node, eligible, roster, selected_gadgets


def source_values(bodies, lock):
    out = {}
    for role in (e666.TRAIN, e666.TEST):
        file = e666.ORIGINAL_ROLES[role] + "_tables.json"
        tables, _ = g.author_records(g.decode(bodies[file]), "table_id", g.TABLE_FIELDS,
                                     lock["published_objects"][file]["rows"])
        for key, row in tables.items():
            out[(role, key)] = row["chinese_cell_value_list"]
    return out


def identifier(secret, role, entity, source_tuple):
    frame = b"kam-e668-opaque-source-v1\0" + role.encode("ascii") + b"\0" + entity.encode("ascii")
    return hmac.new(secret, frame + b"\0" + e666.compact(source_tuple), hashlib.sha256).hexdigest()


def token_independent_source_payload(bodies, e666_lock, hkeys, hlinks, capacity, secret):
    g.require(type(secret) is bytes and len(secret) == 32, "e668-owner-hmac-secret-size")
    tables, original, eligible, roster, gadgets = build_source_rosters(
        bodies, e666_lock, hkeys, hlinks, capacity["role_capacities"],
    )
    raw_value = source_values(bodies, e666_lock)
    roles = {}
    references = {}
    for role, entries in roster.items():
        bank_by_node = {}
        native_candidate_index = {}
        packets = []
        banks_native = []
        for node in {item[0] for item in entries}:
            table = tables[node]
            bank_id = identifier(secret, role, "bank", node)
            views, _ = e665.carrier(table, raw_value[node])
            passages = [doc_text(fields) for fields in views[1]]
            g.require(len(passages) == len(table.cells), "e668-complete-native-bank-replay")
            bank_by_node[node] = bank_id
            native_candidate_index[node] = {cell: j for j, cell in enumerate(table.cells)}
            packets.append({"bank": bank_id, "passages": passages})
            banks_native.append({"bank": bank_id, "source_role": node[0], "table_id": node[1],
                                 "logical_cell_ids_in_original_order": list(table.cells)})
        packets.sort(key=lambda entry: entry["bank"])
        banks_native.sort(key=lambda entry: entry["bank"])

        requests, labels, source_references = {}, {}, {}
        native_to_request = {}
        for node, component, query in entries:
            source_row = original[node][query]
            ordinal, query_id, question, kind, _ = source_row
            request_id = identifier(secret, role, "request", (node, query_id, ordinal))
            component_id = identifier(secret, role, "component", component)
            _, _, target, rr, cc = eligible[node][query]
            native_to_request[(node, query)] = request_id
            requests[request_id] = {"request": request_id, "bank": bank_by_node[node],
                                    "query": "query: " + question}
            local = native_candidate_index[node]
            labels[request_id] = {"target": local[target], "row_rivals": [local[x] for x in rr],
                                  "column_rivals": [local[x] for x in cc]}
            source_references[request_id] = {
                "request": request_id, "bank": bank_by_node[node], "component": component_id,
                "source_role": node[0], "native_table_id": node[1], "native_question_id": query_id,
                "native_question_ordinal": ordinal, "native_target_cell_id": target,
                "native_row_rival_ids": rr, "native_column_rival_ids": cc, "native_question_type": kind,
            }
        request_order = sorted(requests)
        g.require(len(request_order) == len(entries) and len(packets) == len(bank_by_node),
                  "e668-native-opaque-handle-uniqueness")
        request_ordinals = {idx: position for position, idx in enumerate(request_order)}
        score_inputs = {"banks": packets, "requests": [requests[idx] for idx in request_order]}
        ordered_labels = [labels[idx] for idx in request_order]
        owner_key = None
        supervision = None
        if role == "assessment":
            owner_key = [{"request": idx, "component": source_references[idx]["component"], **labels[idx]}
                         for idx in request_order]
        else:
            selected = gadgets[role]
            scheduled = []
            native_gadgets = []
            for index, (node, _, row) in enumerate(selected):
                _, a, b, ga, gb, r, c = row
                local = native_candidate_index[node]
                scheduled.append({
                    "requests": [request_ordinals[native_to_request[(node, x)]] for x in (a, b)],
                    "gold": [local[ga], local[gb]], "row_rivals": [local[r], local[c]],
                    "column_rivals": [local[c], local[r]],
                    "mixed_lane": "row" if index < len(selected) // 2 else "column",
                })
                native_gadgets.append(list(row))
            supervision = {"gadgets": scheduled, "endpoints": ordered_labels}
        references[role] = {"banks": banks_native,
                            "requests": [source_references[idx] for idx in request_order],
                            "native_gadgets": None if role == "assessment" else native_gadgets}
        roles[role] = score_inputs, supervision, owner_key
    return roles, references


def candidate_geometry(payload):
    g.require(type(payload) is dict and payload.keys() == {"banks", "requests"}, "e668-candidate-schema")
    banks, requests = payload["banks"], payload["requests"]
    g.require(type(banks) is list and banks and type(requests) is list and requests,
              "e668-candidate-complete-list")
    sizes = {}
    for bank in banks:
        g.require(type(bank) is dict and bank.keys() == {"bank", "passages"}
                  and g.hash_pin(bank["bank"]) and bank["bank"] not in sizes
                  and type(bank["passages"]) is list and bank["passages"], "e668-bank-schema")
        for passage in bank["passages"]:
            g.require(type(passage) is str and passage.startswith("passage: "),
                      "e668-passage-prefix")
            parsed = g.decode(passage[len("passage: "):].encode("utf-8"))
            g.require(type(parsed) is dict and tuple(parsed) == ("cell", "row", "column")
                      and all(g.valid_value(item) for item in parsed.values())
                      and doc_text(list(parsed.values())) == passage, "e668-exact-true-carrier-format")
        sizes[bank["bank"]] = len(bank["passages"])
    g.require(list(sizes) == sorted(sizes), "e668-bank-opaque-order")
    width = {}
    used = set()
    for row in requests:
        g.require(type(row) is dict and row.keys() == {"request", "bank", "query"}
                  and g.hash_pin(row["request"]) and row["request"] not in width
                  and type(row["bank"]) is str and row["bank"] in sizes
                  and type(row["query"]) is str and row["query"].startswith("query: ")
                  and g.present_string(row["query"][len("query: "):]), "e668-blind-request-schema")
        width[row["request"]] = sizes[row["bank"]]
        used.add(row["bank"])
    g.require(list(width) == sorted(width) and used == sizes.keys(), "e668-complete-request-order")
    return sizes, width


def check_endpoint(row, width, classes):
    g.require(type(row) is dict and row.keys() == classes, "e668-endpoint-label-fields")
    target = row["target"]
    g.require(type(target) is int and 0 <= target < width, "e668-native-label-target-domain")
    lanes = [row[name] for name in ("row_rivals", "column_rivals")]
    for lane in lanes:
        g.require(type(lane) is list and lane
                  and all(type(x) is int and 0 <= x < width and x != target for x in lane)
                  and lane == sorted(set(lane)), "e668-exact-original-rival-domain")
    g.require(not set(lanes[0]) & set(lanes[1]), "e668-rival-lanes-disjoint")


def supervision_edges(candidates, supervised, widths=None):
    if widths is None:
        _, widths = candidate_geometry(candidates)
    rows = candidates["requests"]
    g.require(type(supervised) is dict and supervised.keys() == {"gadgets", "endpoints"},
              "e668-supervision-schema")
    endpoints, gadgets = supervised["endpoints"], supervised["gadgets"]
    g.require(type(endpoints) is list and len(endpoints) == len(rows)
              and type(gadgets) is list and 2 * len(gadgets) == len(rows)
              and len(gadgets) % 2 == 0, "e668-complete-supervision-geometry")
    for label, width in zip(endpoints, widths.values(), strict=True):
        check_endpoint(label, width, {"target", "row_rivals", "column_rivals"})
    exposure = {arm: Counter() for arm in ARMS}
    output = {arm: [] for arm in ARMS}
    seen = set()
    for index, record in enumerate(gadgets):
        g.require(type(record) is dict and record.keys() == {
            "requests", "gold", "row_rivals", "column_rivals", "mixed_lane",
        }, "e668-gadget-fields")
        queries, gold = record["requests"], record["gold"]
        row, col = record["row_rivals"], record["column_rivals"]
        g.require(all(type(lane) is list and len(lane) == 2 and all(type(x) is int for x in lane)
                      for lane in (queries, gold, row, col)), "e668-gadget-coordinate-types")
        a, b = queries
        g.require(a != b and all(0 <= x < len(rows) and x not in seen for x in queries)
                  and rows[a]["bank"] == rows[b]["bank"]
                  and col == row[::-1] and len(set(gold + row)) == 4, "e668-gadget-exact-same-bank")
        seen.update(queries)
        expected = "row" if index < len(gadgets) // 2 else "column"
        g.require(record["mixed_lane"] == expected, "e668-sealed-whole-gadget-mixed-lanes")
        per_gadget = []
        for arm, rivals in zip(ARMS, (row, col, row if expected == "row" else col), strict=True):
            contributions = Counter()
            for pos, (query, gold_id, rival) in enumerate(zip(queries, gold, rivals, strict=True)):
                labels = endpoints[query]
                g.require(labels["target"] == gold_id and row[pos] in labels["row_rivals"]
                          and col[pos] in labels["column_rivals"], "e668-native-gadget-rival-membership")
                output[arm].append([query, gold_id, rival])
                bank = rows[query]["bank"]
                contributions.update((("query", query), ("gold", bank, gold_id),
                                      ("negative", bank, rival)))
            exposure[arm].update(contributions)
            per_gadget.append(contributions)
        g.require(per_gadget[0] == per_gadget[1] == per_gadget[2], "e668-native-per-gadget-marginals")
    g.require(len(seen) == len(rows) and len({tuple(sorted(v.items())) for v in exposure.values()}) == 1,
              "e668-exact-global-observation-marginals")
    g.require(len({tuple(map(tuple, edges)) for edges in output.values()}) == len(ARMS),
              "e668-query-negative-bindings-must-differ")
    return output


def role_checks(role, candidates, supervision):
    sizes, widths = candidate_geometry(candidates)
    if role == "assessment":
        g.require(supervision is None, "e668-held-supervision-forbidden")
        gadgets = None
    else:
        supervision_edges(candidates, supervision, widths)
        gadgets = len(supervision["gadgets"])
    return {"banks": len(sizes), "requests": len(widths),
            "candidate_occurrences": sum(widths.values()), "gadgets": gadgets}


def check_held_key(rows, candidates):
    _, widths = candidate_geometry(candidates)
    g.require(type(rows) is list and len(rows) == len(widths), "e668-held-owner-key-roster")
    comp_by_bank = {}
    for key, blind in zip(rows, candidates["requests"], strict=True):
        check_endpoint(key, widths[blind["request"]],
                       {"request", "component", "target", "row_rivals", "column_rivals"})
        g.require(key["request"] == blind["request"] and g.hash_pin(key["component"])
                  and comp_by_bank.setdefault(blind["bank"], key["component"]) == key["component"],
                  "e668-held-key-request-and-component")
    return len(set(comp_by_bank.values()))


def private_claim(path, payload):
    raw = wire(payload)
    g.require(len(raw) <= MAX_PRIVATE, "e668-owner-output-byte-cap")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
    return {"file": path.name, "bytes": len(raw), "sha256": g.sha256(raw)}


def load_claim(directory, filename, claim):
    g.require(type(claim) is dict and claim.keys() == {"file", "bytes", "sha256"}
              and claim["file"] == filename and g.hash_pin(claim["sha256"])
              and type(claim["bytes"]) is int and 0 < claim["bytes"] <= MAX_PRIVATE,
              "e668-private-role-claim-schema")
    raw = verified_bytes(directory / filename, claim["sha256"], claim["bytes"], private=True)
    g.require(len(raw) == claim["bytes"], "e668-private-role-claim-length")
    return g.decode(raw)


def source_bindings(lock, stage_pin, protocol):
    return {
        "study": STUDY, "source_stage_sha256": stage_pin,
        "protocol_sha256": protocol["protocol_sha256"],
        "authorization_sha256": protocol["authorization_sha256"],
        "e666_stage_sha256": lock["e666_stage_sha256"],
        "e666_capacity_sha256": lock["e666_capacity_sha256"],
        "e665_stage_sha256": lock["e665_stage_sha256"],
    }


def lock_for_worker():
    return g.decode(g.checked_bytes(HERE / "SOURCE_LOCK_E668.json", 8192))


def load_worker(directory, receipt_sha256, *, role, source_stage_sha256, protocol_sha256):
    g.require(role in ROLES, "e668-worker-role")
    lock = verify_stage(source_stage_sha256)
    return _load_worker(directory, receipt_sha256, role, source_stage_sha256, protocol_sha256, lock)


def _load_worker(directory, receipt_sha256, role, source_stage_sha256, protocol_sha256, lock):
    e666.check_dir(directory)
    safe = g.decode(verified_bytes(directory / ROLE_RECEIPT, receipt_sha256, 16384, private=True))
    g.require(type(safe) is dict and safe.keys() == PUBLIC_FIELDS and safe["role"] == role
              and safe["status"] == "sealed-owner-local-role"
              and safe["owner_key_in_worker"] is False and safe["held_truth_in_worker"] is False
              and g.hash_pin(safe["authorization_sha256"]), "e668-worker-role-safe-shape")
    g.require(protocol_sha256 == lock["protocol_sha256"], "e668-worker-frozen-protocol")
    ancestry = source_bindings(lock, source_stage_sha256, {"protocol_sha256": protocol_sha256,
                                                          "authorization_sha256": safe["authorization_sha256"]})
    g.require(all(safe[name] == val for name, val in ancestry.items()), "e668-worker-role-ancestry")
    files = {ROLE_RECEIPT, CANDIDATES} if role == "assessment" else {ROLE_RECEIPT, CANDIDATES, SUPERVISION}
    g.require({p.name for p in directory.iterdir()} == files, "e668-worker-role-file-scope")
    candidate = load_claim(directory, CANDIDATES, safe["candidates"])
    if role == "assessment":
        g.require(safe["supervision"] is None, "e668-held-supervision-claim-forbidden")
        labels = None
    else:
        labels = load_claim(directory, SUPERVISION, safe["supervision"])
    actual = role_checks(role, candidate, labels)
    g.require(actual == safe["geometry"] == lock["native_expected_geometry"][role],
              "e668-complete-sealed-worker-role-geometry")
    return safe, candidate, labels


def load_held_owner(directory, key_receipt_sha256, worker_receipt, worker_receipt_sha256, candidates):
    """Call from the separate local grader only after rank artifact authentication."""
    lock = lock_for_worker()
    return _load_held_owner(directory, key_receipt_sha256, worker_receipt, worker_receipt_sha256,
                            candidates, lock)


def _load_held_owner(directory, key_receipt_sha256, worker_receipt, worker_receipt_sha256,
                     candidates, lock):
    e666.check_dir(directory)
    safe = g.decode(verified_bytes(directory / KEY_RECEIPT, key_receipt_sha256, 16384, private=True))
    common = ("study", "source_stage_sha256", "protocol_sha256", "authorization_sha256",
              "e666_stage_sha256", "e666_capacity_sha256", "e665_stage_sha256", "role", "geometry")
    g.require(type(safe) is dict and safe.keys() == {
        *common, "status", "assessment_worker_receipt_sha256", "assessment_candidates_sha256",
        "assessment_components", "grade_key", "allowed_worker_input",
    } and all(safe[name] == worker_receipt[name] for name in common)
        and safe["status"] == "sealed-owner-only-assessment-key"
        and safe["role"] == "assessment" and safe["allowed_worker_input"] is False
        and safe["assessment_worker_receipt_sha256"] == worker_receipt_sha256
        and safe["assessment_candidates_sha256"] == worker_receipt["candidates"]["sha256"],
        "e668-held-owner-role-custody")
    g.require({p.name for p in directory.iterdir()} == {KEY_RECEIPT, KEY}, "e668-held-owner-key-scope")
    rows = load_claim(directory, KEY, safe["grade_key"])
    g.require(check_held_key(rows, candidates) == safe["assessment_components"]
              == lock["native_expected_components"]["assessment"], "e668-held-owner-component-replay")
    return safe, rows


def verify_all_roles(roles, references, lock):
    case_handles, bank_handles, components = set(), set(), set()
    for role, (packet, labels, key) in roles.items():
        g.require(role_checks(role, packet, labels) == lock["native_expected_geometry"][role],
                  "e668-role-cross-verified-geometry")
        if role == "assessment":
            g.require(check_held_key(key, packet) == lock["native_expected_components"][role],
                      "e668-native-component-count")
        else:
            g.require(key is None, "e668-fit-tune-owner-key-unexpected")
        records = references[role]["requests"]
        bank_list = references[role]["banks"]
        role_cases = {r["request"] for r in packet["requests"]}
        role_banks = {b["bank"] for b in packet["banks"]}
        role_components = {r["component"] for r in records}
        g.require(len(role_components) == lock["native_expected_components"][role]
                  and len(role_cases) == len(records) and len(role_banks) == len(bank_list)
                  and not role_cases & case_handles and not role_banks & bank_handles
                  and not role_components & components, "e668-bound-native-reference-role-partitions")
        g.require([r["request"] for r in records] == [r["request"] for r in packet["requests"]]
                  and [b["bank"] for b in bank_list] == [b["bank"] for b in packet["banks"]],
                  "e668-native-reference-worker-order")
        case_handles |= role_cases
        bank_handles |= role_banks
        components |= role_components


def publish_projection(output, roles, references, capacity, secret, bindings, lock):
    verify_all_roles(roles, references, lock)
    output.mkdir(mode=0o700, exist_ok=False)
    worker, owner = output / "worker", output / "owner"
    worker.mkdir(mode=0o700)
    owner.mkdir(mode=0o700)
    role_pins = {}
    owner_key_receipt = None
    for role, (packet, labels, keys) in roles.items():
        dest = worker / role
        dest.mkdir(mode=0o700)
        candidate_claim = private_claim(dest / CANDIDATES, packet)
        label_claim = None if labels is None else private_claim(dest / SUPERVISION, labels)
        geometry = lock["native_expected_geometry"][role]
        safe = {**bindings, "status": "sealed-owner-local-role", "role": role,
                "geometry": geometry, "candidates": candidate_claim, "supervision": label_claim,
                "owner_key_in_worker": False, "held_truth_in_worker": False}
        receipt = private_claim(dest / ROLE_RECEIPT, safe)["sha256"]
        role_pins[role] = receipt

        if role == "assessment":
            grading = owner / "assessment"
            grading.mkdir(mode=0o700)
            claim = private_claim(grading / KEY, keys)
            owner_seal = {**bindings, "role": role, "status": "sealed-owner-only-assessment-key",
                          "geometry": geometry, "assessment_worker_receipt_sha256": receipt,
                          "assessment_candidates_sha256": candidate_claim["sha256"],
                          "assessment_components": lock["native_expected_components"][role],
                          "allowed_worker_input": False, "grade_key": claim}
            owner_key_receipt = private_claim(grading / KEY_RECEIPT, owner_seal)["sha256"]

    reference_claim = private_claim(owner / REFERENCE, {
        **bindings, "case_reference_by_role": references,
        "source_original_objects_sha256": capacity["source_sha256_by_fixed_object"],
    })
    safe = {**bindings, "status": "sealed-e668-owner-local-projection", "role_receipt_sha256": role_pins,
            "held_owner_key_receipt_sha256": owner_key_receipt,
            "authentic_e666_full_audit_replayed": True, "all_original_candidate_banks_preserved": True,
            "all_worker_arm_marginals_exact": True, "owner_secret_sha256": g.sha256(secret),
            "native_reference_file": reference_claim, "held_key_separate": True,
            "any_role_transferred_externally": False, "model_executed": False}
    receipt = private_claim(output / PROJECT_RECEIPT, safe)
    return {"status": safe["status"], "projection_receipt_sha256": receipt["sha256"],
            "worker_role_receipt_sha256": role_pins, "assessment_owner_receipt_sha256": owner_key_receipt}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage-sha256", required=True)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--protocol-sha256", required=True)
    cli.add_argument("--authorization", type=Path, required=True)
    cli.add_argument("--authorization-sha256", required=True)
    cli.add_argument("--owner-secret", type=Path, required=True)
    cli.add_argument("--owner-secret-sha256", required=True)
    cli.add_argument("--e666-capacity", type=Path, required=True)
    cli.add_argument("--new-capture", type=Path, required=True)
    cli.add_argument("--e658-dev-owner", type=Path, required=True)
    cli.add_argument("--e660-train-table-owner", type=Path, required=True)
    cli.add_argument("--history", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    try:
        lock = verify_stage(args.stage_sha256)
        g.require(not args.output.exists() and not args.output.is_symlink(), "e668-fresh-output-required")
        protocol = authorize(args.protocol, args.protocol_sha256, args.authorization,
                             args.authorization_sha256, args.stage_sha256, lock)
        secret = verified_bytes(args.owner_secret, args.owner_secret_sha256, 32, private=True)
        g.require(len(secret) == 32, "e668-owner-hmac-secret-size")
        bodies, e666_lock, hkeys, hlinks, capacity = authenticated_native(args, lock)
        roles, references = token_independent_source_payload(bodies, e666_lock, hkeys, hlinks, capacity, secret)
        bindings = source_bindings(lock, args.stage_sha256, protocol)
        safe = publish_projection(args.output, roles, references, capacity, secret, bindings, lock)
    except g.ScopeStop as stop:
        print(json.dumps({"status": "owner-source-projection-stop", "reason": str(stop)}))
        return 2
    except (TypeError, ValueError, OSError, OverflowError, RecursionError, AttributeError, KeyError):
        print(json.dumps({"status": "owner-source-projection-stop", "reason": "e668-artifact-shape-or-io"}))
        return 2
    print(json.dumps(safe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
