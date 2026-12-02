"""Owner projection of train-internal same-page twin edges into role-local coordinates."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import re
import unicodedata

from e424_features import NATIVE
from e424_io import Stop, digest, encode, fresh_owner, lines, need, pin, read_bytes, stable_json, write_new
from e428_stage import verify_stage
from export_finqa_role_labels import EXCLUSIONS, LEDGER_FIELDS, OWNER_PIN

EDGE_STUDY = "kam-finqa-twin-edges-e428-v1"
ROLES = ("fit", "tuning")
TARGET_FIELDS = {"ordinal", "support_ordinals"}
PAIRS_FIELDS = {"edge_ordinal", "left", "right"}
PUBLISHER_ID = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]{0,63})/([0-9]{4})/(page_[0-9]{1,8}\.pdf)-[0-9]{1,8}\Z")


def normalize(s):
    return " ".join(unicodedata.normalize("NFC", s).casefold().split())


def text_or_list(value):
    if type(value) is list:
        return [normalize(x) for x in value]
    if type(value) is str:
        return normalize(value)
    return value


def local_carrier(row, expected):
    need(type(row) is dict and set(row) == {"ordinal", "question", "candidates"}
         and type(row["ordinal"]) is int and row["ordinal"] == expected
         and type(row["question"]) is str and row["question"].strip()
         and type(row["candidates"]) is list and row["candidates"], "e428-source-carrier")
    base, type_ids = [], []
    zones = {"pre": 0, "post": 1, "table": 2}
    previous = -1
    header = None
    for i, candidate in enumerate(row["candidates"]):
        need(type(candidate) is dict and type(candidate.get("ordinal")) is int
             and candidate["ordinal"] == i and candidate.get("zone") in zones, "e428-source-candidate-order")
        zone = zones[candidate["zone"]]
        need(previous <= zone, "e428-source-candidate-order")
        previous = zone
        keys = {"ordinal", "kind", "zone"}
        if zone == 2:
            table = {"author_text", "corner", "columns", "row_label", "cells"}
            need(set(candidate) == keys | table and candidate["kind"] == "table"
                 and all(type(candidate[k]) is str for k in ("author_text", "corner", "row_label"))
                 and all(type(candidate[k]) is list and all(type(x) is str for x in candidate[k])
                         for k in ("columns", "cells")), "e428-source-table-schema")
            corner, columns, label = (candidate[k] for k in ("corner", "columns", "row_label"))
            marker = (corner, columns)
            if header is None:
                header = marker
                need(corner == label and columns == candidate["cells"], "e428-source-header")
            literal = (corner + " " if corner else "") + "".join(
                f"the {label} of {column} is {cell} ; " for column, cell in zip(columns, candidate["cells"]))
            need(marker == header and re.sub(r" +", " ", literal).strip() == candidate["author_text"],
                 "e428-source-table-render")
        else:
            need(set(candidate) == keys | {"text"} and candidate["kind"] == "text"
                 and type(candidate["text"]) is str, "e428-source-text-schema")
        base.append({k: v for k, v in candidate.items() if k != "author_text"})
        type_ids.append(int(zone == 2))
    need(header is not None, "e428-source-missing-header")
    exact = digest(encode(base))
    normalized = digest(encode([{k: text_or_list(v) for k, v in candidate.items()} for candidate in base]))
    return exact, normalized, digest(encode(normalize(row["question"]))), tuple(type_ids)


def ledger_roles(rows, scopes):
    out = {name: [] for name in scopes}
    component_roles, seen = {}, set()
    for ordinal, row in enumerate(rows):
        need(type(row) is dict and set(row) == LEDGER_FIELDS and row["source_ordinal"] == ordinal
             and all(pin(row[k]) for k in ("pool_sha256", "normalized_pool_sha256",
                                           "normalized_question_sha256", "component_sha256")),
             "e428-owner-ledger")
        role = row["assignment"]
        component = row["component_sha256"]
        aid = row["author_id"]
        match = PUBLISHER_ID.fullmatch(aid) if type(aid) is str else None
        need(match is not None and aid not in seen and component_roles.setdefault(component, role) == role,
             "e428-owner-ledger-role-or-id")
        seen.add(aid)
        company, year, page = match.groups()
        need((row["company"], row["report"], row["page"]) ==
             (company, f"{company}/{year}", f"{company}/{year}/{page}"), "e428-owner-provenance")
        if role in out:
            local = row["role_ordinal"]
            need(type(local) is int and local == len(out[role]), "e428-owner-ledger-ordinal")
            out[role].append(row)
        else:
            need(role in EXCLUSIONS and row["role_ordinal"] is None, "e428-owner-ledger-exclusion")
    for role, roster in out.items():
        need(len(roster) == scopes[role].questions
             and len({row["component_sha256"] for row in roster}) == scopes[role].components,
             "e428-owner-role-census")
    return out


def edge_roles(scopes, ledger, wires, supports):
    roles = ledger_roles(ledger, scopes)
    output = {}
    for role, roster in roles.items():
        grouped, gold, type_ids = defaultdict(list), [], []
        same_page_rule = Counter()
        for i, (identity, wire, target) in enumerate(zip(roster, wires[role], supports[role], strict=True)):
            exact, norm, q, kinds = local_carrier(wire, i)
            need((exact, norm, q) == tuple(identity[k] for k in ("pool_sha256", "normalized_pool_sha256",
                                                                 "normalized_question_sha256")),
                 "e428-owner-digest-reconstruction")
            need(type(target) is dict and set(target) == TARGET_FIELDS
                 and type(target["ordinal"]) is int and target["ordinal"] == i,
                 "e428-owner-target-schema")
            ids = target["support_ordinals"]
            need(type(ids) is list and ids and all(type(j) is int and 0 <= j < len(kinds) for j in ids)
                 and ids == sorted(set(ids)), "e428-owner-ordinal-support-set")
            gold.append(set(ids))
            type_ids.append(kinds)
            grouped[identity["page"], exact].append(i)
        edges = []
        for values in grouped.values():
            for a, b in combinations(values, 2):
                A, B = gold[a], gold[b]
                if len(A) != len(B) or len(A) > 3:
                    same_page_rule["arity_failed"] += 1
                    continue
                if roster[a]["normalized_question_sha256"] == roster[b]["normalized_question_sha256"]:
                    same_page_rule["same_normalized_question"] += 1
                    continue
                if not (A - B and B - A):
                    same_page_rule["empty_exclusive"] += 1
                    continue
                need(type_ids[a] == type_ids[b] and roster[a]["component_sha256"] == roster[b]["component_sha256"],
                     "e428-identical-pool-or-component")
                if sum(type_ids[a][i] for i in A) != sum(type_ids[b][i] for i in B):
                    same_page_rule["unequal_support_types"] += 1
                    continue
                edges.append((a, b))
        rows = [{"edge_ordinal": index, "left": a, "right": b} for index, (a, b) in enumerate(sorted(edges))]
        safe = {"study": EDGE_STUDY, "role": role, "source_safe_sha256": scopes[role].source,
                "blind_input_sha256": scopes[role].wire, "upstream_support_sha256": scopes[role].support,
                "questions": len(roster), "eligible_structural_edges": len(rows),
                "same_page_same_inventory_groups": sum(len(group) > 1 for group in grouped.values()),
                "structural_edge_rejections": dict(same_page_rule), "ordinal_only": True,
                "program_answer_or_held_opened": False}
        output[role] = safe, b"".join(map(encode, rows))
    return output


def project(args):
    verify_stage(args.stage_sha256)
    expected = NATIVE["fit"].source
    owner = args.owner_train_projection
    source = stable_json(read_bytes(owner / "source.safe.json", expected, 64 * 1024))
    need(source["status"] == "train_roles_verified_after_whole_component_quarantine"
         and source["dev_gold_or_intervention_opened"] is False and source["native_predictions_opened"] is False
         and source["census"]["training_every_source_ordinal_in_private_ledger"] == 6251,
         "e428-owner-train-source")
    root = owner / "owner-private"
    files = source["artifacts"]
    name = "owner-train-group-index.jsonl"
    raw = read_bytes(root / name, files[name], 8 * 1024**2)
    ledger = lines(raw, 6251)
    scopes = {role: NATIVE[role] for role in ROLES}
    wires, supports = {}, {}
    for role, scope in scopes.items():
        wire, key = f"{role}-blind-wire.jsonl", f"{role}-support-key.jsonl"
        need(files[wire] == scope.wire and files[key] == scope.support, "e428-owner-source-role-pins")
        wires[role] = lines(read_bytes(root / wire, scope.wire, 128 * 1024**2), scope.questions)
        supports[role] = lines(read_bytes(root / key, scope.support, 2 * 1024**2), scope.questions)
    outputs = edge_roles(scopes, ledger, wires, supports)
    fresh_owner(args.output)
    published = {}
    for role, (metadata, data) in outputs.items():
        path = args.output / role
        fresh_owner(path)
        if data:
            members = write_new(path / "twin-edges.private.jsonl", data)
        else:
            members = None
        committed = write_new(path / "twin-edges.safe.json", encode({**metadata, "edges_sha256": members}))
        published[role] = {"edge_receipt_sha256": committed, "edges": metadata["eligible_structural_edges"]}
    print(encode({"roles": published}).decode(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for flag in ("owner-train-projection", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--stage-sha256", required=True)
    try:
        project(parser.parse_args())
    except (Stop, OSError, ValueError, KeyError, TypeError):
        raise SystemExit("e428-owner-edge-projection-stopped") from None
