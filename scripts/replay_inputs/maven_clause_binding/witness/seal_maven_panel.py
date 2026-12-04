"""Create owner-only witness packets from the frozen MAVEN development census."""

from argparse import ArgumentParser
import ast
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import stat
import sys
from types import ModuleType

import census_maven as census


STUDY = "kam-maven-clause-witness-v1"
WIRE_STUDY = "kam-maven-clause-witness-wire-v1"
OWNER_STUDY = "kam-maven-clause-witness-owner-v1"
CENSUS_PIN = "a49d9d2f072dab691499dcafe6de79ef4b847b9a26cca57a75d45badf910d7b9"
CAPACITY_PIN = "35eb0fc9f531a47ecc62a73437ff7be1668bae810c0f0942cc0725a7a48f7e9f"
PROTOCOL_PIN = "acf3628e90c893f9fb27e4682a5df577b2c66a453451a7a6925235724c45233f"
LANES = {"hard": 12, "other": 12}
REVIEWERS = ("llama", "smol")
ELIGIBLE = {"hard": 31, "other": 52}
MARKERS = (b"<<EVENT>>", b"<</EVENT>>")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def message(domain, *parts):
    return canonical([STUDY, domain, *parts])


def order_key(domain, *parts):
    return digest(f"{STUDY}:{domain}:".encode() + canonical(parts))


def blind(key, domain, *parts):
    return hmac.new(key, message(domain, *parts), sha256).hexdigest()


def checked_bytes(path, pin):
    require(type(pin) is str and census.HASH.fullmatch(pin), "missing independently frozen protocol or source SHA-256")
    with census.regular(path) as handle:
        payload = handle.read()
    require(digest(payload) == pin, "source, capacity, or protocol bytes differ from their frozen SHA-256")
    return payload


@dataclass(frozen=True)
class Witness:
    doc: object
    family: object
    events: tuple
    entities: tuple
    anchors: tuple


class SourceObservation:
    """Read-only sidecar outputs from the exact authenticated census logic."""

    def __init__(self):
        self.by_document = defaultdict(list)
        self.documents = None
        self.roots = None
        self.reserved_roots = None
        self.qualified_roots = None
        self.hard_roots = None
        self.ids = None

    def family(self, doc, pair, left, right, a, b, anchors):
        self.by_document[id(doc)].append(Witness(doc, pair, (left.event_id, right.event_id), (a, b), anchors))

    def components(self, docs, graph, reserved, qualified, hard):
        require(self.documents is None, "source replay reported more than one adverse graph")
        self.documents = tuple(docs)
        self.roots = tuple(graph.root(i) for i in range(len(docs)))
        self.reserved_roots = {self.roots[i] for i in reserved}
        self.qualified_roots = {self.roots[i] for i in qualified} - self.reserved_roots
        self.hard_roots = {self.roots[i] for i in hard} - self.reserved_roots

    def catalog(self, catalog):
        require(self.ids is None, "source replay reported more than one catalogue")
        self.ids = tuple(row[0] for row in catalog)


def ast_term(node):
    return ast.dump(node, include_attributes=False)


def observe_after(function, anchor, call):
    """Insert one observation call without rewriting the census logic it observes."""
    anchor_term = ast_term(ast.parse(anchor).body[0])
    matches = []
    for node in ast.walk(function):
        for _, sequence in ast.iter_fields(node):
            if not isinstance(sequence, list):
                continue
            for i, child in enumerate(sequence):
                if isinstance(child, ast.stmt) and ast_term(child) == anchor_term:
                    matches.append((sequence, i))
    require(len(matches) == 1, "pinned census observation anchor did not resolve uniquely")
    body, index = matches[0]
    body.insert(index + 1, ast.parse(call).body[0])


def observed_census(path, observation, pin=CENSUS_PIN):
    content = checked_bytes(path, pin)
    syntax = ast.parse(content, filename=str(path))
    routines = {item.name: item for item in syntax.body if isinstance(item, ast.FunctionDef)}
    observe_after(routines["families_for"], "eligible.append(pair)",
                  "_observe.family(doc, pair, left, right, a, b, anchors)")
    observe_after(routines["audit_documents"], 'strict = groups["adverse"]',
                  "_observe.components(docs, adverse, reserved, qualified, hard)")
    observe_after(routines["run"], 'roster = json.dumps([key for key, _, _ in catalog], separators=(",", ":"), ensure_ascii=False).encode()',
                  "_observe.catalog(catalog)")
    module = ModuleType("_maven_witness_observed_census")
    module.__file__ = str(path)
    module._observe = observation
    sys.modules[module.__name__] = module
    exec(compile(ast.fix_missing_locations(syntax), str(path), "exec"), module.__dict__)
    return module


def select_families(observation, cohort_sizes=LANES, expected=ELIGIBLE):
    require(observation.documents is not None and observation.ids is not None
            and len(observation.documents) == len(observation.ids) == len(observation.roots)
            and len(set(observation.ids)) == len(observation.ids), "census source graph did not align with the roster")
    roots_to_articles = defaultdict(list)
    for i, root in enumerate(observation.roots):
        roots_to_articles[root].append(i)
    pools = {lane: [] for lane in cohort_sizes}
    for root in sorted(observation.qualified_roots):
        lane = "hard" if root in observation.hard_roots else "other"
        articles = roots_to_articles[root]
        members = tuple(sorted(observation.ids[i] for i in articles))
        candidates = []
        for i in articles:
            document_id = observation.ids[i]
            for case in observation.by_document[id(observation.documents[i])]:
                if case.family.hard == (lane == "hard"):
                    signature = (document_id, *case.events, case.family.role)
                    candidates.append((order_key("within-component", *signature), signature, case))
        require(candidates, "an eligible adverse component lost its representative family")
        _, signature, case = min(candidates, key=lambda row: row[:2])
        pools[lane].append((order_key("component", *members), members, signature, case))
    counts = {lane: len(pool) for lane, pool in pools.items()}
    require(counts == expected and all(counts[lane] >= cohort_sizes[lane] for lane in pools),
            "the frozen hard/other adverse family populations changed or are too small")
    return [(lane, *entry) for lane in pools for entry in sorted(pools[lane], key=lambda row: row[:2])[:cohort_sizes[lane]]]


def extent(body, span):
    """Translate exact publisher codepoint offsets into exact UTF-8 byte extents."""
    require(body[span.start:span.end] == span.text, "publisher span failed source substring parity")
    beginning = len(body[:span.start].encode())
    end = beginning + len(span.text.encode())
    require(body.encode()[beginning:end].decode() == span.text, "publisher span failed UTF-8 byte parity")
    return [beginning, end]


def marker_gate(body, left, right):
    """Prove both inserted markers can be removed to recover the same UTF-8 bytes."""
    if any(token in body for token in MARKERS):
        return False
    begin, end = MARKERS
    for start, stop in (left, right):
        require(0 <= start < stop <= len(body), "bad anchor extent at marker insertion")
        marked = body[:start] + begin + body[start:stop] + end + body[stop:]
        require(marked.count(begin) == marked.count(end) == 1 and
                marked.replace(begin, b"", 1).replace(end, b"", 1) == body,
                "decorating the anchor changes article bytes elsewhere")
    return True


def owner_entity(case, i):
    key = case.entities[i]
    return {
        "publisher_entity_id": key,
        "surface": case.family.options[i],
        "type": case.doc.entities[key].kind,
        "mention_extents": [extent(case.doc.body, span) for span in case.doc.entities[key].mentions],
    }


def make_payloads(chosen, key, lineage):
    require(type(key) is bytes and len(key) == 32, "the owner blind key must have exactly 32 bytes")
    reviewers = {name: [] for name in REVIEWERS}
    owner, opaque_ids = [], set()
    for lane, component_key, members, signature, case in chosen:
        doc_id, _, _, role = signature
        require(case.family.passes and case.family.hard == (lane == "hard")
                and case.anchors[0].text == case.anchors[1].text
                and case.family.options[0] != case.family.options[1], "a selected publisher case lost source symmetry")
        owner_id = blind(key, "owner-case", component_key)
        owner_views = []
        spans = [extent(case.doc.body, anchor) for anchor in case.anchors]
        marked_safe = marker_gate(case.doc.body.encode(), *spans)
        event_type = case.family.kind[1]
        for reviewer, records in reviewers.items():
            unmarked = defaultdict(list)
            for anchor_index in (0, 1):
                base = int(blind(key, "option-order", reviewer, component_key, anchor_index), 16) % 2
                for mirror in (0, 1):
                    first = base ^ mirror
                    request_id = blind(key, "reviewer-view", reviewer, component_key, anchor_index, mirror)
                    require(request_id not in opaque_ids, "opaque reviewer request collision")
                    opaque_ids.add(request_id)
                    options = [case.family.options[first], case.family.options[1 - first]]
                    static = {"article": case.doc.body, "event_type": event_type, "role": role, "options": options}
                    records.append({"request_id": request_id, "anchor": spans[anchor_index], **static})
                    unmarked[first].append(canonical(static))
                    owner_views.append({"reviewer": reviewer, "request_id": request_id, "anchor_index": anchor_index,
                                        "mirror": mirror, "correct_option_index": int(anchor_index != first)})
            require(set(unmarked) == {0, 1} and all(len(rows) == 2 and rows[0] == rows[1] for rows in unmarked.values()),
                    "the two anchors do not produce identical unmarked input bytes at a fixed option order")
        owner.append({
            "case_id": owner_id, "source_document_id": doc_id, "component_document_ids": list(members),
            "source_event_ids": list(case.events), "source_event_type": list(case.family.kind),
            "hard_geometry": case.family.hard, "anchors": spans,
            "entities": [owner_entity(case, index) for index in (0, 1)],
            "article_sha256": digest(case.doc.body.encode()), "baselines": case.family.baselines, "views": owner_views,
            "literal_marker_collision": not marked_safe,
        })
    for reviewer, records in reviewers.items():
        records.sort(key=lambda row: blind(key, "blind-row-order", reviewer, row["request_id"]))
    owner.sort(key=lambda row: row["case_id"])
    wires = {name: {"study": WIRE_STUDY, "protocol_sha256": lineage["protocol_sha256"], "rows": records}
             for name, records in reviewers.items()}
    return wires, {"study": OWNER_STUDY, "lineage": lineage, "cases": owner}


def output_file(path, data):
    raw = canonical(data)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(raw)
    return digest(raw)


def publish_owner_outputs(out, wires, owner, lineage):
    directory = out.parent.lstat()
    require(stat.S_ISDIR(directory.st_mode) and directory.st_uid == os.getuid() and
            stat.S_IMODE(directory.st_mode) == 0o700, "the handoff parent directory must be owner-only")
    out.mkdir(mode=0o700)
    hashes = {}
    for reviewer, payload in wires.items():
        worker = out / f"reviewer-{reviewer}"
        worker.mkdir(mode=0o700)
        hashes[reviewer] = output_file(worker / "wire.private.json", payload)
    scorer = out / "scorer"
    scorer.mkdir(mode=0o700)
    owner_sha = output_file(scorer / "key.private.json", owner)
    manifest = {
        "study": STUDY, "phase": "sealed-development-model-assisted-witness-packets",
        "lineage": lineage, "cases": len(owner["cases"]),
        "cases_by_geometry": {"hard": sum(case["hard_geometry"] for case in owner["cases"]),
                              "other": sum(not case["hard_geometry"] for case in owner["cases"])},
        "anchors_per_case": 2, "option_orders_per_anchor": 2,
        "reviewer_views": {name: len(data["rows"]) for name, data in wires.items()},
        "reviewer_wire_sha256": hashes, "owner_key_sha256": owner_sha,
        "source_marker_collision_cases": sum(case["literal_marker_collision"] for case in owner["cases"]),
        "mirror_unmarked_projection_exact": True,
        "public_rows_exported": False, "model_run": False, "held_rows_opened": False,
    }
    return output_file(out / "manifest.safe.json", manifest)


def verify_capacity(capacity):
    require(capacity["study"] == census.STUDY and capacity["development_geometry_gate_passes"] is True
            and capacity["development_articles"] == census.LIMIT and capacity["row_records_exported"] is False
            and capacity["model_run"] is False and capacity["held_rows_opened"] is False
            and capacity["semantic_review_completed"] is False, "capacity authority scope changed")
    adverse = capacity["components"]["adverse"]
    require(adverse["hard_geometry_components"] == ELIGIBLE["hard"] and
            adverse["qualified_components"] == sum(ELIGIBLE.values()), "capacity authority counts changed")


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("archive", "train", "source-lock", "history", "capacity-receipt", "protocol", "blind-key", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    require(args.protocol_sha256 == PROTOCOL_PIN, "the production witness protocol is not pinned to this executable")
    checked_bytes(args.protocol, PROTOCOL_PIN)
    checked_bytes(Path(census.__file__), CENSUS_PIN)
    capacity = json.loads(checked_bytes(args.capacity_receipt, CAPACITY_PIN))
    verify_capacity(capacity)
    lock = census.checked_authority(census.pinned_json(args.source_lock, capacity["source_lock_sha256"], owner_only=True))
    require(lock["history_sha256"] == capacity["history_sha256"] and lock["train_sha256"] == capacity["train_sha256"]
            and lock["archive_sha256"] == capacity["publisher_archive_sha256"], "capacity historical or training source changed")
    history, _ = census.checked_history(census.pinned_json(args.history, lock["history_sha256"], owner_only=True))
    with census.regular(args.blind_key, owner_only=True, max_bytes=32) as handle:
        private_key = handle.read()
    require(len(private_key) == 32 and not args.out.exists(), "provide 32 secret bytes and a fresh owner directory")
    census.verify_archive_training_member(args.archive, lock)
    source = SourceObservation()
    instrumented = observed_census(Path(census.__file__), source)
    metrics = instrumented.run(args.train, lock, history)
    require(all(capacity.get(name) == value for name, value in metrics.items()), "historical capacity replay differs")
    chosen = select_families(source)
    lineage = {"protocol_sha256": PROTOCOL_PIN, "capacity_sha256": CAPACITY_PIN, "census_sha256": CENSUS_PIN,
               "sealer_sha256": digest(Path(__file__).read_bytes()), "train_sha256": lock["train_sha256"],
               "history_sha256": lock["history_sha256"], "source_lock_sha256": capacity["source_lock_sha256"],
               "development_roster_sha256": capacity["ordered_development_roster_sha256"]}
    print(publish_owner_outputs(args.out, *make_payloads(chosen, private_key, lineage), lineage))


if __name__ == "__main__":
    main()
