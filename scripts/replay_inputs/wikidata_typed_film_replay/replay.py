#!/usr/bin/env python3
"""Replay an exact scoped film-title index on two previously verified captures."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from unicodedata import normalize


BASE = Path(__file__).resolve().parent
SCALAR_FIELDS = ("qid", "rev", "timestamp", "cutoff", "publisher_sha1", "size")
KNOWN, AMBIGUOUS, UNKNOWN = "known", "ambiguous", "unknown"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(blob):
    return sha256(blob).hexdigest()


def read(path, expected=None):
    body = path.read_bytes()
    require(expected is None or digest(body) == expected, "locked source digest mismatch")
    return json.loads(body)


def norm(text):
    return " ".join(normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Address:
    scope: str
    language: str
    field: str
    alias: str

    @classmethod
    def film(cls, scope, text):
        return cls(scope, "en", "film-title", norm(text))


@dataclass(frozen=True)
class Revision:
    owner: str
    rev: int
    timestamp: str
    names: frozenset


def describe(owners):
    keys = tuple(sorted(owners))
    if len(keys) == 1:
        return keys, KNOWN, keys[0]
    return keys, AMBIGUOUS if keys else UNKNOWN, None


class TemporalIndex:
    def __init__(self, scope):
        self.scope = scope
        self.rows = {}
        self.owners = defaultdict(set)

    def write(self, revision):
        old = self.rows.get(revision.owner)
        if old:
            require((revision.timestamp, revision.rev) >= (old.timestamp, old.rev),
                    "writer received a stale entity revision")
            for name in old.names:
                self.owners[Address.film(self.scope, name)].remove(old.owner)
        self.rows[revision.owner] = revision
        for name in revision.names:
            self.owners[Address.film(self.scope, name)].add(revision.owner)

    def lookup(self, query):
        return describe(self.owners.get(query, ()))

    def last_writer(self, query):
        owners = self.owners.get(query, ())
        return describe((max(owners, key=lambda item: (
            self.rows[item].timestamp, self.rows[item].rev, item.encode("utf-8"),
        )),) if owners else ())


def projection(record):
    output = {}
    for key, default in (("labels", {}), ("aliases", [])):
        language_map = record.get(key, {})
        if language_map == []:
            language_map = {}
        require(isinstance(language_map, dict), "unexpected English projection source shape")
        output[key] = {"en": language_map.get("en", default)}
    require(isinstance(output["labels"]["en"], dict) and isinstance(output["aliases"]["en"], list),
            "unexpected English projection field")
    return output


def values(view):
    one = view["labels"]["en"].get("value", "")
    many = [row["value"] for row in view["aliases"]["en"]]
    return [one, *many]


def source_views(root, pin):
    body_dir = root / "fixed-v1/private-verified-bodies"
    key = f'{pin["qid"]}-{pin["rev"]}.json'
    writer = read(body_dir / key, pin["action_api_response_sha256"])
    independent = read(body_dir / f"entity-{key}", pin["entity_data_response_sha256"])
    page, = writer["query"]["pages"]
    rev, = page["revisions"]
    content = rev["slots"]["main"]
    action = json.loads(content["content"])
    entity, = independent["entities"].values()
    require(page["ns"] == 0 and action["id"] == page["title"] == entity["id"] == pin["qid"]
            and rev["revid"] == entity["lastrevid"] == pin["rev"]
            and rev["timestamp"] == entity["modified"] == pin["timestamp"]
            and rev["sha1"] == pin["publisher_sha1"]
            and action.get("type", "item") == entity.get("type", "item") == "item"
            and content["contentmodel"] == "wikibase-item" and content["contentformat"] == "application/json",
            "historical body identity did not reproduce")
    view, reference = projection(action), projection(entity)
    payload = json.dumps(view, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    require(view == reference and digest(payload) == pin["en_projection_sha256"],
            "English projection identity did not reproduce")
    return (Revision(pin["qid"], pin["rev"], pin["timestamp"], frozenset(filter(None, map(norm, values(view))))),
            reference)


def prepare(root, plan):
    locked = {name: read(root / name, expected) for name, expected in plan["inputs"].items()}
    source = locked["protocol.json"]
    table = locked["fixed-v1/aggregate.json"]
    resolve = locked["fixed-v1/resolve-receipt.json"]
    chronology = locked["fixed-v1/lineage-receipt.json"]
    schema = locked["fixed-v1/projection-schema-receipt.json"]
    history = locked["fixed-v1/history-receipt.json"]
    require(table["protocol_sha256"] == plan["inputs"]["protocol.json"]
            and table["advance_to_typed_pilot"] and not table["first_ever_public_clock_verified"]
            and resolve["metadata_scope_admitted"] and resolve["exact_names"] == resolve["fixed_names"] == 15,
            "source admission changed")
    for name in ("history-receipt.json", "lineage-receipt.json", "aggregate.json"):
        require(schema["hashes"][name] == plan["inputs"][f"fixed-v1/{name}"], "schema-fix receipt changed")
    families, boundaries = [], Counter()
    all_owners = set()
    for cfg in source["groups"]:
        scope = cfg["id"]
        raw = table["group_rows"][scope]
        if not raw["complete"]:
            require(raw["body_requests_skipped_for_unresolved_group"] and not raw["verified_body_pins"],
                    "incomplete scope has body inputs")
            boundaries["excluded_unresolved_scopes"] += 1
            continue
        registered = raw["labels_and_aliases"]["change_candidates_with_disjoint_stable_control"]["strict_1_to_2"]
        require(registered > 0, "complete scope lacks registered primary transition")
        cuts = cfg["cutoffs"]
        assigned = {resolve["mapping"][title] for title in cfg["titles"]}
        require(len(cuts) == 2 and cuts[0] < cuts[1] and len(assigned) == 3
                and all_owners.isdisjoint(assigned), "frozen source scopes overlap or changed")
        all_owners.update(assigned)
        rows = [r for r in history if r["group"] == scope]
        field = {(r["qid"], r["cutoff"]): r for r in rows}
        require(len(rows) == len(field) == 6 and field.keys() == {(owner, date) for owner in assigned for date in cuts},
                "frozen history does not match its group inventory")
        pinned = {(p["qid"], p["cutoff"]): p for p in raw["verified_body_pins"]}
        writer, oracle = [], []
        for date in cuts:
            updates, snapshot = [], {}
            for owner in sorted(assigned):
                record = field[owner, date]
                if record.get("eligible_body"):
                    pin = pinned[owner, date]
                    require(all(record[k] == pin[k] for k in SCALAR_FIELDS) and pin["timestamp"] <= date,
                            "revision exceeded its observed cutoff or changed identity")
                    write, view = source_views(root, pin)
                    updates.append(write)
                    snapshot[owner] = view
                    boundaries["revision_at_or_before_cutoff"] += 1
                else:
                    lineage = chronology[owner]
                    require("rev" not in record and (owner, date) not in pinned and lineage["admissible_before"]
                            and lineage["parent_zero"] and lineage["public_log_complete"]
                            and date < lineage["first_recorded_timestamp"], "recorded-before cutoff gate changed")
                    boundaries["strictly_before_admissible_recorded_revision"] += 1
            oracle.append(snapshot)
            writer.append(updates)
        families.append({
            "scope": scope, "owner_roster": assigned, "capture": writer, "oracle": oracle,
            "registered_transitions": registered,
        })
    require(len(families) == table["qualifying_groups"] == 4
            and boundaries["revision_at_or_before_cutoff"] == 20
            and boundaries["strictly_before_admissible_recorded_revision"] == 4,
            "historical qualification or cutoff coverage changed")
    return families, dict(boundaries)


def scan(query, scope, snapshot):
    if (query.scope, query.language, query.field) != (scope, "en", "film-title"):
        return describe(())
    owners = []
    for owner, record in snapshot.items():
        if any(" ".join(normalize("NFKC", string).casefold().split()) == query.alias for string in values(record)):
            owners.append(owner)
    return describe(owners)


def source_panel(family):
    scope = family["scope"]
    snapshots = family["oracle"]
    candidates = {norm(value) for snapshot in snapshots for proj in snapshot.values() for value in values(proj)}
    owners = {Address.film(scope, alias): [scan(Address.film(scope, alias), scope, snap)[0] for snap in snapshots]
              for alias in candidates if alias}
    transitions, stable = {}, {}
    for query, (a, b) in owners.items():
        if len(a) == 1 and len(b) == 2 and set(a) < set(b):
            controls = {other for other, (u, v) in owners.items() if len(u) == 1 and u == v and u[0] not in b}
            if controls:
                transitions[query] = "strict_1_to_2"
                stable.update({ctrl: "disjoint_stable_singleton" for ctrl in controls})
    require(len(transitions) == family["registered_transitions"] and bool(stable), "primary source counts did not replay")
    return transitions | stable


def unknown_probe(families, panels):
    target, donor = families[:2]
    require(target["owner_roster"].isdisjoint(donor["owner_roster"]), "unknown donor owners overlap destination")
    donor_queries = sorted((q for q, kind in panels[1].items() if kind == "disjoint_stable_singleton"),
                           key=lambda q: q.alias.encode("utf-8"))
    for q in donor_queries:
        candidate = Address.film(target["scope"], q.alias)
        owner = [scan(q, donor["scope"], snapshot) for snapshot in donor["oracle"]]
        if owner[0] == owner[1] and owner[0][1] == KNOWN and all(
            scan(candidate, target["scope"], snapshot)[1] == UNKNOWN for snapshot in target["oracle"]
        ):
            return candidate
    return None


def build_views(family, panel):
    scope, writer, oracle = (family[k] for k in ("scope", "capture", "oracle"))
    index, reversed_index = TemporalIndex(scope), TemporalIndex(scope)
    known = []
    early, late = ({q: scan(q, scope, snap) for q in panel} for snap in oracle)
    fences = Counter()
    for date, (writes, truth) in enumerate(zip(writer, (early, late), strict=True)):
        if date:
            for query, result in early.items():
                fences["before_later_ingest_checked"] += 1
                fences["before_later_ingest_exact"] += index.lookup(query) == result
        for record in writes:
            index.write(record)
        for record in reversed(writes):
            reversed_index.write(record)
        for query, stratum in panel.items():
            exact = index.lookup(query)
            if date:
                fences["at_later_ingest_checked"] += 1
                fences["at_later_ingest_exact"] += exact == truth[query]
            fences["reversed_order_checked"] += 1
            fences["reversed_order_exact"] += exact == reversed_index.lookup(query)
            known.append((query, stratum, truth[query], {
                "chronological_index": exact,
                "early_frozen": early[query],
                "late_lookahead": late[query],
                "chronological_last_writer": index.last_writer(query),
            }))
    return known, fences


def metrics(rows):
    groupings = {"overall": rows}
    groupings.update({k: [x for x in rows if x[1] == k] for k in sorted({x[1] for x in rows})})
    result = {}
    for grouping, views in groupings.items():
        counts = {}
        for comparator in views[0][3]:
            actions = {x: {"correct": 0, "views": 0} for x in (KNOWN, AMBIGUOUS, UNKNOWN)}
            owner_n = unique_hit = unique_n = 0
            by_alias = defaultdict(list)
            for query, _, true, predictions in views:
                guess = predictions[comparator]
                owner_n += guess[0] == true[0]
                actions[true[1]]["views"] += 1
                actions[true[1]]["correct"] += true[1] == guess[1]
                if true[1] == KNOWN:
                    unique_n += 1
                    unique_hit += true[2] == guess[2]
                by_alias[query].append(guess == true)
            require(all(len(two) == 2 for two in by_alias.values()), "paired alias endpoint view missing")
            group_pass = defaultdict(list)
            for query, two in by_alias.items():
                group_pass[query.scope].append(all(two))
            counts[comparator] = {
                "exact_owner_sets": owner_n, "views": len(views), "action_by_true_class": actions,
                "exact_unique_identity": unique_hit, "true_unique_views": unique_n,
                "exact_paired_aliases": sum(all(two) for two in by_alias.values()), "unique_scoped_aliases": len(by_alias),
                "all_aliases_exact_in_scope": sum(all(g) for g in group_pass.values()), "contributing_scopes": len(group_pass),
            }
        result[grouping] = counts
    return result


def fixture():
    idx = TemporalIndex("fixture")
    cue = Address.film("fixture", "  Maple ")
    idx.write(Revision("r1", 1, "a", frozenset({"maple", "control"})))
    require(idx.lookup(cue) == (("r1",), KNOWN, "r1")
            and idx.lookup(Address("fixture", "other", "film-title", cue.alias))[1] == UNKNOWN,
            "typed singleton or namespace fixture failed")
    idx.write(Revision("r2", 2, "b", frozenset({"maple"})))
    require(idx.lookup(cue) == (("r1", "r2"), AMBIGUOUS, None)
            and idx.last_writer(cue) == (("r2",), KNOWN, "r2"), "collision fixture failed")
    idx.write(Revision("r2", 3, "c", frozenset({"different"})))
    require(idx.lookup(cue) == (("r1",), KNOWN, "r1"), "replacement fixture failed")
    print("Generated typed address, ambiguity, and entity alias replacement fixtures passed.")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--fixture", action="store_true")
    args = cli.parse_args()
    lock_path = BASE / "execution-lock.json"
    lock = read(lock_path)
    for name, expected in lock["files"].items():
        require(digest((BASE / name).read_bytes()) == expected, "replay source changed")
    if args.fixture:
        fixture()
        return
    require(args.source and args.output and not args.output.exists(), "supply pinned prior sources and a fresh receipt path")
    families, boundaries = prepare(args.source, read(BASE / "protocol.json"))
    panels = [source_panel(family) for family in families]
    unknown = unknown_probe(families, panels)
    if unknown:
        panels[0][unknown] = "scoped_external_unknown"
    all_views, fences = [], Counter()
    for family, panel in zip(families, panels, strict=True):
        views, counts = build_views(family, panel)
        all_views.extend(views)
        fences.update(counts)
    result = metrics(all_views)
    online = result["overall"]["chronological_index"]
    exact = (online["exact_owner_sets"] == online["views"]
             and online["exact_unique_identity"] == online["true_unique_views"]
             and all(a["correct"] == a["views"] for a in online["action_by_true_class"].values())
             and all(fences[k + "_exact"] == fences[k + "_checked"] for k in
                     ("before_later_ingest", "at_later_ingest", "reversed_order")))
    receipt = {
        "execution_lock_sha256": digest(lock_path.read_bytes()),
        "publisher_cutoff_fences": boundaries,
        "replay_ingest_fences": dict(fences),
        "qualifying_groups": len(families),
        "independent_scoped_unknown_checks": int(unknown is not None),
        "first_ever_public_clock_verified": False,
        "source_text_or_identity_emitted": False,
        "fit_model_used": False,
        "numerical_or_efficiency_claim": False,
        "exact_scope_gate": exact,
        "counts": result,
    }
    with args.output.open("x") as fd:
        json.dump(receipt, fd, indent=2, sort_keys=True)
        fd.write("\n")
    print(json.dumps({"exact_scope_gate": exact, "scopes": len(families), "endpoint_views": len(all_views),
                      "scoped_unknown_probes": int(unknown is not None)}, sort_keys=True))
    require(exact, "the exact online scope gate failed")


if __name__ == "__main__":
    main()
