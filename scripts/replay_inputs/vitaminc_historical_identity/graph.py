"""Qualify frozen E151 source graphs only after complete official transport."""
from collections import Counter, defaultdict
from pathlib import Path
from unicodedata import normalize
import json

from acquire import ROOT, digest_raw, exclusive, hash_file, require, serialized

PHASES = ("test", "dev")
DIRECTIONS = ("support_earlier", "support_later")
FLOORS = {"test": (512, 64), "dev": (64, 16)}


def fold_title(title):
    return " ".join(normalize("NFKC", title).casefold().split())


def valid_page(page):
    return page.get("ns") == 0 and isinstance(page.get("pageid"), int) and page["pageid"] > 0


def add_once(mapping, key, value):
    require(key not in mapping or mapping[key] == value, "official metadata mappings disagree")
    mapping[key] = value


def title_batch(batch, q):
    aliases = {}
    for key in ("normalized", "converted", "redirects"):
        for link in q.get(key, ()):
            if "from" in link and "to" in link:
                add_once(aliases, link["from"], link["to"])
    pages = {page["title"]: page for page in q.get("pages", ())}
    result = {}
    for requested in batch["inputs"]:
        seen = set()
        name = requested
        while name in aliases and name not in seen:
            seen.add(name)
            name = aliases[name]
        if name in seen:
            value = {"status": "alias_cycle"}
        elif (info := pages.get(name)) is None:
            value = {"status": "not_witnessed"}
        elif valid_page(info):
            value = {"status": "resolved", "canonical_page_id": info["pageid"],
                     "canonical_title": info["title"]}
        else:
            value = {"status": "no_mainspace_page"}
        result[requested] = value
    return result


def revision_batch(batch, q):
    revisions = {}
    for page in q.get("pages", ()):
        for rev in page.get("revisions", ()):
            if valid_page(page) and isinstance(rev.get("revid"), int):
                item = {"status": "resolved", "page_id": page["pageid"], "page_title": page["title"],
                        "page_redirect": bool(page.get("redirect")),
                        "parent_id": rev.get("parentid"), "timestamp": rev.get("timestamp")}
                add_once(revisions, rev["revid"], item)
    missing = {int(rev) for rev in q.get("badrevids", ()) if str(rev).isdigit()}
    return {rid: revisions[rid] if rid in revisions else {
        "status": "explicit_unavailable" if rid in missing else "not_witnessed",
    } for rid in batch["inputs"]}


def public_map(captures, inventory):
    revision, title = {}, {}
    for batch in captures:
        q = batch["response"]["query"]
        if batch["kind"] == "revision":
            for key, item in revision_batch(batch, q).items():
                add_once(revision, key, item)
        else:
            for key, item in title_batch(batch, q).items():
                add_once(title, key, item)
    require(set(revision) == set(inventory["candidate_revision_requests"]), "incomplete revision request inventory")
    requested = set(inventory["reserved_title_requests"]) | set(inventory["candidate_title_requests"])
    require(requested <= title.keys(), "incomplete title request inventory")
    require(all(not item.get("page_redirect") or item["page_title"] in title for item in revision.values()),
            "a live source redirect was not resolved")
    return revision, title


def row_nodes(row, revisions, aliases):
    rev = revisions[row["author_revision"]]
    lookup = aliases[row["archive_title"]]
    nodes = {
        ("revision", row["author_revision"]), ("title", fold_title(row["archive_title"])),
        *(("duplicate", key) for key in row["duplicate_keys"]),
    }
    pages = set()
    uncertain = (rev["status"] != "resolved" or lookup["status"] != "resolved"
                 or row.get("parent_link_verified") is False)
    if lookup["status"] == "resolved":
        pages.add(lookup["canonical_page_id"])
        nodes.add(("title", fold_title(lookup["canonical_title"])))
    if rev["status"] == "resolved":
        pages.add(rev["page_id"])
        nodes.add(("title", fold_title(rev["page_title"])))
        if rev["page_redirect"]:
            live_target = aliases[rev["page_title"]]
            if live_target["status"] == "resolved":
                pages.add(live_target["canonical_page_id"])
                nodes.add(("title", fold_title(live_target["canonical_title"])))
            else:
                uncertain = True
    nodes.update(("page", page) for page in pages)
    return nodes, pages, uncertain


def build_components(rows, revisions, aliases, reserve_titles):
    # Connect records to one another through sorted key incidence. Each reservation
    # can bind by confirmed IDs or by the exact normalized archived alias.
    first_by_node = {}
    dsu = list(range(len(rows)))
    adjacency = [set() for _ in rows]

    def root(index):
        while index != dsu[index]:
            dsu[index] = dsu[dsu[index]]
            index = dsu[index]
        return index

    reserve_nodes = set()
    for title in reserve_titles:
        entry = aliases[title]
        reserve_nodes.add(("title", fold_title(title)))
        if entry["status"] == "resolved":
            reserve_nodes.add(("title", fold_title(entry["canonical_title"])))
            reserve_nodes.add(("page", entry["canonical_page_id"]))
    pages_by_row, pending_by_row, reserved_by_row = [], [], []
    for index, row in enumerate(rows):
        nodes, pages, uncertain = row_nodes(row, revisions, aliases)
        pages_by_row.append(pages)
        pending_by_row.append(uncertain)
        reserved_by_row.append(bool(reserve_nodes & nodes))
        for node in nodes:
            first = first_by_node.setdefault(node, index)
            if first != index:
                parent, child = sorted((root(index), root(first)))
                dsu[child] = parent
                adjacency[first].add(index)
                adjacency[index].add(first)

    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    seen = set()
    for index in range(len(rows)):
        if index in seen:
            continue
        stack = [index]
        independent = {index}
        while stack:
            for mate in adjacency[stack.pop()] - independent:
                independent.add(mate)
                stack.append(mate)
        require(sorted(independent) == groups[root(index)], "independent graph traversals disagree")
        seen.update(independent)

    pools = {phase: {} for phase in PHASES}
    counts = Counter(groups=len(groups), rows=len(rows))
    for members in groups.values():
        if any(reserved_by_row[i] for i in members):
            counts["reserved_components"] += 1
            continue
        if any(pending_by_row[i] for i in members):
            counts["quarantined_components"] += 1
            continue
        all_pages = set().union(*(pages_by_row[i] for i in members))
        require(bool(all_pages), "eligible component without a resolved page key")
        key = min(all_pages)
        eligible = {phase: [i for i in members if rows[i]["phase"] == phase] for phase in PHASES}
        phase = "test" if eligible["test"] else "dev"
        counts["test_first_shared_components"] += bool(eligible["test"] and eligible["dev"])
        require(key not in pools[phase], "official page component duplicated")
        pools[phase][key] = {"all_page_ids": sorted(all_pages), "choices": eligible[phase]}
    return pools, dict(counts), reserve_nodes


def priority(phase, page):
    return digest_raw(f"E158-canonical-source-v1/{phase}\0{page}".encode())


def select(rows, pools, reserve_nodes):
    selections, counts = {}, {}
    for phase, pool in pools.items():
        target, minimum = FLOORS[phase]
        keys = sorted(pool, key=lambda page: priority(phase, page))
        sides = {page: {rows[i]["direction"] for i in pool[page]["choices"]} for page in keys}
        chosen = {}
        for direction in DIRECTIONS:
            candidates = sorted((page for page in keys if direction in sides[page] and page not in chosen),
                                key=lambda page: (len(sides[page]), priority(phase, page)))
            chosen.update({page: direction for page in candidates[:minimum]})
        passed = len(keys) >= target and len(chosen) == 2 * minimum
        if passed:
            for page in keys:
                if len(chosen) >= target:
                    break
                chosen.setdefault(page, None)
        if not passed:
            chosen = {}
        records = []
        page_ids = set()
        for page, direction in chosen.items():
            row = min((rows[i] for i in pool[page]["choices"] if direction is None or rows[i]["direction"] == direction),
                      key=lambda item: item["row_choice_sha256"])
            pages = set(pool[page]["all_page_ids"])
            require(not page_ids & pages, "within-phase selected page collision")
            require(not {("page", number) for number in pages} & reserve_nodes, "selected reserved page")
            page_ids |= pages
            records.append({"source_pair_sha256": row["row_choice_sha256"], "all_component_page_ids": sorted(pages),
                            "direction": row["direction"]})
        counts[phase] = {"capacity": len(keys), "target": target, "direction_minimum": minimum, "passed": passed,
                         "selected_components": len(chosen), "selected_directions": dict(Counter(r["direction"] for r in records))}
        selections[phase] = (records, page_ids)
    require(not selections["test"][1] & selections["dev"][1], "cross-phase selected page collision")
    return {phase: values[0] for phase, values in selections.items()}, counts


def fixture():
    test = {"inputs": ["fixture old", "fixture missing"]}
    q = {
        "normalized": [{"from": "fixture old", "to": "Fixture old"},
                       {"from": "fixture missing", "to": "Fixture missing"}],
        "redirects": [{"from": "Fixture old", "to": "Fixture current"}],
        "pages": [{"title": "Fixture current", "pageid": 93004, "ns": 0},
                  {"title": "Fixture missing", "missing": True, "ns": 0}],
    }
    check = title_batch(test, q)
    require(check["fixture old"]["canonical_page_id"] == 93004, "redirect identity fixture failed")
    require(check["fixture missing"]["status"] == "no_mainspace_page", "missing title fixture failed")
    test = {"inputs": [171, 173]}
    query = {"pages": [{"title": "Fixture current", "pageid": 93004, "ns": 0,
                       "revisions": [{"revid": 171}]}], "badrevids": {"173": {}}}
    check = revision_batch(test, query)
    require(check[171]["page_id"] == 93004 and check[173]["status"] == "explicit_unavailable",
            "revision identity fixture failed")


