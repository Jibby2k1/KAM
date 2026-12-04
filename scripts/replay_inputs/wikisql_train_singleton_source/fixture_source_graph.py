"""Exercise exact source-graph fanout with invented tables and named roles."""

from dataclasses import replace
import json

import qualify_e641 as e641
import source_graph as graph


PUBLISHER = "wikisql-invented-revision"
LINK = {"source_protocol_sha256": "1" * 64, "input_projection_sha256": "2" * 64}
DEV = "publisher-development"
TEST = "original-test-membership"
MISSING = "unavailable-test-membership"
AUX = "invented-unary-markers"


def refs(split, *ids):
    return tuple(graph.Ref(PUBLISHER, split, name) for name in ids)


def source(ref, *, title="", page_id="0", questions=(), rows=None):
    if rows is None:
        rows = [[ref.table_id + "-row-a"], [ref.table_id + "-row-b"]]
    table = e641.Table.parse(dict(id=ref.table_id, page_title=title, page_id=page_id,
                                  header=["Invented column"], types=["text"], rows=rows))
    return graph.identity_from_e641(e641, table, ref, questions)


def id_only(ref):
    return graph.Row(ref, frozenset({graph.table_alias(ref)}))


def role(name, status, pin, members=(), *, namespaces=None, gaps=(), markers=()):
    coverage = dict.fromkeys(graph.KINDS, "complete" if status == "complete" else "unavailable")
    coverage.update(namespaces or {})
    return graph.Role(name, status, (pin * 64,) if pin else (), len(members) if status == "complete" else None,
                      tuple(members), coverage, frozenset(gaps), frozenset(markers))


def rejects(action, cause):
    try:
        action()
    except ValueError as exc:
        assert str(exc) == cause, str(exc)
    else:
        raise AssertionError(f"incorrectly admitted {cause}")


def fixture():
    a, bridge, c, d, e, f, g, h, i, j, k, l = refs("train", "live-direct", "ineligible-bridge", "through-question",
        "through-page", "literal-table-hit", "old-unused-neighbor", "unrelated-identical-id", "reordered",
        "unary-one", "unary-two", "namespace-collision", "isolated-ineligible")
    dev_a, dev_h = refs("dev", "reserved-page", "reserved-bank")
    test_e, test_f = refs("test", e.table_id, f.table_id)
    unrelated = graph.Ref("non-wikisql-invented-provider", "book", g.table_id)
    pretend_rows = [["first canonical value"], ["second canonical value"]]
    current = (
        source(a, title="  A_Shared Page ", questions=("Fanout key one?",)),
        source(bridge, questions=("FAＮOUT key one?", "Fanout key two?")),
        source(c, questions=("Fanout key two?",), page_id="384"),
        source(d, page_id="384"), source(e, rows=[["not used as identity"]]),
        source(f, rows=[["also no bank parity needed"]]), source(g), source(h, rows=list(reversed(pretend_rows))),
        source(i, questions=("One unary reservation?",)), source(j, title="Second unary reservation"),
        source(k, questions=("a shared page",)), source(l),
    )
    historical = (source(dev_a, title="a shared page"), source(dev_h, rows=pretend_rows), id_only(test_e),
                  id_only(test_f), id_only(unrelated))
    tracked = graph.HistoricalComponent("5" * 64, (test_e, test_f))
    dev_role = role(DEV, "complete", "a", (dev_a, dev_h))
    test_role = role(TEST, "partial", "b", (test_e,), namespaces={"table-id": "complete"},
                     gaps=("metadata_only", "test_questions_sealed"))
    missing_role = role(MISSING, "unavailable", None, gaps=("source_unavailable", "test_questions_sealed"))
    aux_role = role(AUX, "partial", "c", (unrelated,), namespaces={"table-id": "complete", "question": "complete",
                     "page-title": "complete"}, gaps=("alias_projection_partial",), markers=(
                         graph.Alias("question", "e641-v1", "one unary reservation?"),
                         graph.Alias("page-title", "enwiki-e641", "second unary reservation")))
    roles = dev_role, test_role, missing_role, aux_role
    registered = frozenset(role.name for role in roles)
    test_roles = frozenset((TEST, MISSING))
    eligible = frozenset((a, c, d, e, f, g, h, i, j, k))

    def run(now=current, old=historical, groups=(tracked,), authorities=roles, **overrides):
        args = dict(required_roles=registered, candidate_refs=eligible, lineage=LINK,
                    development_role=DEV, test_roles=test_roles)
        args.update(overrides)
        return graph.audit(now, old, groups, authorities, **args)

    result = run()
    assert result.safe["historical_status"] == "pending_evidence"
    assert result.safe["historical_scope"] == "complete_development_and_available_test_membership"
    assert result.safe["pending_named_roles"] == [AUX, TEST, MISSING]
    assert result.safe["current_components"] == 8 and result.safe["excluded_current_components"] == 5
    assert result.safe["retained_candidate_bearing_components"] == 2 and result.safe["candidate_bearing_components"] == 7
    assert result.safe["current_ref_disposition"] == {"direct": 5, "inherited_only": 4, "no_named_key_match": 3}
    assert result.safe["candidate_ref_disposition"] == {"direct": 5, "inherited_only": 3, "no_named_key_match": 2}
    assert {name: entry["current_components_matched"] for name, entry in result.safe["roles"].items()} == {
        DEV: 2, TEST: 1, MISSING: 0, AUX: 2}
    assert result.safe["roles"][TEST]["identity_coverage"]["question"] == "unavailable"
    assert result.safe["owner_refs_sha256"] == graph.digest(result.owner)
    assert result.safe["role_or_evaluation_authorized"] is False

    roots = result.component_by_current_ref
    assert roots[a] == roots[bridge] == roots[c] == roots[d]
    assert roots[e] == roots[f] and roots[e] in result.reserved_components
    assert roots[i] != roots[j]  # Markers within one role are independent, not a co-occurrence edge.
    assert roots[g] != roots[k] and all(roots[ref] not in result.reserved_components for ref in (g, k, l))
    by_root = {row["component"]: row for row in result.owner["components"]}
    assert by_root[roots[a]]["direct_refs"] == [a.wire()] and bridge.wire() in by_root[roots[a]]["current"]
    assert bridge.wire() not in by_root[roots[a]]["candidate_refs"]
    assert by_root[roots[e]]["direct_refs"] == [e.wire()]
    assert "Fanout" not in json.dumps(result.safe) and g.table_id not in json.dumps(result.safe)
    assert "unary reservation" not in json.dumps(result.owner)
    no_bridge = run(tuple(row for row in current if row.ref != bridge))
    assert no_bridge.component_by_current_ref[c] not in no_bridge.reserved_components
    no_prior_component = run(groups=())
    assert no_prior_component.component_by_current_ref[f] not in no_prior_component.reserved_components
    reversed_result = run(current[::-1], historical[::-1], (replace(tracked, members=tracked.members[::-1]),), roles[::-1])
    assert graph.canonical(reversed_result.safe) == graph.canonical(result.safe)
    assert graph.canonical(reversed_result.owner) == graph.canonical(result.owner)

    dev_only = run(old=historical[:2], groups=(), authorities=(dev_role, missing_role),
                   required_roles=frozenset({DEV, MISSING}), test_roles=frozenset({MISSING}))
    assert dev_only.safe["historical_scope"] == "development_only_conditional"
    assert dev_only.safe["historical_status"] == "pending_evidence"

    rejects(lambda: run(authorities=(dev_role, test_role, aux_role)), "named-history-registry-coverage-disagrees")
    rejects(lambda: run(authorities=(dev_role, replace(test_role, status="complete"), missing_role, aux_role)),
            "unresolved-role-cannot-be-complete")
    fabricated = role(TEST, "complete", "b", (test_e,))
    rejects(lambda: run(authorities=(dev_role, fabricated, missing_role, aux_role)),
            "test-sidecar-cannot-claim-title-body-page-or-question-coverage")
    unauthorized = (*historical[:2], source(test_e, questions=("Closed test question",)), *historical[3:])
    rejects(lambda: run(old=unauthorized), "official-test-history-requires-table-id-only-in-this-phase")
    rejects(lambda: run(groups=(tracked, tracked)), "historical-authority-duplicate-component-membership")
    rejects(lambda: run(now=(*current, current[0])), "duplicate-or-untyped-table-node")
    rejects(lambda: run(now=(id_only(a), *current[1:])), "current-complete-table-fingerprints-required")
    rejects(lambda: run(old=(id_only(dev_a), *historical[1:])), "complete-development-role-required")
    rejects(lambda: graph.Alias("question", "enwiki-e641", "misidentified aliased text"), "alias-namespace-mismatch")
    rejects(lambda: graph.Alias("page-title", "enwiki-e641", "A_Noncanonical title"), "unnormalized-text-alias")


if __name__ == "__main__":
    fixture()
    print("Generated WikiSQL typed graph, exact fanout, coverage and custody fixtures passed.")
