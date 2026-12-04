"""Invented transitive aliases, archive joins and cross-band source tests."""

from history_inventory import bind_recovered_row, get_keys
from source_components import (Key, Reservation, SourceRow, article_keys, build_components, digest,
                               legacy_title, legacy_words, page_evidence, provisional_counts, wiki_identity)


def candidate(id_, *, ref=None, **details):
    return SourceRow(ref or f"row{id_}", str(id_), article_keys(publisher_id=id_, **details))


def rejects(action, contains):
    try:
        action()
    except ValueError as exc:
        assert contains in str(exc)
    else:
        raise AssertionError("accepted malformed generated identity")


def connected_graph():
    blocked = candidate(-19, page="Archival Harbor", question="When was the harbor built?")
    # This conceptually malformed row remains as a bridge before qualification.
    _, revision, aliases, errors = page_evidence(
        "https://en.wikipedia.org//w/index.php?title=Archival_Harbor&oldid=123#Older", "Alternate Harbor")
    assert revision == "123" and errors == ("page_sources_disagree",)
    bridge = candidate(3, aliases=aliases, complete_body="A different full printed story.\n")
    high_affected = candidate(9, page="Other record", complete_body="A DIFFERENT full printed story.")
    clean_first = candidate(-4, page="Tangent", complete_body="An unaffected source with a distinct body.")
    clean_second = candidate(8, page="Converted", complete_body="an unaffected source with a distinct body.")
    final = candidate(15, question="New query with no archive collision")
    reserved = Reservation("old_native", article_keys(page="Alternate Harbor", publisher_id=-7))
    aliases_as_role = Reservation("old_abstention", article_keys(page="Archival Harbor"))
    rows = [blocked, bridge, high_affected, clean_first, clean_second, final]
    roles = [reserved, aliases_as_role]
    graph = build_components(rows, roles)
    assert graph == build_components(reversed(rows), reversed(roles))
    groups = {tuple(row.ref for row in item.members): item.roles for item in graph}
    assert groups[("row-19", "row3", "row9")] == {"old_native", "old_abstention"}
    assert groups[("row-4", "row8")] == set()
    count, rosters = provisional_counts(graph, {"row-19": "2k-4k", "row9": "4k-8k", "row8": "4k-8k",
                                               "row-4": "2k-4k", "row15": "2k-4k"})
    assert count["blocked_components"] == 1 and count["known_scope_independent_candidates_by_width"] in (
        {"2k-4k": 1, "4k-8k": 1}, {"2k-4k": 2, "4k-8k": 0})
    assert count["blocked_components_by_known_role"] == {"old_abstention": 1, "old_native": 1}
    assert sum(map(len, rosters.values())) == 2 and all("row9" not in group for group in rosters.values())
    # A typed legacy question digest never equals a typed body digest.
    role = Reservation("same_spelling_other_namespace", frozenset((Key("body_exact", digest("unusual words")),)))
    assert not build_components([candidate(5, question="unusual words")], [role])[0].roles
    # The full source graph must be rebuilt across acquisition prefixes.
    assert not build_components([high_affected], roles)[0].roles
    assert build_components([high_affected, bridge], roles)[0].roles
    # Exact witness overlap can bridge article titles and historical revisions.
    witness = "The documented witness is a complete annotated sentence."
    checked = candidate(24, page="C", witnessed_sentences=[witness])
    withdrawal = Reservation("known_support", article_keys(page="Y", witnessed_sentences=[witness.upper()]))
    assert build_components([checked], [withdrawal])[0].roles == {"known_support"}


def authorities():
    title, oldid = wiki_identity("https://en.m.wikipedia.org/wiki/Am%C3%A9lie?oldid=42&utm_source=x#Plot",
                                 "Amélie", "Amélie - Wikipedia")
    assert title == "amélie" and oldid == "42"
    assert wiki_identity("https://en.wikipedia.org/w/index.php?title=Am%C3%A9lie&oldid=99")[0] == title
    rejects(lambda: wiki_identity("https://en.wikipedia.org.evil.test/wiki/Am%C3%A9lie"), "untrusted")
    rejects(lambda: wiki_identity("https://en.wikipedia.org/wiki/P%ZZ"), "malformed")
    rejects(lambda: wiki_identity("https://en.wikipedia.org/wiki/P?title=Q"), "disagree")
    rejects(lambda: wiki_identity("https://en.wikipedia.org/wiki/P?oldid=11&oldid=22"), "ambiguous")
    rejects(lambda: candidate("-00"), "noncanonical")
    q, raw_title = "What is the artist's name?", "Amélie"
    saved = {"id": "-872", "title_sha256": digest(legacy_title(raw_title)), "question_sha256": digest(legacy_words(q)),
             "input_sha256": "a" * 64, "token_sha256": "b" * 64}
    anchor = get_keys(saved)
    honest = bind_recovered_row("-872", anchor, role="archived_source_join", answer_free_fields={
        "page": raw_title, "question": q, "complete_body": "A trustworthy full article body."})
    assert {"body_exact", "query_exact", "wiki_page"} <= {key.namespace for key in honest.keys}
    assert not any(key.value == "b" * 64 for key in honest.keys)
    rejects(lambda: bind_recovered_row("-872", anchor, role="defective", answer_free_fields={"page": "Other", "question": q}),
            "did not reproduce")
    rejects(lambda: build_components([candidate(1), candidate(2, ref="row1")], []), "duplicate")
    rejected = article_keys(publisher_id=1)
    assert len(rejected) == 1


def main():
    connected_graph()
    authorities()
    print("transitive page/query/full-body/witness aliases, denied identities, cross-band and historic bindings passed")


if __name__ == "__main__":
    main()
