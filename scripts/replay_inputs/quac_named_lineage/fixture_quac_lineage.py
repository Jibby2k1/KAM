"""Generated identity fixtures. The only external inputs are public Python source files."""

from hashlib import sha256
from pathlib import Path
import json
import sys
import tarfile
from tempfile import TemporaryDirectory

import quac_lineage as lineage
from source_components import Reservation, article_keys, text_key


def candidate(tier, order, i, j=None):
    return lineage.Candidate(tier, (int(tier == "intervening"), bytes([order]) * 32), (i, i if j is None else j))


def rejects(action, phrase):
    try:
        action()
    except ValueError as exc:
        assert phrase in str(exc), str(exc)
    else:
        raise AssertionError("invalid fixture was admitted")


def generated_matches():
    fragment = " ".join("river" if i % 2 else "hill" for i in range(24))
    reserve = tuple(Reservation(role, keys) for role, keys in (
        ("invented_title", article_keys(page="Red_Mountain")),
        ("invented_question", article_keys(question="Where was the object located?")),
        ("invented_source_body", article_keys(complete_body="Matched body with punctuation.")),
        ("invented_distinct_documents", article_keys(page="Not one of the sources", complete_body="also unrelated")),
        ("invented_wrong_namespace", frozenset({text_key("legacy_body_words", "another preserved title")})),
    ))
    bank = {"title": set(), "body": set(), "passage": {lineage.maven.text_digest(fragment)}}
    history = lineage.History.create(reserve, bank)
    sections = (
        lineage.Section(0, "Candidate in inherited component", "an ordinary selected section", ()),
        lineage.Section(0, "RED MOUNTAIN", "this unselected source section is a bridge", ()),
        lineage.Section(2, "Question detector", "other evidence text", ("Where was the object located?",)),
        lineage.Section(3, "Only shared window", f"Prefix {fragment} suffix.", ()),
        lineage.Section(4, "Another preserved title", "ordinary distinct unblocked text", ()),
        lineage.Section(5, "Body detector", "MATCHED body with punctuation.", ()),
        lineage.Section(6, "Another distinct source", "completely distinct unblocked text", ()),
    )
    candidates = (candidate("intervening", 3, 4), candidate("adjacent", 2, 2), candidate("adjacent", 4, 3),
                  candidate("adjacent", 1, 0), candidate("intervening", 5, 5), candidate("adjacent", 6, 6))
    original = {"sections": 7, "inherited_groups": 6, "selected_components_by_tier": {"adjacent": 4, "intervening": 2}}
    result = lineage.audit(sections, candidates, history, expected_original=original)
    assert result.retained == (candidates[0], candidates[5])
    assert result.reasons_by_group == {
        0: frozenset({"article_title"}), 2: frozenset({"exact_question"}),
        3: frozenset({"registered_24_word_overlap"}), 4: frozenset(),
        5: frozenset({"section_body"}), 6: frozenset(),
    }
    assert result.safe["selected_component_result_by_tier"] == {
        "adjacent": {"direct": 2, "component_closure_only": 1, "retained": 1},
        "intervening": {"direct": 1, "component_closure_only": 0, "retained": 1},
    }
    assert result.safe["nonexclusive_selected_reason_by_tier"]["adjacent"]["article_title"] == {
        "direct": 0, "component_closure_only": 1}
    assert result.safe["remaining_if_article_title_and_section_body_only"] == 4
    assert result.safe["inherited_components_touched_by_reason_and_named_authority"]["registered_24_word_overlap"] == {
        "maven_history_union": 1}
    report = json.dumps(result.safe)
    assert "Red Mountain" not in report and "river" not in report and "sections\": [" not in report
    repeats = (candidate("empty", 1, 0, 1),)
    repeat_result = lineage.audit(sections, repeats, history, phase="repeat")
    assert repeat_result.safe["selected_component_result_by_tier"]["empty"]["direct"] == 1
    rejects(lambda: lineage.audit(sections, repeats, history), "bad frozen QuAC candidate")
    rejects(lambda: lineage.audit(sections, (*candidates, candidate("adjacent", 31, 1)), history), "duplicated frozen")
    rejects(lambda: lineage.audit(sections, candidates, history, expected_original={}), "does not reproduce")
    malformed = (lineage.Section(1, "Bad root", "present", ()), *sections[1:])
    rejects(lambda: lineage.audit(malformed, candidates, history), "component root differs")


def signed_toy():
    with TemporaryDirectory() as tmp:
        path = Path(tmp).resolve() / "invented.json"
        payload = b'{"toy":"no source"}'
        pin = sha256(payload).hexdigest()
        path.write_bytes(payload)
        path.chmod(0o600)
        assert lineage.signed_json(path, pin, 100, private=True) == {"toy": "no source"}
        rejects(lambda: lineage.signed_json(path, "0" * 64, 100, private=True), "hash differs")
        rejects(lambda: lineage.signed_json(path, pin, 10, private=True), "exceeds budget")
        path.chmod(0o644)
        rejects(lambda: lineage.signed_json(path, pin, 100, private=True), "public permissions")


def parent_replay(repo):
    leaf = repo / "scripts/replay_inputs"
    sys.path.insert(0, str(leaf / "quac_complete_prefix"))
    import fixture_quac_prefix_preflight as fixture
    import quac_prefix_preflight as preflight

    old_archive = leaf / "quac_span_capacity/E515_SOURCE.tar.gz"
    with tarfile.open(old_archive, "r:gz") as archive:
        code = archive.extractfile("census_e515.py").read()
    old = preflight.verified_module("_quac_lineage_old_for_fixture", code, old_archive)
    invented = fixture.check_counts(old)
    native = preflight.dialogues(invented, old)
    counts = preflight.complete_prefix_counts(native, old.normalized)
    projected, candidates = lineage.from_complete_prefix(invented, native, old, preflight, counts)
    assert tuple(row.group for row in projected) == tuple(row.group for row in native)
    assert tuple(row.title for row in projected) == tuple(row.visible_title[0] for row in native)
    assert all(not row.body.endswith("CANNOTANSWER") for row in projected)
    assert projected[0].questions[0].endswith("?")
    assert len(candidates) == counts["components_with_witness_pair"]
    assert sum(c.tier == "adjacent" for c in candidates) == counts["selected_component_tier_counts"]["adjacent"]
    rejects(lambda: lineage.from_complete_prefix(invented, native, old, preflight, {}), "replay differs")


if __name__ == "__main__":
    generated_matches()
    signed_toy()
    parent_replay(Path(sys.argv[1]))
    print("Generated QuAC lineage and original-parent projection fixtures passed.")
