"""Generated-only integrity and syntax controls for source receipt acquisition."""

from copy import deepcopy
from hashlib import sha1

from acquire_and_compare import public_main_text
from literal_membership import paired_counts


def check(age, stop):
    tag = "== Invented meanings ==\n"
    a = "* [[Invented Amethyst]]\n"
    b = "* [[Invented_Café|invented display]], a made-up example.\n"
    c = "* [[Invented Cobalt]]\n"
    unrelated = "== See also ==\n* [[Invented Quartz]]\n"
    x = paired_counts(tag + a + unrelated, tag + a + b)
    assert x["exact_one_to_two_sections"] == 1 and x["additions_anchoring_prior_absence"] == 1
    x = paired_counts(tag + a + b, tag + a)
    assert x["exact_two_to_one_sections"] == 1 and x["removals_anchoring_later_absence"] == 1
    x = paired_counts(tag + a + b, tag + a + c)
    assert x["other_roster_change_sections"] == 1 and x["exact_one_to_two_sections"] == 0
    assert x["additions_anchoring_prior_absence"] == x["removals_anchoring_later_absence"] == 1
    x = paired_counts(tag + b, tag + b.replace("Café|invented display", "Cafe\u0301|edited display"))
    assert x["unchanged_named_sections"] == 1
    x = paired_counts(tag, tag + c)
    assert x["other_roster_change_sections"] == 1 and x["additions_anchoring_prior_absence"] == 1
    x = paired_counts(tag + a, "== Different invented name ==\n" + b)
    assert x["no_shared_named_section_pairs"] == 1 and x["additions_anchoring_prior_absence"] == 0
    x = paired_counts(a, b)
    assert x["no_shared_named_section_pairs"] == 1
    for unsafe in (
        "* [[Invented A#anchor]]", "* [[Virtual:Invented A]]", "* [[Invented A]] [[Invented B]]",
        "=== Nested scope ===\n" + a, "** [[Invented Amethyst]]", "* [[Unbalanced", "* [[Invented/path]]",
    ):
        x = paired_counts(tag + a, tag + unsafe)
        assert x["unresolved_shared_sections"] == 1 and x["parser_disagreement_pairs"] == 0
    for unsafe in (
        "#REDIRECT [[Invented Other]]", "<!-- " + a + " -->", "{{invented|link=" + a + "}}",
        "==[[Invented Heading]]==\n" + a, tag + a + tag + b,
    ):
        x = paired_counts(tag + a, tag + unsafe)
        assert x["unresolved_document_pairs"] == 1 and x["parser_disagreement_pairs"] == 0

    revision_bytes = (tag + b).encode()
    record = {
        "pageid": 77, "revid": 111, "parentid": 110, "size": len(revision_bytes),
        "sha1": sha1(revision_bytes).hexdigest(), "timestamp": "2020-01-01T00:00:00Z",
    }
    rev = {
        **{k:v for k,v in record.items() if k != "pageid"},
        "roles": ["main"],
        "slots": {"main": {
            "contentmodel":"wikitext", "contentformat":"text/x-wiki", "size":record["size"],
            "sha1":record["sha1"], "content":revision_bytes.decode(),
        }},
    }
    root = {"query":{"pages":[{"pageid": 77, "ns": 0, "title":"Generated example", "revisions":[rev]}]}}
    fetched = public_main_text(root, record, age, stop)
    assert fetched == (tag + b, len(revision_bytes))
    controls = (
        ("revision", "timestamp", "2020-01-02T00:00:00Z", "pinned_revision_metadata_changed"),
        ("revision", "roles", ["main", "another"], "pinned_revision_not_single_main_slot"),
        ("revision", "user", "generated prohibited field", "unexpected_or_hidden_content_revision_fields"),
        ("slot", "content", (tag + b).replace("display", "displaX"), "fetched_bytes_fail_publisher_size_or_sha"),
        ("slot", "size", record["size"] + 1, "publisher_main_slot_size_or_sha_changed"),
        ("slot", "contentmodel", "json", "unexpected_slot_content_model_or_format"),
    )
    for where, field, val, expected in controls:
        payload = deepcopy(root)
        revision = payload["query"]["pages"][0]["revisions"][0]
        target = revision if where == "revision" else revision["slots"]["main"]
        target[field] = val
        try:
            public_main_text(payload, record, age, stop)
        except stop as exc:
            assert str(exc) == expected
        else:
            raise AssertionError(f"Generated body guard failed to reject {where} {field}.")
