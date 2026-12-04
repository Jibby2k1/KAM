"""Generated exact mask replay, null matching and no-null tests."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path

from fixture_tag_hotpot_evidence import EARLIER, FOIL, GOLD, invented_case, load_tokenizer, old_inputs

import development_null as census


GOLD_SENTENCE = "The old registry gives Cedar as the label expressly recorded during the winter transfer."
NULL_SENTENCE = "The old registry also lists carefully measured quantities of furniture in the east room."
AUTHOR_NOTE = "The article gives an exact diary account of the witness interview on Tuesday."
FOIL_SENTENCE = "This label belonged to another record found later in a regional archive."


def make_case(tokenizer, identity, cohort, *, gold, facts, foil=(FOIL_SENTENCE,)):
    case, context = invented_case(("A reliable note names South Lantern as the source of interest.",), gold)
    case.update(id=identity, cohort=cohort)
    context[FOIL] = list(foil)
    case["passages"][2] = FOIL + ". " + " ".join(foil)
    archived, *_ = old_inputs(tokenizer, case)
    return case, (context, ((EARLIER, 0), *((GOLD, i) for i in facts))), archived


def check_generated_tapes(tokenizer):
    a = make_case(tokenizer, "invented-a", "linked", gold=(GOLD_SENTENCE, AUTHOR_NOTE, AUTHOR_NOTE, NULL_SENTENCE), facts=(1, 0))
    b = make_case(tokenizer, "invented-b", "unlinked", gold=(GOLD_SENTENCE,), facts=(0,))
    filler = " ".join(["unused"] * 270)
    c = make_case(tokenizer, "invented-c", "unlinked", gold=(GOLD_SENTENCE,), facts=(0,),
                  foil=("A different text is briefly visible.", filler, FOIL_SENTENCE))
    items = (a, b, c)
    cases = {case["id"]: case for case, _, _ in items}
    publisher = {case["id"]: source for case, source, _ in items}
    pairs = {case["id"]: {order: (i + len(items) * order, row) for order, row in enumerate(archived)}
             for i, (case, _, archived) in enumerate(items)}
    original, _ = census.source.make_masks(tokenizer, cases, pairs, publisher, 6)
    sealed = census.custody.encode(original) + b"\n"
    census.verify_original_replay(tokenizer, cases, pairs, publisher, 6, sealed)
    for role in ("gold", "foil"):
        corrupted = deepcopy(original)
        corrupted["records"][0][role][0] -= 1
        try:
            census.verify_original_replay(tokenizer, cases, pairs, publisher, 6, census.custody.encode(corrupted) + b"\n")
        except census.QualificationError as error:
            assert "gold or foil mask" in str(error)
        else:
            raise AssertionError("changed ancestor mask indices were admitted")

    null_tape, summary = census.build_null_tape(tokenizer, cases, pairs, publisher, original)
    assert (summary["all"]["families"], summary["all"]["original_span_admitted"], summary["all"]["matched_null"],
            summary["all"]["no_matched_null"]) == (3, 2, 1, 1)
    assert summary["linked"]["null_candidate_attrition"] == {"author_annotation": 2, "duplicates_annotated_body": 1,
                                                            "eligible_candidate": 1}
    assert summary["all"]["gaps"]["null_source_index_gap"]["mean"] == 3
    assert summary["unlinked"]["gaps"]["null_source_index_gap"] is None
    assert sealed == census.custody.encode(original) + b"\n"
    records = null_tape["records"]
    assert [bool(record["null"]) for record in records] == [True, False, False, True, False, False]
    for i, (record, previous) in enumerate(zip(records, original["records"], strict=True)):
        assert set(record) == {"ordinal", "token_count", "token_sha256", "null"}
        assert record["ordinal"] == i and record["token_sha256"] == previous["token_sha256"]
        assert set(record["null"]).isdisjoint(previous["gold"] + previous["foil"])
    a_tokens = a[2]
    assert [a_tokens[0]["ids"][i] for i in records[0]["null"]] == [a_tokens[1]["ids"][i] for i in records[3]["null"]]
    assert all(text not in census.custody.encode(null_tape) for text in (b"Cedar", b"invented-a", b"old registry"))


def check_matches_2wiki_control():
    sentences = ["question is nearby", "question is left", "question is answer", "question is right", "ordinary words"]
    indices = ((0, 6), (25, 7), (52, 7), (93, 7), (115, 6))

    def geometry(i):
        start, count = indices[i]
        span = tuple(range(start, start + count))
        return "accepted", (span, tuple(n + 800 for n in span))

    _, old = geometry(2)
    params = ("answer", "nearby"), {2}, 2, old, {"question", "is"}
    _, result, lengths = census.choose_null(sentences, *params, geometry, lambda i: sentences[i])
    prior = census.exact_null.choose_null({GOLD: sentences}, GOLD, *params, lambda _, i: geometry(i), lambda i: sentences[i])
    assert lengths == Counter(author_annotation=1, answer_in_source_sentence=1, eligible_candidate=3)
    assert result == prior and result["null_rendered_token_gap"] == 27 and result["null_source_index_gap"] == 1


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    tokenizer = load_tokenizer(parser.parse_args().tokenizer_dir)
    check_generated_tapes(tokenizer)
    check_matches_2wiki_control()
    print("Generated exact original masks, matched and missing nulls, fixed ordering and mirrored positions passed.")
