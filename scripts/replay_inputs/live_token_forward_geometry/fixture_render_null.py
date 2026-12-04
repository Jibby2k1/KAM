"""Generated source/link/null cases tested under the pinned native Llama renderer."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import render_null as source


EARLIER, GOLD, FOIL = ("Near River", "Gold Record", "Alternate Source")
TITLES = (EARLIER, GOLD, FOIL)
QUESTION = "Which label did the regional archive list for this transfer?"
BRIDGE = "The official source directs the reader to Gold Record and includes Alternate Source."
GOLD_SENTENCE = "The regional archive listed Cedar under the original transfer and two officers signed below."
FOIL_SENTENCE = "The regional archive kept another label for this transfer in its ledger."
NULL_SENTENCE = "The regional archive stores old inspection notes in the west reading room near two desks."


def invented(*, earlier=(BRIDGE,), gold=(GOLD_SENTENCE, NULL_SENTENCE), foil=(FOIL_SENTENCE,), annotated=(0,),
             titles=TITLES, aliases=()):
    return {"id": "invented-owner-row", "type": "compositional", "question": QUESTION, "answer": "Cedar",
            "answer_aliases": aliases, "context": [(name, list(block)) for name, block in zip(titles, (earlier, gold, foil), strict=True)],
            "supporting_facts": [(titles[0], 0), *((titles[1], index) for index in annotated)]}


def check_positive(tokenizer):
    case = invented(gold=(GOLD_SENTENCE, NULL_SENTENCE, "Cedar was recorded by a later writer in a different annex."),
                    annotated=(2, 0), foil=(FOIL_SENTENCE, "The regional archive kept another label for this transfer in its record."))
    context = dict(case["context"])
    gold, foil, _, _ = source.first_spans(case, context, TITLES, ("Cedar",))
    assert (gold, foil) == (0, 0)
    match = source.qualify(tokenizer, case, TITLES, "linked")
    assert match.render_pass and match.null_pass and match.reason == "matched_null"
    assert min(match.gold_tokens, match.foil_tokens, match.null_tokens) >= source.spans.MIN_TOKENS
    assert match.eligible_null_candidates == match.null_source_index_gap == 1
    assert match.null_rendered_token_gap > 0
    assert match.null_token_count_gap == abs(match.gold_tokens - match.null_tokens)
    assert not any(value in repr(asdict(match)) for value in ("Cedar", "Gold Record", "invented-owner-row"))
    return case


def check_duplicate_titles_last_wins(tokenizer, case):
    omitted = "Local Bulletin"
    context = [*case["context"], (omitted, ["The meeting took place on Monday."])]
    baseline = source.qualify(tokenizer, case | {"context": context}, TITLES, "linked")
    assert baseline.reason == "matched_null"

    stale_chosen = (EARLIER, ["The obsolete copy contains no article links."])
    stale_omitted = (omitted, ["The regional archive listed Cedar for this transfer."])
    superseded = case | {"context": [stale_chosen, stale_omitted, *context]}
    assert source.qualify(tokenizer, superseded, TITLES, "linked") == baseline

    # Reversing the chosen title's occurrences changes its body and loses the bridge.
    chosen_last = case | {"context": [stale_omitted, *context, stale_chosen]}
    assert source.qualify(tokenizer, chosen_last, TITLES, "linked").reason == "missing_visible_bridge_link"

    for invalid_titles, message in (
        ((EARLIER, EARLIER, FOIL), "invalid fixed source cohort or selected document roles"),
        ((EARLIER, GOLD, "Unknown title"), "invalid normalized publisher text or role schema"),
    ):
        try:
            source.qualify(tokenizer, superseded, invalid_titles, "linked")
        except ValueError as error:
            assert str(error) == message
        else:
            raise AssertionError("invalid selected roles passed source qualification")


def check_real_links_and_fixed_visibility(tokenizer):
    filler = " ".join(["spare"] * 262)
    case = invented(earlier=("The reader should start from Gold Record.", filler,
                             "Another possibility is Alternate Source."))
    assert source.qualify(tokenizer, case, TITLES, "linked").reason == "missing_visible_linked_foil_link"
    unlinked = invented(earlier=("The reader should start from Gold Record; the chapter has no other earlier link.",))
    assert source.qualify(tokenizer, unlinked, TITLES, "unlinked").reason == "matched_null"

    titles = ("Overview containing Gold Record", GOLD, FOIL)
    header = invented(earlier=("The body refers to Alternate Source solely.",), titles=titles)
    assert source.qualify(tokenizer, header, titles, "linked").reason == "missing_visible_bridge_link"

    case = invented(foil=("An older generic reference is available.", filler, FOIL_SENTENCE))
    assert source.qualify(tokenizer, case, TITLES, "linked").reason == "foil_truncated"
    case = invented(gold=("Cedar appears here outside the author annotation.", filler, GOLD_SENTENCE, NULL_SENTENCE),
                    annotated=(2,))
    assert source.qualify(tokenizer, case, TITLES, "linked").reason == "gold_truncated"
    assert source.qualify(tokenizer, invented(gold=("Cedar.", NULL_SENTENCE)), TITLES, "linked").reason == "gold_too_few_tokens"


def check_null_independence(tokenizer):
    alias = "Mápłe"
    case = invented(gold=(GOLD_SENTENCE, f"The label MÁPŁE was entered in a clean-looking account of the local meeting.",
                          NULL_SENTENCE), annotated=(0, 2), aliases=(alias,))
    result = source.qualify(tokenizer, case, TITLES, "linked")
    assert result.render_pass and not result.null_pass and result.reason == "no_matched_same_article_null"
    alias_foil = invented(foil=("The regional archive kept Mápłe as the label for this transfer in its ledger.",
                                "A separate account recorded several neighboring organizations."), aliases=(alias,))
    assert source.qualify(tokenizer, alias_foil, TITLES, "linked").reason == "foil_answer_alias"


def check_matching_order():
    sentences = ["question is ordinary", "ordinary", "question mark here", "question is unusual",
                 "question is nearby", "question is farther"]
    context = {GOLD: sentences}
    question = {"question", "is"}
    # Index 3 is the author span, 4 is unannotated but includes an answer
    # alias, and 0 and 5 tie in token count/overlap. Index 5 is nearer.
    sizes = (7, 7, 8, 7, 7, 7)
    starts = (0, 20, 40, 60, 80, 100)

    def make_geometry(_, i):
        offset = tuple(range(starts[i], starts[i] + sizes[i]))
        return "accepted", (offset, tuple(j + 300 for j in offset))

    _, gold_offsets = make_geometry("gold", 3)
    receipt = source.choose_null(context, GOLD, ("nearby",), {3}, 3, gold_offsets, question,
                                 make_geometry, lambda i: sentences[i])
    assert receipt == {"null_tokens": 7, "null_token_count_gap": 0, "null_question_overlap_gap": 0,
                       "null_source_index_gap": 2, "null_rendered_token_gap": 40, "eligible_null_candidates": 4}

    # When all three matching distances tie, first source order determines the control.
    with_tie = ["discard", "question is left", "author sentence question is", "question is right"]
    context = {GOLD: with_tie}
    sizes = (7, 8, 8, 8)
    starts = (0, 20, 40, 90)
    _, gold_offsets = make_geometry("gold", 2)
    tied = source.choose_null(context, GOLD, ("discard",), {2}, 2, gold_offsets, question,
                              make_geometry, lambda i: with_tie[i])
    # Only status/count is public. The rendered gap distinguishes source-order
    # selection here by making the later candidate farther in token coordinates.
    assert tied["null_rendered_token_gap"] == 20 and tied["null_source_index_gap"] == 1


def check_mirror_gate(tokenizer, case):
    original = source.spans.tokens_in_window
    calls = []

    def mismatch(*args):
        calls.append(args[0])
        keys, payload, exclusions = original(*args)
        if calls == ["gold", "gold"]:
            token, begin, stop = payload[0]
            payload = ((token, begin + 1, stop), *payload[1:])
        return keys, payload, exclusions

    with patch.object(source.spans, "tokens_in_window", mismatch):
        result = source.qualify(tokenizer, case, TITLES, "linked")
    assert result.reason == "gold_mirror_mismatch" and not result.render_pass and not result.null_pass


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    tokenizer = source.load_tokenizer(parser.parse_args().tokenizer_dir)
    example = check_positive(tokenizer)
    check_duplicate_titles_last_wins(tokenizer, example)
    check_real_links_and_fixed_visibility(tokenizer)
    check_null_independence(tokenizer)
    check_matching_order()
    check_mirror_gate(tokenizer, example)
    print("Generated fixed 2Wiki masks, last-occurrence titles, visible links, cutoffs, and same-article null rules passed.")
