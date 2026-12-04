"""Run invented span, cutoff and drift fixtures with the pinned Llama tokenizer."""

import argparse
from pathlib import Path
from unittest.mock import patch

from fixture_tag_hotpot_evidence import EARLIER, FOIL, GOLD, invented_case, load_tokenizer, old_inputs

import development_spans as spans


def case_with_foil(gold, foil):
    case, context = invented_case(("The original record explicitly links to South Lantern.",), gold)
    context[FOIL] = list(foil)
    case["passages"][2] = FOIL + ". " + " ".join(foil)
    return case, context


def admitted_example(tokenizer):
    evidence = ("Cedar and South_Lantern appeared next to Passage B in notes from a remote prison archive."
                " The clerk approved the sale after winter.")
    # One physical source sentence may itself contain multiple sentence clauses.
    foil = "This record belonged to another coastal school where numbered entries were preserved."
    case, context = case_with_foil(("An introductory Cedar reference precedes the cited record.", evidence,
                                   "Cedar is also mentioned in a later annotated sentence."),
                                  (foil, "This record belonged to a distant mountain archive with dated files."))
    facts = ((EARLIER, 0), (GOLD, 2), (GOLD, 1), (GOLD, 1))
    assert spans.choose_source_sentences(case, context, facts) == {"gold": 1, "foil": 0}
    archived, wrapped, _ = old_inputs(tokenizer, case)
    observed = spans.tag_pair(tokenizer, case, context, facts, archived[::-1])
    assert observed.admitted and all(observed.audits[role].boundary_tokens_declined > 0 for role in spans.ROLE_NAMES)
    assert observed.audits["gold"].mention_tokens_declined >= 6 * 2
    for order, positions in enumerate(observed.positions):
        enc = tokenizer(wrapped[order], add_special_tokens=False, return_offsets_mapping=True)
        for role, sentence in (("gold", evidence), ("foil", foil)):
            start = wrapped[order].index(sentence)
            mention_intervals = spans.blocked_mentions(sentence, (case["answer"], *case["titles"], *spans.SLOT_TERMS))
            reconstructed = tuple(i for i, (a, b) in enumerate(enc["offset_mapping"])
                                  if start <= a < b <= start + len(sentence)
                                  and not any(start + lower < b and a < start + upper for lower, upper in mention_intervals)
                                  and enc["input_ids"][i] not in tokenizer.all_special_ids)
            assert positions[role] == reconstructed and len(reconstructed) >= spans.MIN_TOKENS
            assert all(0 <= key < len(archived[order]["ids"]) - 1 for key in positions[role])
    assert observed.positions[0]["gold"][0] < observed.positions[0]["foil"][0]
    assert observed.positions[1]["gold"][0] > observed.positions[1]["foil"][0]
    for role in spans.ROLE_NAMES:
        first, second = [tuple(archived[i]["ids"][key] for key in observed.positions[i][role]) for i in (0, 1)]
        assert first == second

    indexed = {case["id"]: {order: (order, row) for order, row in enumerate(archived)}}
    masks, stats = spans.make_masks(tokenizer, {case["id"]: case}, indexed, {case["id"]: (context, facts)}, len(archived))
    assert stats["linked"]["accepted_both_orders"] == stats["all"]["accepted_both_orders"] == 1
    assert all(set(row) == {"ordinal", "token_count", "token_sha256", "gold", "foil"} for row in masks["records"])
    for row in masks["records"]:
        source = archived[row["ordinal"]]["ids"]
        assert row["token_sha256"] == spans.custody.token_sha256(source)
        assert row["gold"] == list(observed.positions[row["ordinal"]]["gold"])
    data = spans.custody.encode(masks)
    assert all(value not in data for value in (case["id"].encode(), b"Cedar", b"coastal school", b"Passage"))
    return case, context, facts, archived


def check_cutoff_and_minimum(tokenizer):
    prefix = "The Cedar is briefly mentioned before any supporting annotation."
    filler = " ".join(["filler"] * 265)
    cutoff = "The author records Cedar in an important sentence entirely beyond the cutoff."
    foil = "This record belonged to a later civic registry from another town."
    case, context = case_with_foil((prefix, filler, cutoff), (foil,))
    archived, *_ = old_inputs(tokenizer, case)
    result = spans.tag_pair(tokenizer, case, context, ((EARLIER, 0), (GOLD, 2)), archived)
    assert result.audits["gold"].status == "truncated" and result.audits["foil"].status == "accepted"
    assert result.positions == ({"gold": (), "foil": ()}, {"gold": (), "foil": ()})

    case, context = case_with_foil(("Cedar was originally entered as a personal label by the chief clerk.",),
                                   ("This entry describes a different institution.", filler, foil))
    archived, *_ = old_inputs(tokenizer, case)
    result = spans.tag_pair(tokenizer, case, context, ((EARLIER, 0), (GOLD, 0)), archived)
    assert result.audits["foil"].status == "truncated" and not result.admitted

    case, context = case_with_foil(("Cedar.",), (foil,))
    archived, *_ = old_inputs(tokenizer, case)
    result = spans.tag_pair(tokenizer, case, context, ((EARLIER, 0), (GOLD, 0)), archived)
    assert result.audits["gold"].status == "too_few_clean_tokens" and not result.admitted


def check_exact_parity_gate(tokenizer, case, context, facts, archived):
    drift = [archived[0], archived[1] | {"ids": archived[1]["ids"][:-1] + [33]}]
    try:
        spans.tag_pair(tokenizer, case, context, facts, drift)
    except ValueError as error:
        assert "archive" in str(error)
    else:
        raise AssertionError("a modified original prompt was admitted")

    native = spans.tokens_in_window
    calls = []

    def drifting_token_payload(*args):
        calls.append(args[0])
        indices, payload, exclusions = native(*args)
        if calls == ["gold", "gold"]:
            token, begin, end = payload[0]
            payload = ((token, begin + 1, end), *payload[1:])
        return indices, payload, exclusions

    with patch.object(spans, "tokens_in_window", drifting_token_payload):
        result = spans.tag_pair(tokenizer, case, context, facts, archived)
    assert result.audits["gold"].status == "mirror_tokens_or_offsets_differ" and not result.admitted
    assert all(not row["gold"] and not row["foil"] for row in result.positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    tokenizer = load_tokenizer(parser.parse_args().tokenizer_dir)
    assert spans.blocked_mentions("This is re\u0301sume\u0301 text.", ("résumé",)) == {(8, 16)}
    case, context, facts, archived = admitted_example(tokenizer)
    check_cutoff_and_minimum(tokenizer)
    check_exact_parity_gate(tokenizer, case, context, facts, archived)
    print("Generated archive word parity, source-span masks, mention exclusions and cutoff/mirror gates passed.")
