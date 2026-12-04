"""Exercise author intervals using invented cases and the pinned native Llama chat."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re

from tag_hotpot_evidence import tag_hotpot_evidence


TOKENIZER_SHA256 = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONFIG_SHA256 = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
TITLES = ("North Anchor", "South Lantern", "West False Lead")
EARLIER, GOLD, FOIL = TITLES


def load_tokenizer(path):
    from transformers import AutoTokenizer

    for name, pin in (("tokenizer.json", TOKENIZER_SHA256), ("tokenizer_config.json", CONFIG_SHA256)):
        if sha256((path / name).read_bytes()).hexdigest() != pin:
            raise ValueError("generated fixture requires the exact Llama tokenizer and chat configuration")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def invented_case(earlier, gold):
    context = {EARLIER: list(earlier), GOLD: list(gold), FOIL: ["Other notes had no relevant time or name."]}
    case = {"id": "generated-case", "cohort": "linked", "question": "Which label belonged to this record?",
            "answer": "Cedar", "titles": TITLES,
            "passages": [title + ". " + " ".join(context[title]) for title in TITLES]}
    return case, context


def old_inputs(tokenizer, case):
    texts = [tokenizer.decode(tokenizer.encode(p, add_special_tokens=False, truncation=True, max_length=256))
             for p in case["passages"]]
    archived, rendered = [], []
    for order in (0, 1):
        a, b = (texts[1], texts[2]) if order == 0 else (texts[2], texts[1])
        prompt = ("Select the passage that answers the question. Use earlier evidence to identify the right entity "
                  "when it is available. Reply with A or B.\n\nQuestion: " + case["question"] +
                  "\n\nEarlier passage:\n" + texts[0] + "\n\nPassage A:\n" + a +
                  "\n\nPassage B:\n" + b + "\n\nChoice:")
        wrapped = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                add_generation_prompt=True)
        ids = tokenizer.encode(wrapped, add_special_tokens=False)
        assert ids[:5] == [128000, 128006, 882, 128007, 271]
        assert ids[-5:] == [128009, 128006, 78191, 128007, 271]
        archived.append({"id": case["id"], "cohort": case["cohort"], "expected": order, "ids": ids})
        rendered.append(wrapped)
    return archived, rendered, texts


def check_duplicate_sentences(tokenizer):
    repeated_earlier = "North records point to South Lantern."
    repeated_gold = "The Cedar badge marks the final entry."
    case, context = invented_case((repeated_earlier, repeated_earlier), (repeated_gold, repeated_gold))
    archived, rendered, _ = old_inputs(tokenizer, case)
    tags = tag_hotpot_evidence(tokenizer, case=case, context=context,
                               supporting_facts=((EARLIER, 1), (GOLD, 1)), archived_presentations=archived[::-1])
    for order, (tag, prompt, row) in enumerate(zip(tags, rendered, archived, strict=True)):
        encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        assert encoding["input_ids"] == row["ids"]
        for repeated, mask, coverage in ((repeated_earlier, tag.earlier, tag.earlier_coverage),
                                         (repeated_gold, tag.gold, tag.gold_coverage)):
            all_spans = [match.span() for match in re.finditer(re.escape(repeated), prompt)]
            assert len(all_spans) == 2
            lo, hi = all_spans[1]
            assert tuple(lo <= start < end <= hi for start, end in encoding["offset_mapping"]) == mask
            assert sum(mask) > 0 and coverage.admitted_tokens == sum(mask)
            assert coverage.fully_visible_sentences == 1 and not coverage.missing_author_support
            assert coverage.boundary_tokens_declined > 0
        assert len(tag.gold) == len(tag.earlier) == len(row["ids"])
        assert not any(a and b for a, b in zip(tag.gold, tag.earlier, strict=True))
        assert ("\n\nPassage A:\nSouth Lantern." in prompt) == (order == 0)
    assert tags[0].earlier == tags[1].earlier
    assert tags[0].gold.index(True) < tags[1].gold.index(True)

    missing = tag_hotpot_evidence(tokenizer, case=case, context=context,
                                  supporting_facts=((GOLD, 1),), archived_presentations=archived)
    assert all(tag.earlier_coverage.missing_author_support and not any(tag.earlier) for tag in missing)
    wrong = [archived[0], archived[1] | {"ids": archived[1]["ids"][:-1] + [33]}]
    for roster, tape in ((((EARLIER, 2),), archived), (((GOLD, 1),), wrong)):
        try:
            tag_hotpot_evidence(tokenizer, case=case, context=context,
                                supporting_facts=roster, archived_presentations=tape)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid source or a drifted mirror was accepted")


def check_truncation(tokenizer, *, unicode_edge):
    head = "Cedar was recorded early in the memo."
    visible = "This evidence sentence is visible."
    tail = "A final authored sentence follows the visible edge."
    edge = ("The marked reading is near the edge 🧪 then more content."
            if unicode_edge else "Evidence extends over the cutoff " + ("later " * 24).rstrip() + ".")
    for count in range(210, 260):
        case, context = invented_case(("The North note names South Lantern.",),
                                      (head, " ".join(["spare"] * count), visible, edge, tail))
        source = case["passages"][1]
        clip = tokenizer.decode(tokenizer.encode(source, add_special_tokens=False, truncation=True, max_length=256),
                                clean_up_tokenization_spaces=False)
        incomplete = clip.endswith("\ufffd")
        edge_start = source.index(edge)
        if ((unicode_edge and incomplete and clip[:-1].endswith("edge "))
                or (not unicode_edge and not incomplete and edge_start + 12 <= len(clip) < edge_start + len(edge))):
            break
    else:
        raise AssertionError("generated fixture could not construct the intended native truncation edge")
    archived, rendered, _ = old_inputs(tokenizer, case)
    tags = tag_hotpot_evidence(tokenizer, case=case, context=context,
                               supporting_facts=((EARLIER, 0), (GOLD, 2), (GOLD, 3), (GOLD, 4)),
                               archived_presentations=archived)
    for prompt, tag in zip(rendered, tags, strict=True):
        coverage = tag.gold_coverage
        assert coverage.document_truncated and coverage.clipped_utf8 is unicode_edge
        assert coverage.fully_visible_sentences == coverage.partially_truncated_sentences == 1
        assert coverage.truncated_away_sentences == 1 and not coverage.unaligned_sentences
        assert sum(tag.gold) > 2
        allowed_registrations = ((prompt.index(visible), prompt.index(visible) + len(visible)),
                                 (prompt.index(edge[:12]), prompt.index(edge[:12]) + len(clip.rstrip("\ufffd")) - edge_start))
        encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        assert tag.gold == tuple(
            any(lo <= i < j <= hi for lo, hi in allowed_registrations)
            for i, j in encoding["offset_mapping"]
        )
        for admitted, (i, j) in zip(tag.gold, encoding["offset_mapping"], strict=True):
            if admitted:
                assert "\ufffd" not in prompt[i:j]


class LegacyCleanup:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def decode(self, ids, *, clean_up_tokenization_spaces=True):
        raw = self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        return self.tokenizer.clean_up_tokenization(raw) if clean_up_tokenization_spaces else raw


def check_legacy_cleanup(tokenizer):
    legacy = LegacyCleanup(tokenizer)
    case, context = invented_case(("There is a link to South Lantern .",), ("Cedar , the result, was written !",))
    archived, rendered, texts = old_inputs(legacy, case)
    assert texts[1].endswith("Cedar, the result, was written!")
    tags = tag_hotpot_evidence(legacy, case=case, context=context,
                               supporting_facts=((EARLIER, 0), (GOLD, 0)), archived_presentations=archived)
    for prompt, tag in zip(rendered, tags, strict=True):
        offsets = legacy(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        visible = "Cedar, the result, was written!"
        start = prompt.index(visible)
        assert tag.gold == tuple(start <= i < j <= start + len(visible) for i, j in offsets)
        assert tag.gold_coverage.fully_visible_sentences == 1 and not tag.gold_coverage.unaligned_sentences


class UnknownCleanup(LegacyCleanup):
    def decode(self, ids, *, clean_up_tokenization_spaces=True):
        raw = self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        return raw.replace("provably", "apparently") if clean_up_tokenization_spaces else raw


def check_unknown_cleanup(tokenizer):
    cleanup = UnknownCleanup(tokenizer)
    case, context = invented_case(("South Lantern was listed here.",), ("Cedar was provably written on the card.",))
    archived, _, _ = old_inputs(cleanup, case)
    tags = tag_hotpot_evidence(cleanup, case=case, context=context,
                               supporting_facts=((EARLIER, 0), (GOLD, 0)), archived_presentations=archived)
    assert all(any(tag.earlier) and not any(tag.gold) and tag.gold_coverage.unaligned_sentences == 1 for tag in tags)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    tokenizer = load_tokenizer(parser.parse_args().tokenizer_dir)
    check_duplicate_sentences(tokenizer)
    check_truncation(tokenizer, unicode_edge=False)
    check_truncation(tokenizer, unicode_edge=True)
    check_legacy_cleanup(tokenizer)
    check_unknown_cleanup(tokenizer)
    print("Generated native token parity, duplicated author sentences, truncation, UTF-8 and cleanup cases passed")
