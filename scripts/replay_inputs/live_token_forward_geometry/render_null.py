"""Source-only three-document rendering and same-article null feasibility."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import development_spans as spans
import qualify_evidence_token_masks as custody
import tag_hotpot_evidence as renderer


RENDER_PASS_REASONS = frozenset(("no_matched_same_article_null", "matched_null"))
REASONS = RENDER_PASS_REASONS | {
    "earlier_provenance_unaligned", "missing_visible_bridge_link", "missing_visible_linked_foil_link",
    "gold_no_answer_annotation", "foil_no_lexical_sentence", "foil_answer_alias",
} | {f"{role}_{status}" for role in ("gold", "foil")
     for status in ("empty", "unaligned", "partial", "truncated", "mirror_mismatch", "too_few_tokens")}
ANSWER_LETTERS = ([32], [33])
LLAMA_HEADER = [128000, 128006, 882, 128007, 271]
LLAMA_SUFFIX = [128009, 128006, 78191, 128007, 271]


@dataclass(frozen=True)
class Qualification:
    render_pass: bool
    null_pass: bool
    reason: str
    gold_tokens: int | None = None
    foil_tokens: int | None = None
    null_tokens: int | None = None
    null_token_count_gap: int | None = None
    null_question_overlap_gap: int | None = None
    null_source_index_gap: int | None = None
    null_rendered_token_gap: int | None = None
    eligible_null_candidates: int | None = None


def load_tokenizer(path):
    path = Path(path)
    for filename, pin in (("tokenizer.json", custody.FROZEN.tokenizer), ("tokenizer_config.json", custody.FROZEN.tokenizer_config)):
        with custody.open_regular(path / filename) as handle:
            if sha256(handle.read()).hexdigest() != pin:
                raise ValueError("the source qualification requires the pinned Llama tokenizer and chat configuration")
    tokenizer = custody.load_tokenizer(path)
    if (not tokenizer.is_fast or tokenizer.truncation_side != "right"
            or tuple(tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")) != ANSWER_LETTERS):
        raise ValueError("the original right-truncating Llama tokenizer and A/B tokens are required")
    return tokenizer


def outcome(reason, gold=None, foil=None, **null):
    if reason not in REASONS:
        raise ValueError("unregistered source-qualification status")
    return Qualification(reason in RENDER_PASS_REASONS, reason == "matched_null", reason, gold, foil, **null)


def lexical_terms(text, aliases):
    """Normalize lexical words after removing literal or normalized answer aliases."""
    cuts = spans.blocked_mentions(text, aliases)
    clean = "".join(" " if any(a <= i < b for a, b in cuts) else character for i, character in enumerate(text))
    return set(spans.normalized_words(clean))


def first_spans(row, context, titles, aliases):
    earlier, gold, foil = titles
    annotated = set()
    for title, index in row["supporting_facts"]:
        if (title not in (earlier, gold) or type(index) is not int or not 0 <= index < len(context[title])):
            raise ValueError("the original two-document author annotation has changed")
        if title == gold:
            annotated.add(index)
    gold_index = next((index for index in sorted(annotated)
                       if any(spans.literal(row["answer"].strip(), context[gold][index]))), None)
    question = lexical_terms(row["question"], aliases)
    foil_index = max(range(len(context[foil])),
                     key=lambda index: len(question & lexical_terms(context[foil][index], aliases)), default=None)
    return gold_index, foil_index, annotated, question


def visible_body_link(document, source, body_start, title):
    """Bind an exact rendered mention to a complete matching source-body interval."""
    if document.origins is None:
        return False
    authored = {(body_start + match.start(), body_start + match.end())
                for match in spans.literal(title, source[body_start:])}
    for match in spans.literal(title, document.text):
        a, b = match.span()
        origin = document.origins[a:b]
        if (origin and origin[0] is not None and origin[-1] is not None
                and (origin[0], origin[-1] + 1) in authored
                and origin == tuple(range(origin[0], origin[-1] + 1))):
            return True
    return False


def independent_order_tokens(tokenizer, case, documents):
    """Reconstruct the literal archived renderer independently of the offset helper."""
    earlier, gold, foil = (documents[role].text for role in renderer.ROLES)
    orders = {}
    for order, (a, b) in enumerate(((gold, foil), (foil, gold))):
        body = (renderer.PROMPT_PREFIX + case["question"] + "\n\nEarlier passage:\n" + earlier
                + "\n\nPassage A:\n" + a + "\n\nPassage B:\n" + b + "\n\nChoice:")
        wrapped = tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                                add_generation_prompt=True)
        ids = list(tokenizer.encode(wrapped, add_special_tokens=False))
        if ids[:5] != LLAMA_HEADER or ids[-5:] != LLAMA_SUFFIX:
            raise ValueError("native Llama wrapper changed from the archived renderer")
        orders[order] = tuple(ids)
    return orders


def span_geometry(role, index, bounds, serialized, documents, orders, blocked_terms, special):
    status, window = spans.source_window(documents[role], bounds[role][index], serialized[role], blocked_terms)
    if window is None:
        return status, None
    first, second = (spans.tokens_in_window(role, order, window, special) for order in orders)
    if first[1] != second[1]:
        return "mirror_mismatch", None
    if len(first[0]) < spans.MIN_TOKENS:
        return "too_few_tokens", None
    return "accepted", tuple(row[0] for row in (first, second))


def visible_sentence(document, bound):
    visible, counts = renderer._visible_support(document, (bound,))
    if counts["full"] != 1:
        raise ValueError("selected sentence provenance changed after native token admission")
    (begin, end), = visible
    return document.text[begin:end]


def choose_null(context, title, aliases, annotated, gold_index, gold_offsets, question, make_geometry, rendered_sentence):
    sentences = context[title]
    author_bodies = {tuple(spans.normalized_words(sentences[i])) for i in annotated}
    n_gold = len(gold_offsets[0])
    overlap = len(question & lexical_terms(sentences[gold_index], aliases))
    possible = []
    for index, sentence in enumerate(sentences):
        if (index in annotated or tuple(spans.normalized_words(sentence)) in author_bodies
                or spans.blocked_mentions(sentence, aliases)):
            continue
        status, positions = make_geometry("gold", index)
        if status != "accepted" or spans.blocked_mentions(rendered_sentence(index), aliases):
            continue
        if any(not set(a).isdisjoint(b) for a, b in zip(gold_offsets, positions, strict=True)):
            raise ValueError("distinct source sentences share an admitted gold/null token index")
        count = len(positions[0])
        lexical = len(question & lexical_terms(sentence, aliases))
        rank = (abs(count - n_gold), abs(lexical - overlap), abs(index - gold_index), index)
        rendered_gap = abs(gold_offsets[0][0] - positions[0][0])
        possible.append((rank, count, rendered_gap))
    if not possible:
        return None
    rank, count, rendered_gap = min(possible)
    return {"null_tokens": count, "null_token_count_gap": rank[0], "null_question_overlap_gap": rank[1],
            "null_source_index_gap": rank[2], "null_rendered_token_gap": rendered_gap,
            "eligible_null_candidates": len(possible)}


def qualify(tokenizer, native_row, selected_titles, cohort):
    """Return aggregate-safe status and optional counts for one supplied source case."""
    if not tokenizer.is_fast or tokenizer.truncation_side != "right":
        raise ValueError("an offset-capable right-truncating tokenizer is required")
    if cohort not in ("linked", "unlinked") or len(selected_titles) != 3 or len(set(selected_titles)) != 3:
        raise ValueError("invalid fixed source cohort or selected document roles")
    # The archived selector resolves repeated publisher titles by their last occurrence.
    context = dict(native_row["context"])
    if (not native_row["answer"].strip()
            or any(title not in context or not context[title] or any(type(s) is not str for s in context[title])
                   for title in selected_titles)):
        raise ValueError("invalid normalized publisher text or role schema")
    earlier, gold, foil = selected_titles
    aliases = tuple(dict.fromkeys((native_row["answer"].strip(), *native_row.get("answer_aliases", ()))))
    if any(type(value) is not str or not value.strip() for value in aliases):
        raise ValueError("invalid source answer-alias authority")
    gold_idx, foil_idx, annotated, question = first_spans(native_row, context, selected_titles, aliases)
    case = {"question": native_row["question"]}
    serialized, bounds, documents = {}, {}, {}
    for role, title in zip(renderer.ROLES, selected_titles, strict=True):
        serialized[role], bounds[role] = renderer._joined_document(title, context[title])
        documents[role] = renderer._decode_document(tokenizer, serialized[role])
    if documents["earlier"].origins is None:
        return outcome("earlier_provenance_unaligned")
    body = bounds["earlier"][0][0]
    if not visible_body_link(documents["earlier"], serialized["earlier"], body, gold):
        return outcome("missing_visible_bridge_link")
    if cohort == "linked" and not visible_body_link(documents["earlier"], serialized["earlier"], body, foil):
        return outcome("missing_visible_linked_foil_link")
    if gold_idx is None:
        return outcome("gold_no_answer_annotation")
    if foil_idx is None:
        return outcome("foil_no_lexical_sentence")
    if spans.blocked_mentions(context[foil][foil_idx], aliases):
        return outcome("foil_answer_alias")

    order_words = independent_order_tokens(tokenizer, case, documents)
    orders = spans.order_spans(tokenizer, case, documents, order_words)
    blocked = (*aliases, *selected_titles, *spans.SLOT_TERMS)
    special = set(tokenizer.all_special_ids)

    def make_geometry(role, index):
        return span_geometry(role, index, bounds, serialized, documents, orders, blocked, special)

    status, gold_offsets = make_geometry("gold", gold_idx)
    if status != "accepted":
        return outcome(f"gold_{status}")
    status, foil_offsets = make_geometry("foil", foil_idx)
    if status != "accepted":
        return outcome(f"foil_{status}", len(gold_offsets[0]))
    if spans.blocked_mentions(visible_sentence(documents["foil"], bounds["foil"][foil_idx]), aliases):
        return outcome("foil_answer_alias", len(gold_offsets[0]))

    def rendered_sentence(index):
        return visible_sentence(documents["gold"], bounds["gold"][index])

    selected = choose_null(context, gold, aliases, annotated, gold_idx, gold_offsets, question, make_geometry, rendered_sentence)
    gold_count, foil_count = len(gold_offsets[0]), len(foil_offsets[0])
    if selected is None:
        return outcome("no_matched_same_article_null", gold_count, foil_count, eligible_null_candidates=0)
    return outcome("matched_null", gold_count, foil_count, **selected)
