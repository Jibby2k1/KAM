"""Rebuild the archived live-token prompts and tag exact author-support tokens."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re


DOCUMENT_TOKEN_LIMIT = 256
ROLES = ("earlier", "gold", "foil")
PROMPT_PREFIX = ("Select the passage that answers the question. Use earlier evidence to identify the right entity "
                 "when it is available. Reply with A or B.\n\nQuestion: ")
# The legacy Transformers decode cleanup removes only these ASCII spaces.
LEGACY_SPACE_CLEANUPS = (" .", " ?", " !", " ,", " ' ", " n't", " 'm", " 's", " 've", " 're")


@dataclass(frozen=True)
class EvidenceCoverage:
    missing_author_support: bool
    fully_visible_sentences: int
    partially_truncated_sentences: int
    truncated_away_sentences: int
    empty_sentences: int
    unaligned_sentences: int
    boundary_tokens_declined: int
    admitted_tokens: int
    document_truncated: bool
    clipped_utf8: bool


@dataclass(frozen=True)
class TaggedPresentation:
    earlier: tuple[bool, ...]
    gold: tuple[bool, ...]
    earlier_coverage: EvidenceCoverage
    gold_coverage: EvidenceCoverage


@dataclass(frozen=True)
class _Document:
    text: str
    origins: tuple[int | None, ...] | None
    source_prefix_chars: int
    truncated: bool
    clipped_utf8: bool


def _joined_document(title, sentences):
    prefix = title + ". "
    start = len(prefix)
    bounds = []
    for sentence in sentences:
        end = start + len(sentence)
        bounds.append((start, end))
        start = end + 1
    return prefix + " ".join(sentences), tuple(bounds)


def _legacy_cleanup_with_origins(text, origins):
    for literal in LEGACY_SPACE_CLEANUPS:
        cleaned, indices = [], []
        last = 0
        for match in re.finditer(re.escape(literal), text):
            begin, end = match.span()
            cleaned.append(text[last:begin])
            indices.extend(origins[last:begin])
            for character, origin in zip(text[begin:end], origins[begin:end], strict=True):
                if character != " ":
                    cleaned.append(character)
                    indices.append(origin)
            last = end
        cleaned.append(text[last:])
        indices.extend(origins[last:])
        text, origins = "".join(cleaned), tuple(indices)
    return text, origins


def _decode_document(tokenizer, source):
    full_ids = tokenizer.encode(source, add_special_tokens=False)
    token_ids = tokenizer.encode(source, add_special_tokens=False, truncation=True, max_length=DOCUMENT_TOKEN_LIMIT)
    if list(token_ids) != list(full_ids[:DOCUMENT_TOKEN_LIMIT]):
        raise ValueError("the tokenizer changed the archived right-truncation rule")
    text = tokenizer.decode(token_ids)
    plain = tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
    truncated = len(token_ids) < len(full_ids)
    if tokenizer.decode(full_ids, clean_up_tokenization_spaces=False) != source:
        return _Document(text, None, 0, truncated, False)

    prefix = plain
    clipped_utf8 = False
    if not source.startswith(plain):
        if not (truncated and plain.endswith("\ufffd") and source.startswith(plain[:-1])):
            return _Document(text, None, 0, truncated, False)
        # Byte-level BPE can end inside a Unicode codepoint. Never label the
        # emitted replacement character or assume it corresponds to a whole one.
        prefix = plain[:-1]
        clipped_utf8 = True
    origins = tuple(range(len(prefix))) + (None,) * (len(plain) - len(prefix))
    if text != plain:
        cleaned, origins = _legacy_cleanup_with_origins(plain, origins)
        if cleaned != text:
            return _Document(text, None, 0, truncated, clipped_utf8)
    return _Document(text, origins, len(prefix), truncated, clipped_utf8)


def _visible_support(document, source_spans):
    visible, counts = [], dict.fromkeys(("full", "partial", "truncated", "empty", "unaligned"), 0)
    for start, stop in source_spans:
        if start == stop:
            counts["empty"] += 1
            continue
        if document.origins is None:
            counts["unaligned"] += 1
            continue
        contained = [
            index for index, origin in enumerate(document.origins)
            if origin is not None and start <= origin < stop
        ]
        if not contained:
            key = "truncated" if start >= document.source_prefix_chars and document.truncated else "empty"
            counts[key] += 1
            continue
        lo, hi = contained[0], contained[-1] + 1
        if len(contained) != hi - lo:
            counts["unaligned"] += 1
            continue
        counts["full" if stop <= document.source_prefix_chars else "partial"] += 1
        visible.append((lo, hi))
    return tuple(visible), counts


def _archive_orders(case, archived_presentations):
    if len(archived_presentations) != 2:
        raise ValueError("exactly two archived prompt orders are required")
    orders = {}
    for row in archived_presentations:
        order = row["expected"]
        if (row["id"] != case["id"] or row["cohort"] != case["cohort"]
                or type(order) is not int or order not in (0, 1) or order in orders):
            raise ValueError("archived presentation identity, cohort or option order changed")
        ids = row["ids"]
        if not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("invalid archived input token words")
        orders[order] = tuple(ids)
    return orders


def _render(case, documents, order):
    body = PROMPT_PREFIX + case["question"]
    placements = {}
    fields = (("\n\nEarlier passage:\n", "earlier"),
              ("\n\nPassage A:\n", ("gold", "foil")[order]),
              ("\n\nPassage B:\n", ("foil", "gold")[order]))
    for label, role in fields:
        body += label
        placements[role] = len(body)
        body += documents[role].text
    return body + "\n\nChoice:", placements


def _role_mask(offsets, origin, source_spans, document):
    local, counts = _visible_support(document, source_spans)
    spans = tuple((start + origin, stop + origin) for start, stop in local)
    mask = tuple(end > begin and any(lo <= begin and end <= hi for lo, hi in spans) for begin, end in offsets)
    boundary = sum(
        not admitted and begin < end and any(lo < end and begin < hi for lo, hi in spans)
        for (begin, end), admitted in zip(offsets, mask, strict=True)
    )
    audit = EvidenceCoverage(not source_spans, counts["full"], counts["partial"], counts["truncated"],
                             counts["empty"], counts["unaligned"], boundary, sum(mask),
                             document.truncated, document.clipped_utf8)
    return mask, audit


def tag_hotpot_evidence(
    tokenizer,
    *,
    case: Mapping,
    context: Mapping[str, Sequence[str]],
    supporting_facts: Sequence[tuple[str, int]],
    archived_presentations: Sequence[Mapping],
) -> tuple[TaggedPresentation, TaggedPresentation]:
    """Return earlier/gold support masks for original option orders 0 then 1.

    Use the authorized original retrieval row, publisher title-to-sentences
    mapping and (title, sentence index) facts, and both archived input rows.
    The caller authenticates these assets and the original fast tokenizer and
    chat config. We require exact original passages and both final token tapes.
    Labels come from article-relative source intervals, never from a sentence
    substring match. Only wholly enclosed positive-width tokens are admitted.
    The returned objects carry masks and coverage counts without text or IDs.
    """
    if not tokenizer.is_fast or tokenizer.truncation_side != "right":
        raise ValueError("an offset-capable tokenizer with archived right truncation is required")
    orders = _archive_orders(case, archived_presentations)
    titles = case["titles"]
    if (len(titles) != len(ROLES) or any(type(title) is not str or not title for title in titles)
            or len(set(titles)) != len(ROLES)):
        raise ValueError("the original lookup needs distinct earlier, gold and foil titles")
    documents, bounds, serialized = {}, {}, []
    for role, title in zip(ROLES, titles, strict=True):
        if title not in context:
            raise ValueError("an archived document is missing from the publisher context")
        sentences = context[title]
        if (not isinstance(sentences, Sequence) or isinstance(sentences, str)
                or any(type(sentence) is not str for sentence in sentences)):
            raise ValueError("invalid native publisher sentence roster")
        source, bounds[role] = _joined_document(title, sentences)
        serialized.append(source)
        documents[role] = _decode_document(tokenizer, source)
    if tuple(serialized) != tuple(case["passages"]):
        raise ValueError("publisher sentences do not reproduce the archived passage serialization")

    for term, role in ((titles[1], "earlier"), (case["answer"], "gold")):
        if not term or not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)",
                                     documents[role].text, re.IGNORECASE):
            raise ValueError("the original truncated title-link or literal-answer check failed")
    role_by_title = dict(zip(titles[:2], ROLES[:2], strict=True))
    supported = {role: set() for role in role_by_title.values()}
    for title, index in supporting_facts:
        if title not in role_by_title:
            raise ValueError("publisher support label is outside the two archived support documents")
        role = role_by_title[title]
        if type(index) is not int or not 0 <= index < len(bounds[role]):
            raise ValueError("invalid publisher support sentence index")
        supported[role].add(index)
    spans = {role: tuple(bounds[role][i] for i in sorted(indices)) for role, indices in supported.items()}

    result = []
    for order in range(2):
        body, starts = _render(case, documents, order)
        wrapped = tokenizer.apply_chat_template([{"role": "user", "content": body}],
                                                tokenize=False, add_generation_prompt=True)
        if not isinstance(wrapped, str) or wrapped.count(body) != 1:
            raise ValueError("the genuine chat template did not preserve the unique exact prompt body")
        origin = wrapped.index(body)
        encoding = tokenizer(wrapped, add_special_tokens=False, return_offsets_mapping=True)
        if tuple(encoding["input_ids"]) != orders[order]:
            raise ValueError("reconstructed chat input differs from the archived token words")
        offsets = encoding["offset_mapping"]
        if (len(offsets) != len(orders[order])
                or any(not 0 <= begin <= end <= len(wrapped) for begin, end in offsets)):
            raise ValueError("tokenizer supplied invalid original-coordinate offsets")
        earlier, earlier_coverage = _role_mask(offsets, origin + starts["earlier"], spans["earlier"], documents["earlier"])
        gold, gold_coverage = _role_mask(offsets, origin + starts["gold"], spans["gold"], documents["gold"])
        result.append(TaggedPresentation(earlier, gold, earlier_coverage, gold_coverage))
    return result[0], result[1]
