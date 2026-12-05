"""Build stock, bridge-link redaction and same-dose sham in both option orders."""

from hashlib import sha256
import hmac
import re

from tag_hotpot_evidence import (
    ROLES, _decode_document, _render, _visible_support, tag_hotpot_evidence,
)

STUDY = "kam-hotpot-bridge-redaction-v1"
TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
OPTION = (32, 33)
MASK = 4696
CONDITIONS = ("stock", "link", "sham")


class SourceIneligible(ValueError):
    """The frozen intervention geometry cannot be issued for this family."""


def mentions(term, text):
    return tuple(match.span() for match in re.finditer(
        r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.IGNORECASE))


def overlaps(begin, end, lo, hi):
    return begin < end and lo < end and begin < hi and lo < hi


def source_geometry(tokenizer, case, context, facts, archived):
    tagged = tag_hotpot_evidence(tokenizer, case=case, context=context, supporting_facts=facts,
                                 archived_presentations=archived)
    documents = {role: _decode_document(tokenizer, text)
                 for role, text in zip(ROLES, case["passages"], strict=True)}
    earlier = documents["earlier"]
    literal = case["titles"][1]
    target = mentions(literal, earlier.text)
    if len(target) != 1 or mentions(literal, case["question"]):
        raise SourceIneligible("exactly one displayed bridge mention absent from the question is required")
    title = case["titles"][0]
    ranges, position = [], len(title)+2
    for sentence in context[title]:
        ranges.append((position, position+len(sentence)))
        position += len(sentence)+1
    source_support = [ranges[i] for doc, i in facts if doc == title]
    visible, _ = _visible_support(earlier, source_support)
    span, = target
    if not any(lo <= span[0] and span[1] <= hi for lo, hi in visible):
        raise SourceIneligible("the unique bridge mention must belong to visible author evidence")
    visible_title, _ = _visible_support(earlier, ((0, len(title)+1),))
    eligible = []
    for interval in ranges:
        rendered, coverage = _visible_support(earlier, (interval,))
        if coverage["full"] == 1:
            eligible.extend(rendered)
    protected_terms = (case["answer"], *case["titles"])
    protected = [*visible_title, *visible, *(match for term in protected_terms if term
                                               for match in mentions(term, earlier.text))]
    saved = {item["expected"]: item["ids"] for item in archived}
    views = []
    for order in range(2):
        body, starts = _render(case, documents, order)
        wrap = tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                             add_generation_prompt=True)
        origin = wrap.index(body) + starts["earlier"]
        encoding = tokenizer(wrap, add_special_tokens=False, return_offsets_mapping=True)
        tokens = tuple(encoding["input_ids"])
        if tokens != tuple(saved[order]):
            raise ValueError("original option presentation changed")
        local = tuple((lo-origin, hi-origin) for lo, hi in encoding["offset_mapping"])
        link = tuple(i for i, (lo, hi) in enumerate(local) if overlaps(lo, hi, *span))
        if not link or link != tuple(range(link[0], link[-1]+1)) or not all(tagged[order].earlier[i] for i in link):
            raise SourceIneligible("the complete bridge mention must map to contiguous author-supported tokens")
        for i in link:
            lo, hi = local[i]
            extra = earlier.text[lo:min(hi, span[0])] if lo < span[0] else ""
            extra += earlier.text[max(lo, span[1]):hi] if hi > span[1] else ""
            if lo < 0 or hi > len(earlier.text) or any(not char.isspace() for char in extra):
                raise SourceIneligible("link token crosses into other text")
        visible_chars = {j for i in link for j in range(max(local[i][0], span[0]), min(local[i][1], span[1]))}
        if visible_chars != set(range(*span)):
            raise SourceIneligible("link tokens omit displayed mention characters")

        count = len(link)
        candidates = []
        for begin in range(len(local)-count+1):
            stop = begin+count
            intervals = local[begin:stop]
            lo, hi = intervals[0][0], intervals[-1][1]
            if (any(start >= end for start, end in intervals)
                    or not any(a <= lo < hi <= b for a, b in eligible)
                    or any(overlaps(lo, hi, *excluded) for excluded in protected)
                    or not any(char.isalnum() for char in earlier.text[lo:hi])
                    or MASK in tokens[begin:stop]):
                continue
            # Avoid splitting an alphanumeric word at either sham boundary.
            if ((lo > 0 and earlier.text[lo-1:lo+1].isalnum())
                    or (hi < len(earlier.text) and earlier.text[hi-1:hi+1].isalnum())):
                continue
            candidates.append(begin)
        if not candidates or MASK in [tokens[i] for i in link]:
            raise SourceIneligible("no unannotated same-article sham of the same width")
        start = min(candidates, key=lambda i: (abs(i-link[0]), i))
        views.append((tokens, link, tuple(range(start, start+count))))
    stock0, link, sham = views[0]
    stock1, link1, sham1 = views[1]
    end = max(link[-1], sham[-1])+1
    if link != link1 or sham != sham1 or stock0[:end] != stock1[:end] or set(link) & set(sham):
        raise ValueError("the identical early intervention must occur before both option presentations")
    return views


def replace(tokens, positions):
    replaced = list(tokens)
    for index in positions:
        replaced[index] = MASK
    if tuple(i for i, (before, after) in enumerate(zip(tokens, replaced, strict=True)) if before != after) != positions:
        raise ValueError("represented edit differs from its registered token positions")
    return replaced


def blind_rows(tokenizer, case, context, facts, archived, secret):
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("exact 32-byte owner role key required")
    if (tokenizer.encode(" …", add_special_tokens=False) != [MASK]
            or tuple(tuple(tokenizer.encode(letter, add_special_tokens=False)) for letter in ("A", "B"))
            != tuple((token,) for token in OPTION)):
        raise ValueError("wrong Llama token ABI")
    if case["cohort"] not in ("linked", "unlinked"):
        raise ValueError("expected the original native link cohorts")
    views = source_geometry(tokenizer, case, context, facts, archived)
    worker, owner = [], []
    family = hmac.new(secret, f"{STUDY}:family:{case['id']}".encode(), sha256).hexdigest()
    for order, (stock, link, sham) in enumerate(views):
        conditions = (list(stock), replace(stock, link), replace(stock, sham))
        for name, tokens in zip(CONDITIONS, conditions, strict=True):
            opaque = hmac.new(secret, f"{STUDY}:view:{family}:{order}:{name}".encode(), sha256).hexdigest()
            worker.append({"id": opaque, "input_ids": tokens})
            owner.append({"id": opaque, "family": family, "condition": name, "gold_slot": order, "cohort": case["cohort"]})
    _, link, sham = views[0]
    return sorted(worker, key=lambda row: row["id"]), sorted(owner, key=lambda row: row["id"]), {
        "tokens_redacted": len(link), "sham_distance": abs(link[0]-sham[0]),
    }
