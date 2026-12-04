"""Tag fixed HotpotQA evidence and foil spans on the reused development archive."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

import qualify_evidence_token_masks as custody
import tag_hotpot_evidence as provenance


STUDY = "kam-hotpot-forward-development-exact-spans-v1"
BUNDLE = "development-spans"
SAFE = "development-spans.safe.json"
PRIVATE = "development-spans.private.json"
ROLE_NAMES = ("gold", "foil")
MIN_TOKENS = 4
SLOT_TERMS = ("Passage A", "Passage B", "Option A", "Option B", "Choice:")
CUSTODY_SHA256 = "30590bc27e4243b3fc322f549cc83245a972eafebdac113d209a385cebf3fa27"
TAGGER_SHA256 = "a1fc4d80a81b1585675bc6665aa6b1fa033433b660c68fd5fde89c6c83d506ca"
PROTOCOL_SHA256 = "eff0aa484869c6f59974498b69b7c6fba3530508f8dc6d703ac401f07ca02eaf"
WORDS = re.compile(r"\w+")


@dataclass(frozen=True)
class SpanAudit:
    status: str
    boundary_tokens_declined: int = 0
    mention_tokens_declined: int = 0
    special_tokens_declined: int = 0
    usable_tokens_both_orders: int = 0


@dataclass(frozen=True)
class PairSpans:
    positions: tuple[dict, dict]
    audits: dict

    @property
    def admitted(self):
        return all(result.status == "accepted" for result in self.audits.values())


def normalized_words(text):
    return WORDS.findall(unicodedata.normalize("NFKC", text).casefold().replace("_", " "))


def literal(term, text):
    return re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.IGNORECASE)


def choose_source_sentences(case, context, supporting_facts):
    earlier, gold, foil = case["titles"]
    annotated = set()
    for title, index in supporting_facts:
        if title not in (earlier, gold) or type(index) is not int or not 0 <= index < len(context[title]):
            raise ValueError("publisher support annotation escaped the two original evidence documents")
        if title == gold:
            annotated.add(index)
    evidence = next((i for i in sorted(annotated) if any(literal(case["answer"], context[gold][i]))), None)
    question_words = set(normalized_words(case["question"]))
    foil_index = max(range(len(context[foil])), key=lambda i: len(question_words.intersection(normalized_words(context[foil][i]))),
                     default=None)
    return {"gold": evidence, "foil": foil_index}


def blocked_mentions(text, terms):
    # Pair exact footprint matching with conservative normalized word-sequence
    # matching. Expanded parts of one input word inherit its entire footprint.
    positions, start = [], None
    for i, character in enumerate(text + " "):
        if WORDS.fullmatch(character) or (start is not None and unicodedata.category(character).startswith("M")):
            if start is None:
                start = i
        elif start is not None:
            positions.extend((word, start, i) for word in normalized_words(text[start:i]))
            start = None
    words = [part[0] for part in positions]
    blocked = set()
    for term in terms:
        blocked.update(match.span() for match in literal(term, text))
        term_words = normalized_words(term)
        if term_words:
            width = len(term_words)
            for start in range(len(words) - width + 1):
                if words[start:start + width] == term_words:
                    blocked.add((positions[start][1], positions[start + width - 1][2]))
    return blocked


def source_window(document, bound, serialized, terms):
    visible, counts = provenance._visible_support(document, (bound,))
    if counts["full"] != 1:
        status = next(key for key, count in counts.items() if count)
        return status, None
    (lo, hi), = visible
    start, end = bound
    raw_blocks = blocked_mentions(serialized[start:end], terms)
    rendered_blocks = blocked_mentions(document.text[lo:hi], terms)
    blocked = {i for a, b in rendered_blocks for i in range(lo + a, lo + b)}
    blocked.update(i for i in range(lo, hi) if document.origins[i] is None or any(
        a + start <= document.origins[i] < b + start for a, b in raw_blocks))
    return "visible", (lo, hi, blocked)


def order_spans(tokenizer, case, documents, orders):
    results = []
    for order in (0, 1):
        body, placement = provenance._render(case, documents, order)
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                                  add_generation_prompt=True)
        if not isinstance(rendered, str) or rendered.count(body) != 1:
            raise ValueError("the native chat template changed the unique prompt body")
        encoding = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = tuple(encoding["input_ids"]), encoding["offset_mapping"]
        if ids != orders[order] or len(offsets) != len(ids) or any(not 0 <= a <= b <= len(rendered) for a, b in offsets):
            raise ValueError("full represented prompt words or original-coordinate offsets differ from the archive")
        origin = rendered.index(body)
        results.append((ids, offsets, {role: origin + start for role, start in placement.items()}))
    return results


def tokens_in_window(role, order, window, special_ids):
    ids, offsets, placements = order
    origin = placements[role]
    lo, hi, blocked = window
    locations, fingerprints, exclusions = [], [], Counter()
    for index, (start, end) in enumerate(offsets):
        a, b = start - origin, end - origin
        if not (a < b and a < hi and b > lo):
            continue
        if a < lo or b > hi:
            exclusions["boundary"] += 1
        elif any(i in blocked for i in range(a, b)):
            exclusions["mention"] += 1
        elif ids[index] in special_ids:
            exclusions["special"] += 1
        else:
            if index >= len(ids) - 1:
                raise ValueError("admitted evidence or foil is outside the causal key prefix")
            locations.append(index)
            fingerprints.append((ids[index], a, b))
    return tuple(locations), tuple(fingerprints), exclusions


def tag_pair(tokenizer, case, context, supporting_facts, archived_presentations):
    if not tokenizer.is_fast or tokenizer.truncation_side != "right":
        raise ValueError("the pinned offset-capable right-truncating tokenizer is required")
    titles = case["titles"]
    if (not case["answer"] or len(titles) != 3 or len(set(titles)) != 3
            or any(title not in context or any(type(s) is not str for s in context[title]) for title in titles)):
        raise ValueError("publisher documents or the archived answer have invalid structure")
    serialized, bounds, docs = {}, {}, {}
    for role, title in zip(provenance.ROLES, titles, strict=True):
        serialized[role], bounds[role] = provenance._joined_document(title, context[title])
        docs[role] = provenance._decode_document(tokenizer, serialized[role])
    if tuple(serialized.values()) != tuple(case["passages"]):
        raise ValueError("publisher documents do not serialize to the archived passage bytes")
    if not any(literal(titles[1], docs["earlier"].text)) or not any(literal(case["answer"], docs["gold"].text)):
        raise ValueError("the archived rendered endpoint or answer-presence guard changed")
    order_data = order_spans(tokenizer, case, docs, provenance._archive_orders(case, archived_presentations))
    chosen = choose_source_sentences(case, context, supporting_facts)
    terms = (case["answer"], *titles, *SLOT_TERMS)
    special_ids = set(tokenizer.all_special_ids)
    paired, audits = ({}, {}), {}
    for role in ROLE_NAMES:
        where = chosen[role]
        if where is None:
            audits[role] = SpanAudit("missing_selected_sentence")
            continue
        status, window = source_window(docs[role], bounds[role][where], serialized[role], terms)
        if window is None:
            audits[role] = SpanAudit(status)
            continue
        first, second = (tokens_in_window(role, row, window, special_ids) for row in order_data)
        excluded = first[2] + second[2]
        max_count = min(len(first[0]), len(second[0]))
        if first[1] != second[1]:
            status = "mirror_tokens_or_offsets_differ"
        elif max_count < MIN_TOKENS:
            status = "too_few_clean_tokens"
        else:
            status = "accepted"
            paired[0][role], paired[1][role] = first[0], second[0]
        audits[role] = SpanAudit(status, excluded["boundary"], excluded["mention"], excluded["special"],
                                len(first[0]) + len(second[0]))
    if any(audit.status != "accepted" for audit in audits.values()):
        paired = ({role: () for role in ROLE_NAMES}, {role: () for role in ROLE_NAMES})
    elif any(not set(mask["gold"]).isdisjoint(mask["foil"]) for mask in paired):
        raise ValueError("gold and foil token spans overlap in one native mirror")
    return PairSpans(paired, audits)


def make_masks(tokenizer, cases, pairs, native, n):
    records = [None] * n
    counts = {cohort: {"questions": 0, "accepted_both_orders": 0, "by_role": {role: Counter() for role in ROLE_NAMES}}
              for cohort in ("all", *custody.COHORTS)}
    for identifier, case in cases.items():
        context, facts = native[identifier]
        indexed = [pairs[identifier][order] for order in (0, 1)]
        tagged = tag_pair(tokenizer, case, context, facts, [row for _, row in indexed])
        for (ordinal, row), positions in zip(indexed, tagged.positions, strict=True):
            if not 0 <= ordinal < n or records[ordinal] is not None:
                raise ValueError("a native ordinal is absent or repeated")
            ids = row["ids"]
            records[ordinal] = {"ordinal": ordinal, "token_count": len(ids), "token_sha256": custody.token_sha256(ids),
                                **{role: list(positions[role]) for role in ROLE_NAMES}}
        for cohort in ("all", case["cohort"]):
            row = counts[cohort]
            row["questions"] += 1
            row["accepted_both_orders"] += tagged.admitted
            for role, audit in tagged.audits.items():
                target = row["by_role"][role]
                target[audit.status] += 1
                for key in ("boundary_tokens_declined", "mention_tokens_declined", "special_tokens_declined"):
                    target[key] += getattr(audit, key)
                if tagged.admitted:
                    target["accepted_tokens_both_orders"] += audit.usable_tokens_both_orders
    if any(row is None for row in records):
        raise ValueError("some archived native presentation ordinals were omitted")
    return {"study": STUDY, "records": records}, counts


def file_pin(path, expected):
    with custody.open_regular(path) as handle:
        if sha256(handle.read()).hexdigest() != expected:
            raise ValueError("a frozen development-span source dependency or protocol changed")


def qualify(args):
    file_pin(Path(custody.__file__), CUSTODY_SHA256)
    file_pin(Path(provenance.__file__), TAGGER_SHA256)
    protocol_path, protocol_pin = args.protocol
    if protocol_pin != PROTOCOL_SHA256:
        raise ValueError("the independently frozen development protocol commitment is required")
    file_pin(Path(protocol_path), PROTOCOL_SHA256)
    custody.owner_dir(args.out)
    lock = args.out / ".development-spans.lock"
    custody.owner_write(lock, b"")
    try:
        if set(args.out.iterdir()) != {lock}:
            raise ValueError("owner output must initially be empty")
        pins = custody.FROZEN
        cases, pairs, n = custody.authenticate_archives(args.work, pins, 96)
        with TemporaryDirectory(prefix="kam-hotpot-development-span-assets-") as folder:
            assets = Path(folder)
            source = tuple(assets / f"publisher-{i}.parquet" for i in range(2))
            for src, dest, digest in zip(args.publisher_parquet, source, pins.publisher, strict=True):
                custody.snapshot(src, dest, digest, "archived publisher train shard")
            for name, stamp in (("tokenizer.json", pins.tokenizer), ("tokenizer_config.json", pins.tokenizer_config)):
                custody.snapshot(args.tokenizer_dir / name, assets / name, stamp, name)
            native = custody.publisher_cases(source, set(cases), custody.open_parquet)
            masks, counts = make_masks(custody.load_tokenizer(assets), cases, pairs, native, n)
        private = custody.encode(masks) + b"\n"
        report = {"study": STUDY, "protocol_sha256": protocol_pin, "source_sha256": asdict(pins),
                  "custody_code_sha256": CUSTODY_SHA256, "archived_renderer_sha256": TAGGER_SHA256,
                  "span_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "mask_sha256": sha256(private).hexdigest(),
                  "questions": len(cases), "presentations": n, "min_clean_tokens_per_span_per_order": MIN_TOKENS,
                  "by_cohort": counts, "exact_all_archived_prompt_words": True, "admitted_mirror_span_payloads_exact": True,
                  "reused_development_only": True, "held_input_opened": False, "model_scored": False}
        with TemporaryDirectory(prefix=".span-tape-", dir=args.out) as folder:
            stage = Path(folder) / BUNDLE
            stage.mkdir(mode=0o700)
            custody.owner_write(stage / PRIVATE, private)
            custody.owner_write(stage / SAFE, custody.encode(report) + b"\n")
            stage.rename(args.out / BUNDLE)
        return report
    finally:
        lock.unlink()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "tokenizer-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--publisher-parquet", type=Path, action="append", required=True)
    parser.add_argument("--protocol", nargs=2, metavar=("FILE", "SHA256"), required=True)
    args = parser.parse_args()
    if len(args.publisher_parquet) != 2:
        parser.error("provide both registered publisher source shards in manifest order")
    try:
        qualify(args)
    except Exception as error:
        # No tokenizer or dataset exception text from a native row is released.
        parser.exit(1, f"Archived development span provenance stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
