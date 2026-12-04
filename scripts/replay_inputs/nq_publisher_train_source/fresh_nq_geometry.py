"""One-pass, source-only rendering and evidence/sham geometry for full NQ train."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path

from train_annotation import (
    Ineligible, SourceFormatError, alias_count, check_literal_worlds, qualify_annotation,
)


REASONS = (
    "eligible", "annotation_ineligible", "publisher_row_invalid", "native_prompt_width",
    "archive_layout_mismatch", "witness_display_alignment", "no_disjoint_sham_and_donor",
    "partial_display_word", "native_edit_replay", "whole_visible_alias_mismatch",
    "question_receiver_mismatch", "target_continuation_mismatch",
)
ARCHIVED_MODULES = {
    "prepare_kam_nq_evidence_edits": "6f4229b91276966debd6f3138b60a15cc0eeea1c4d0615063e60e5b0523ff999",
    "audit_kam_qasper_open_answer": "68cbdf1c0eabe41deb59fac36e8698d0aada0f77ef4cbce5f9c86d3d222f2371",
    "issue_nq_capsule": "d922289253d429651043eb32ab1bf0789df8ee5912bbcb44ee81df66ff9b3e41",
    "prepare_kam_qasper_sufficiency": "764a060145d35b402de1c7511fa13f805a17b3a9718279407d2eac2ee886742a",
    "audit_kam_natural_data": "be3278f7f3f5e8d096465abaf3b42bb20629779543bdeb65994d761aab764176",
}
HEADER = (128000, 128006, 882, 128007, 271)
SUFFIX = (128009, 128006, 78191, 128007, 271)
LOWER, DIVIDER, UPPER = 2048, 4096, 8128


@dataclass(frozen=True)
class ArchivedHelpers:
    prompt: object
    token_geometry: object
    matched_edit: object
    encode: object
    decode: object
    question_receiver: object
    continuation: object
    rejected: tuple[type[Exception], ...]
    integrity: tuple[type[Exception], ...] = ()
    check_registered_wrapper: bool = True


class Reject(ValueError):
    pass


def demand(condition, category):
    if not condition:
        raise Reject(category)


def load_archived_helpers():
    """Validate the registered source files prior to importing the archived functions."""
    for name, expected in ARCHIVED_MODULES.items():
        spec = find_spec(name)
        if spec is None or spec.origin is None or sha256(Path(spec.origin).read_bytes()).hexdigest() != expected:
            raise ValueError("archived Natural Questions render helper missing or mismatched")
    edit = import_module("prepare_kam_nq_evidence_edits")
    prompt = import_module("audit_kam_qasper_open_answer")
    original = import_module("issue_nq_capsule")
    return ArchivedHelpers(prompt.prompt, edit.token_geometry, edit.matched_edit, original.encode,
                           original.decode, original.question_receiver, original.continuation,
                           (original.Ineligible,), (original.IntegrityError,))


def ids_sha(values):
    return sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def nested_record(row, witness):
    """Translate only the fields required by the old annotation-geometry helper."""
    tokens = row["document_tokens"]
    return {
        "id": str(witness.identity.example_id),
        "document": {
            "title": witness.identity.declared_title,
            "tokens": {"token": [token["token"] for token in tokens],
                       "is_html": [token["html_token"] for token in tokens]},
        },
        "question": {"text": witness.identity.question},
        "annotations": {"long_answer": [{
            "start_token": witness.paragraph.first_token,
            "end_token": witness.paragraph.stop_token,
            "candidate_index": witness.candidate_index,
        }]},
    }


def article_and_offsets(row, witness):
    document = witness.identity.declared_title + "\n\n" + witness.visible_body
    cursor = len(witness.identity.declared_title) + 2
    words = {}
    for i, token in enumerate(row["document_tokens"]):
        if not token["html_token"]:
            end = cursor + len(token["token"])
            demand(document[cursor:end] == token["token"], "archive_layout_mismatch")
            words[i] = (cursor, end)
            cursor = end + 1
    demand(bool(words) and cursor == len(document) + 1, "archive_layout_mismatch")
    return document, words


def local_display_span(span, words):
    selected = [(start, stop) for i, (start, stop) in words.items()
                if span.first_token <= i < span.stop_token]
    demand(bool(selected), "witness_display_alignment")
    return selected[0][0], selected[-1][1]


def display_bytes(article, region):
    lo, hi = region
    return [len(article[:lo].encode("utf-8")), len(article[:hi].encode("utf-8"))]


def overlapping_tokens(offsets, lo, hi):
    matches = [i for i, (a, b) in enumerate(offsets) if b > a and a < hi and lo < b]
    demand(bool(matches) and matches == list(range(matches[0], matches[-1] + 1)),
           "witness_display_alignment")
    covered = set()
    for pos in matches:
        a, b = offsets[pos]
        covered.update(range(max(lo, a), min(hi, b)))
    return (matches[0], matches[-1] + 1), covered


def edit_display(region, offsets, template, origin, article, starts, stops, body_start):
    lo, hi = region
    demand(0 <= lo < hi <= len(offsets), "native_edit_replay")
    spans = offsets[lo:hi]
    demand(all(origin + body_start <= a < b <= origin + len(article) for a, b in spans),
           "partial_display_word")
    begin, end = min(a for a, _ in spans), max(b for _, b in spans)
    part = template[begin:end]
    left, right = len(part) - len(part.lstrip()), len(part.rstrip())
    whole = (begin - origin + left, begin - origin + right)
    demand(whole[0] < whole[1] and whole[0] in starts and whole[1] in stops, "partial_display_word")
    covered = set()
    for a, b in spans:
        covered.update(range(a, b))
    demand(all(i in covered or template[i].isspace() for i in range(begin, end)), "partial_display_word")
    return {
        "prompt_tokens": [lo, hi], "article_characters": [begin - origin, end - origin],
        "article_utf8_bytes": display_bytes(article, (begin - origin, end - origin)),
        "article_complete_word_characters": list(whole),
    }


def observed_span(span, words, article, template, origin, offsets):
    display = local_display_span(span, words)
    prompt_span = tuple(origin + i for i in display)
    region, covered = overlapping_tokens(offsets, *prompt_span)
    demand(all(i in covered or template[i].isspace() for i in range(*prompt_span)),
           "witness_display_alignment")
    return {
        "source": asdict(span), "article_characters": list(display),
        "article_utf8_bytes": display_bytes(article, display), "prompt_tokens": list(region),
    }


def require_installed_edits(intact, views, installed):
    changes = ("removed", "sham")
    require_keys = {"removed", "sham", "donor"}
    demand(set(installed) == require_keys and set(views) == {"ids", *changes} and views["ids"] == intact,
           "native_edit_replay")
    ranges = [range(*installed[k]) for k in ("removed", "sham", "donor")]
    demand(all(r and 0 <= r.start < r.stop <= len(intact) for r in ranges)
           and len(set(map(len, ranges))) == 1
           and len(set().union(*map(set, ranges))) == 3 * len(ranges[0]),
           "native_edit_replay")
    donor = intact[ranges[-1].start:ranges[-1].stop]
    demand(all(intact[r.start:r.stop] != donor for r in ranges[:2]), "native_edit_replay")
    for name, rng in zip(changes, ranges[:2], strict=True):
        expected = intact[:rng.start] + donor + intact[rng.stop:]
        demand(views[name] == expected, "native_edit_replay")


def strip_article(world, decoded, template, article, origin, positions):
    limit = origin + len(article)
    prefix, suffix = template[:origin], template[limit:]
    demand(bool(prefix and suffix) and decoded.startswith(prefix) and decoded.endswith(suffix),
           "native_edit_replay")
    if world != "ids":
        moved = positions["donor"]["article_characters"]
        removed = positions[world]["article_characters"]
        replacement = article[moved[0]:moved[1]]
        expected = prefix + article[:removed[0]] + replacement + article[removed[1]:] + suffix
        demand(decoded == expected, "native_edit_replay")
        # The material inserted into the recipient must retain its lexical boundaries.
        # The visible edge is a separator if either adjacent character is whitespace.
        start, stop = len(prefix) + removed[0], len(prefix) + removed[0] + len(replacement)
        demand((decoded[start - 1].isspace() or decoded[start].isspace())
               and (decoded[stop - 1].isspace() or decoded[stop].isspace()), "partial_display_word")
    else:
        demand(decoded == template, "archive_layout_mismatch")
    return decoded[len(prefix):-len(suffix)]


def _render(row, witness, tokenizer, helpers):
    nested = nested_record(row, witness)
    article, visible_offsets = article_and_offsets(row, witness)
    question = witness.identity.question
    template = helpers.prompt(tokenizer, article, question)
    origin = template.find(article)
    demand(origin >= 0, "archive_layout_mismatch")
    try:
        intact, areas, body = helpers.token_geometry(nested, tokenizer)
        packed, offsets = helpers.encode(tokenizer, template)
    except (AssertionError, ValueError) + helpers.integrity as err:
        raise Reject("archive_layout_mismatch") from err
    demand(isinstance(intact, list) and intact == packed and len(intact) == len(offsets),
           "archive_layout_mismatch")
    if helpers.check_registered_wrapper:
        demand(tuple(intact[:len(HEADER)]) == HEADER and tuple(intact[-len(SUFFIX):]) == SUFFIX,
               "archive_layout_mismatch")
    width = len(intact)
    demand(LOWER < width <= UPPER, "native_prompt_width")
    observed_witness = observed_span(witness.paragraph, visible_offsets, article, template, origin, offsets)
    observed_answer = observed_span(witness.short_answer, visible_offsets, article, template, origin, offsets)
    demand(len(areas) == 1 and tuple(areas[0]) == tuple(observed_witness["prompt_tokens"]),
           "witness_display_alignment")
    projected_words = list(visible_offsets.values())
    starts, stops = (set(values) for values in zip(*projected_words, strict=True))
    body_start = projected_words[0][0]
    answer_start, answer_end = observed_answer["article_characters"]
    demand(alias_count(witness.canonical_alias, article[answer_start:answer_end]) == 1,
           "witness_display_alignment")
    # Keep the archived nomination. Replace its legacy whole-prompt normalization
    # with the prospect's prospectively fixed whole-visible-article alias check.
    decision, edited = helpers.matched_edit(tokenizer, intact, areas, body, ())
    demand(decision == "eligible" and edited is not None, "no_disjoint_sham_and_donor")
    demand(len(edited["edit_ranges"]) == 1, "native_edit_replay")
    installed = edited["edit_ranges"][0]
    views = edited["views"]
    require_installed_edits(intact, views, installed)
    demand(tuple(installed["removed"]) == tuple(areas[0]), "native_edit_replay")
    geometry = {name: edit_display(region, offsets, template, origin, article, starts, stops, body_start)
                for name, region in installed.items()}
    demand(geometry["removed"]["article_complete_word_characters"] == observed_witness["article_characters"],
           "witness_display_alignment")
    observed = [strip_article(name, helpers.decode(tokenizer, views[name]), template, article, origin, geometry)
                for name in ("ids", "removed", "sham")]
    demand(check_literal_worlds(witness.canonical_alias, *observed), "whole_visible_alias_mismatch")

    try:
        question_first, receiver = helpers.question_receiver(template, article, question, offsets, [installed])
    except helpers.rejected + helpers.integrity as err:
        raise Reject("question_receiver_mismatch") from err
    demand(all(view[question_first:] == intact[question_first:] for view in views.values())
           and all(high <= question_first for _, high in installed.values()), "question_receiver_mismatch")
    try:
        target = helpers.continuation(tokenizer, template, intact, witness.raw_answer)
    except helpers.rejected + helpers.integrity as err:
        raise Reject("target_continuation_mismatch") from err
    demand(isinstance(target, list) and 1 <= len(target) <= 32 and width + len(target) <= 8192,
           "target_continuation_mismatch")
    if helpers.check_registered_wrapper:
        demand(all(type(word) is int and 0 <= word < 128000 for word in target),
               "target_continuation_mismatch")
    by_world = {("intact" if name == "ids" else name): view for name, view in views.items()}
    return {
        "example_id": str(witness.identity.example_id),
        "band": "2k-4k" if width <= DIVIDER else "4k-8k",
        "prompt_width": width,
        "receiver": receiver,
        "views": by_world,
        "views_sha256": {name: ids_sha(view) for name, view in by_world.items()},
        "target": target,
        "target_sha256": ids_sha(target),
        "geometry": {
            "article_length_characters": len(article),
            "article_length_utf8_bytes": len(article.encode("utf-8")),
            "article_prompt_character_origin": origin,
            "source_long_answer_candidate": witness.candidate_index,
            "source_long_answer_top_level": witness.candidate_top_level,
            "annotated_witness": observed_witness,
            "annotated_answer": observed_answer,
            "edits_relative_to_intact_article": geometry,
            "question_first_prompt_token": question_first,
            "canonical_visible_alias_counts": [1, 0, 1],
        },
    }


def render_candidate(row, tokenizer, helpers, *, witness=None):
    """Return a coarse reason and optional strictly owner-local result.

    The tokenizer must be independently authenticated before callers load it.
    An optional witness must be the result of qualifying this exact row.
    """
    try:
        audited = qualify_annotation(row) if witness is None else witness
        demand(audited.identity.example_id == row["example_id"], "publisher_row_invalid")
        result = _render(row, audited, tokenizer, helpers)
    except Ineligible:
        return "annotation_ineligible", None
    except SourceFormatError:
        return "publisher_row_invalid", None
    except Reject as err:
        return str(err), None
    return "eligible", result
