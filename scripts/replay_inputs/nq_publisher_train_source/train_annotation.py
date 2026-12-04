"""Strict source-only parser for the ordinary-prose subset of Google NQ v1.0 train."""
from dataclasses import dataclass
from html import unescape
import json
import re
from unicodedata import normalize as unicode_normalize
from urllib.parse import parse_qs, unquote, urlsplit


class SourceFormatError(ValueError):
    """Unexpected publisher format or conflicting exact source coordinates."""


class Ineligible(ValueError):
    """Well-formed source outside the registered literal geometry subset."""


FIELDS = {"example_id", "document_title", "document_url", "document_html", "document_tokens",
          "question_text", "question_tokens", "long_answer_candidates", "annotations"}
COORDINATES = ("start_token", "end_token", "start_byte", "end_byte")
INLINE_TAGS = frozenset("a abbr b bdi bdo br cite em i mark q s small span strong sub sup time u wbr".split())
WIKI_HOSTS = {"en.wikipedia.org", "en.m.wikipedia.org", "www.wikipedia.org", "wikipedia.org"}
TAG = re.compile(r"<(/?)([a-z][a-z0-9:-]*)(?=[\s/>]).*>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class Identity:
    example_id: int
    declared_title: str
    title_keys: tuple[str, ...]
    revision: int | None
    question: str
    normalized_question: str


@dataclass(frozen=True)
class Span:
    first_token: int
    stop_token: int
    first_byte: int
    stop_byte: int
    first_character: int
    stop_character: int


@dataclass(frozen=True)
class Witness:
    identity: Identity
    candidate_index: int
    candidate_top_level: bool
    paragraph: Span
    short_answer: Span
    raw_answer: str
    canonical_alias: tuple[str, ...]
    visible_body: str


def require(condition, reason):
    if not condition:
        raise SourceFormatError(reason)


def title_key(value):
    return " ".join(unicode_normalize("NFKC", unescape(value)).casefold().replace("_", " ").split())


def surface(value):
    return " ".join(unicode_normalize("NFKC", unescape(value)).split())


def words(value):
    return tuple(re.findall(r"\w+", surface(value).casefold()))


def parse_jsonl_line(line):
    def pairs(entries):
        result = dict(entries)
        require(len(result) == len(entries), "duplicate JSON field")
        return result

    def nonfinite(_):
        raise SourceFormatError("non-finite JSON constant")

    try:
        result = json.loads(line.decode("utf-8"), object_pairs_hook=pairs, parse_constant=nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        raise SourceFormatError("invalid UTF-8 JSONL record") from None
    require(type(result) is dict and FIELDS <= result.keys(), "missing full-format source fields")
    return result


def parse_identity(row):
    require(type(row) is dict and FIELDS <= row.keys(), "missing full-format source fields")
    key, title, question, url = (row[k] for k in ("example_id", "document_title", "question_text", "document_url"))
    require(type(key) is int and all(type(v) is str and v.strip() for v in (title, question, url)),
            "invalid publisher identity fields")
    require(type(row["question_tokens"]) is list and bool(row["question_tokens"])
            and all(type(v) is str and v for v in row["question_tokens"]), "invalid question token list")
    try:
        parsed = urlsplit(url.replace("&amp;", "&"))
        parameters = parse_qs(parsed.query, keep_blank_values=True, errors="strict")
        require(parsed.scheme in {"http", "https"} and parsed.hostname in WIKI_HOSTS
                and parsed.username is None and parsed.password is None and parsed.port is None,
                "unsupported Wikipedia URL authority")
        require(not re.search(r"%(?![0-9a-fA-F]{2})", parsed.path + parsed.query), "invalid URL encoding")
        if parsed.path.startswith("/wiki/"):
            url_title = unquote(parsed.path[len("/wiki/"):], errors="strict")
            require("title" not in parameters, "ambiguous Wikipedia title")
        else:
            require(parsed.path in {"/w/index.php", "//w/index.php", "/index.php"} and len(parameters.get("title", ())) == 1,
                    "unsupported Wikipedia page path")
            url_title = parameters["title"][0]
        revisions = parameters.get("oldid", [])
        require(not revisions or len(revisions) == 1 and bool(re.fullmatch(r"[1-9][0-9]*", revisions[0])),
                "ambiguous Wikipedia revision")
    except SourceFormatError:
        raise
    except (UnicodeError, ValueError):
        raise SourceFormatError("invalid Wikipedia URL syntax") from None
    title_keys = tuple(sorted({title_key(title), title_key(url_title)}))
    require(all(title_keys) and bool(words(question)), "empty source normalization")
    return Identity(key, title, title_keys, int(revisions[0]) if revisions else None,
                    question, " ".join(words(question)))


def is_boundary(data, offset):
    return offset == len(data) or 0 <= offset < len(data) and data[offset] & 0xC0 != 0x80


def article_tokens(row):
    html, tokens = row["document_html"], row["document_tokens"]
    require(type(html) is str and bool(html) and type(tokens) is list and bool(tokens),
            "invalid article HTML or token list")
    try:
        encoded = html.encode("utf-8", errors="strict")
    except UnicodeError:
        raise SourceFormatError("invalid article Unicode") from None
    previous = 0
    for token in tokens:
        require(type(token) is dict and all(k in token for k in ("token", "html_token", "start_byte", "end_byte")),
                "incomplete document token")
        text, markup, lo, hi = (token[name] for name in ("token", "html_token", "start_byte", "end_byte"))
        require(type(text) is str and bool(text) and type(markup) is bool
                and type(lo) is int and type(hi) is int and previous <= lo < hi <= len(encoded)
                and is_boundary(encoded, lo) and is_boundary(encoded, hi),
                "invalid document token byte boundaries")
        previous = hi
    return encoded, tokens


def coordinates(record):
    require(type(record) is dict and all(type(record.get(k)) is int for k in COORDINATES),
            "invalid annotation coordinates")
    return tuple(record[k] for k in COORDINATES)


def resolve_span(bounds, encoded, tokens):
    lo, hi, start, stop = bounds
    require(0 <= lo < hi <= len(tokens) and 0 <= start < stop <= len(encoded)
            and is_boundary(encoded, start) and is_boundary(encoded, stop),
            "annotation coordinates are outside valid UTF-8 or token bounds")
    require(tokens[lo]["start_byte"] == start and tokens[hi - 1]["end_byte"] == stop,
            "annotation byte and token endpoints disagree")
    return Span(lo, hi, start, stop, len(encoded[:start].decode("utf-8")), len(encoded[:stop].decode("utf-8")))


def matched_tag(token, encoded):
    text = encoded[token["start_byte"]:token["end_byte"]].decode("utf-8")
    require(token["token"] == text, "publisher markup token disagrees with source bytes")
    match = TAG.fullmatch(text.strip())
    return (bool(match[1]), match[2].lower()) if match else None


def alias_count(alias, text):
    tokens = words(text)
    return sum(tokens[i:i + len(alias)] == alias for i in range(len(tokens) - len(alias) + 1))


def check_literal_worlds(alias, intact_article, removed_article, sham_article):
    require(type(alias) is tuple and len(alias) >= 2 and all(type(k) is str and k for k in alias),
            "invalid canonical alias")
    require(all(type(text) is str and text for text in (intact_article, removed_article, sham_article)),
            "invalid complete visible article")
    return tuple(alias_count(alias, view) for view in (intact_article, removed_article, sham_article)) == (1, 0, 1)


def qualify_annotation(row):
    identity = parse_identity(row)
    encoded, tokens = article_tokens(row)
    annotations, candidates = row["annotations"], row["long_answer_candidates"]
    require(type(annotations) is list and len(annotations) == 1,
            "official train requires exactly one annotation")
    require(type(candidates) is list, "invalid long-answer candidate list")
    annotation = annotations[0]
    require(type(annotation) is dict and type(annotation.get("annotation_id")) is int
            and annotation.get("yes_no_answer") in ("NONE", "YES", "NO"),
            "invalid annotation record")
    declared, shorts = annotation.get("long_answer"), annotation.get("short_answers")
    require(type(declared) is dict and type(declared.get("candidate_index")) is int and type(shorts) is list,
            "invalid annotation candidate or short-answer list")
    bounds = coordinates(declared)
    index = declared["candidate_index"]
    if index == -1:
        require(bounds == (-1, -1, -1, -1) and not shorts, "inconsistent null long annotation")
        raise Ineligible("no_annotated_witness")
    require(0 <= index < len(candidates), "selected candidate index is out of range")
    candidate = candidates[index]
    require(coordinates(candidate) == bounds and type(candidate.get("top_level")) is bool,
            "selected long candidate does not match its annotation")
    if annotation["yes_no_answer"] != "NONE" or len(shorts) != 1:
        raise Ineligible("not_one_extractive_short_answer")
    paragraph = resolve_span(bounds, encoded, tokens)
    short = resolve_span(coordinates(shorts[0]), encoded, tokens)
    if not (paragraph.first_token < short.first_token < short.stop_token < paragraph.stop_token
            and paragraph.first_byte < short.first_byte < short.stop_byte < paragraph.stop_byte):
        raise Ineligible("short_answer_outside_paragraph")

    inside = tokens[paragraph.first_token:paragraph.stop_token]
    if not (inside[0]["html_token"] and inside[-1]["html_token"]
            and matched_tag(inside[0], encoded) == (False, "p")
            and matched_tag(inside[-1], encoded) == (True, "p")):
        raise Ineligible("not_ordinary_prose_paragraph")
    for token in inside[1:-1]:
        if token["html_token"]:
            tag = matched_tag(token, encoded)
            if tag is None or tag[1] not in INLINE_TAGS:
                raise Ineligible("not_ordinary_prose_paragraph")
    short_tokens = tokens[short.first_token:short.stop_token]
    if any(t["html_token"] for t in short_tokens):
        raise Ineligible("markup_inside_short_answer")
    for token in short_tokens:
        text = encoded[token["start_byte"]:token["end_byte"]].decode("utf-8")
        require(surface(text) == surface(token["token"]), "publisher short token disagrees with source bytes")
    extracted = encoded[short.first_byte:short.stop_byte].decode("utf-8")
    require(surface(extracted) == surface(" ".join(t["token"] for t in short_tokens)),
            "byte and token short-answer surfaces differ")
    raw_answer = " ".join(unescape(extracted).split())
    alias = words(extracted)
    if len(alias) < 2:
        raise Ineligible("canonical_answer_is_not_multiword")
    if alias_count(alias, identity.declared_title) or alias_count(alias, identity.question):
        raise Ineligible("literal_alias_in_title_or_question")
    visible_body = " ".join(t["token"] for t in tokens if not t["html_token"])
    if alias_count(alias, visible_body) != 1:
        raise Ineligible("intact_canonical_alias_not_unique")
    return Witness(identity, index, candidate["top_level"], paragraph, short, raw_answer, alias, visible_body)
