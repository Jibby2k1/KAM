"""Pure exact-identity graph for the known scope of a Natural Questions census."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import html
import re
import unicodedata
from urllib.parse import parse_qsl, unquote, urlsplit


BANDS = ("2k-4k", "4k-8k")
ID_PATTERN = re.compile(r"(?:0|-?[1-9][0-9]*)\Z", re.ASCII)
DIGEST = re.compile(r"[a-f0-9]{64}\Z", re.ASCII)
NAMESPACES = frozenset(("nq_id", "wiki_page", "query_exact", "body_exact", "witness_exact", "legacy_title",
                        "legacy_query_words", "legacy_query_alnum", "legacy_body_words", "legacy_body_alnum",
                        "legacy_title_body_words", "legacy_input_tokens"))
ROW_DOMAIN = "kam:nq:publisher-train:fresh-source:v1:row:"
ROLE_DOMAIN = "kam:nq:publisher-train:fresh-source:v1:role:"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def canonical_id(value):
    word = str(value) if type(value) in (int, str) else ""
    require(ID_PATTERN.fullmatch(word) is not None, "noncanonical signed publisher ID")
    return word


def exact_text(value):
    require(type(value) is str, "identity text is not Unicode")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def legacy_title(value):
    require(type(value) is str, "article title is not Unicode")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().replace("_", " ").split())


def legacy_words(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def legacy_alnum(value):
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in normalized).split())


def safe_title(value):
    require(type(value) is str and not any(ord(c) < 32 for c in value), "unusable title identity")
    label = legacy_title(value)
    require(bool(label) and "\ufffd" not in label, "unusable title identity")
    return label


def wiki_url(url):
    """Resolve a publisher URL title; preserve its optional oldid separately."""
    require(type(url) is str and url.isascii() and not any(ord(c) < 33 for c in url)
            and not re.search(r"%(?![0-9A-Fa-f]{2})", url), "malformed registered Wikipedia URL")
    parts = urlsplit(url.replace("&amp;", "&"))
    require(parts.scheme in ("http", "https") and parts.netloc.lower() in ("en.wikipedia.org", "en.m.wikipedia.org"),
            "untrusted Wikipedia URL")
    params = defaultdict(list)
    for key, value in parse_qsl(parts.query, keep_blank_values=True, encoding="utf-8", errors="strict"):
        params[key].append(value)
    require(len(params["title"]) <= 1 and len(params["oldid"]) <= 1, "ambiguous Wikipedia title or revision")
    path = None
    if parts.path.startswith("/wiki/"):
        path = safe_title(unquote(parts.path[len("/wiki/"):], encoding="utf-8", errors="strict"))
    else:
        require(parts.path in ("/w/index.php", "//w/index.php"), "unsupported Wikipedia article path")
    query = safe_title(params["title"][0]) if params["title"] else None
    require((path or query) and (path is None or query is None or path == query), "Wikipedia path and query titles disagree")
    oldid = params["oldid"][0] if params["oldid"] else None
    require(oldid is None or (oldid.isdecimal() and oldid.isascii() and not oldid.startswith("0")), "invalid Wikipedia oldid")
    return path or query, oldid


def wiki_identity(url=None, official_title=None, html_title=None):
    evidence = []
    revision = None
    if url is not None:
        title, revision = wiki_url(url)
        evidence.append(title)
    if official_title is not None:
        evidence.append(safe_title(official_title))
    if html_title is not None:
        require(type(html_title) is str, "HTML title identity is not Unicode")
        rendering = html.unescape(html_title).strip()
        suffix = " - Wikipedia"
        if rendering.endswith(suffix):
            rendering = rendering[:-len(suffix)]
        evidence.append(safe_title(rendering))
    require(evidence and len(set(evidence)) == 1, "Wikipedia URL and title evidence disagree")
    return evidence[0], revision


def page_evidence(url=None, official_title=None, html_title=None):
    """Retain independent URL/title aliases even when the row cannot qualify."""
    candidates, errors = set(), []
    revision = None
    for source, value in (("url", url), ("official_title", official_title), ("html_title", html_title)):
        if value is None:
            continue
        try:
            if source == "url":
                label, revision = wiki_url(value)
            elif source == "official_title":
                label = safe_title(value)
            else:
                label, _ = wiki_identity(html_title=value)
            candidates.add(label)
        except (ValueError, UnicodeError):
            errors.append(f"invalid_{source}")
    if len(candidates) > 1:
        errors.append("page_sources_disagree")
    if not candidates:
        errors.append("page_identity_unavailable")
    aliases = frozenset(key for page in candidates for key in article_keys(page=page))
    title = next(iter(candidates)) if len(candidates) == 1 and not errors else None
    return title, revision, aliases, tuple(errors)


@dataclass(frozen=True, order=True)
class Key:
    namespace: str
    value: str

    def __post_init__(self):
        require(self.namespace in NAMESPACES and type(self.value) is str, "unknown identity namespace")
        if self.namespace == "nq_id":
            canonical_id(self.value)
        else:
            require(DIGEST.fullmatch(self.value) is not None, "identity digests must have a declared typed encoding")


def text_key(namespace, value):
    return Key(namespace, digest(value))


def article_keys(*, publisher_id=None, page=None, question=None, complete_body=None,
                 witnessed_sentences=(), rendered_input_legacy=None, aliases=()):
    """Project verified identity evidence. Witness inputs must already be informative and source-verified."""
    keys = set(aliases)
    require(all(isinstance(key, Key) for key in keys), "identity alias is untyped")
    if publisher_id is not None:
        keys.add(Key("nq_id", canonical_id(publisher_id)))
    if page is not None:
        title = safe_title(page)
        keys.update(text_key(namespace, title) for namespace in ("wiki_page", "legacy_title"))
    for text, exact, words, alnum in ((question, "query_exact", "legacy_query_words", "legacy_query_alnum"),
                                      (complete_body, "body_exact", "legacy_body_words", "legacy_body_alnum")):
        if text is not None:
            for namespace, normalized in ((exact, exact_text(text)), (words, legacy_words(text)), (alnum, legacy_alnum(text))):
                if normalized:
                    keys.add(text_key(namespace, normalized))
    if page is not None and complete_body is not None:
        body = legacy_words(complete_body)
        if body:
            keys.add(text_key("legacy_title_body_words", safe_title(page) + "\x1f" + body))
    for sentence in witnessed_sentences:
        normalized = exact_text(sentence)
        require(bool(normalized), "empty verified witness identity")
        keys.add(text_key("witness_exact", normalized))
    if rendered_input_legacy is not None:
        keys.add(Key("legacy_input_tokens", rendered_input_legacy))
    return frozenset(keys)


@dataclass(frozen=True)
class SourceRow:
    ref: str
    publisher_id: str
    keys: frozenset

    def __post_init__(self):
        require(type(self.ref) is str and bool(self.ref) and canonical_id(self.publisher_id) == self.publisher_id
                and type(self.keys) is frozenset and all(isinstance(key, Key) for key in self.keys)
                and Key("nq_id", self.publisher_id) in self.keys, "unbound candidate row identity")


@dataclass(frozen=True)
class Reservation:
    role: str
    keys: frozenset

    def __post_init__(self):
        require(type(self.role) is str and bool(self.role) and type(self.keys) is frozenset and bool(self.keys)
                and all(isinstance(key, Key) for key in self.keys), "invalid known-role reservation")


@dataclass(frozen=True)
class Component:
    members: tuple
    roles: frozenset
    minimum_publisher_id: str


class DisjointSets:
    def __init__(self):
        self.parents = []
        self.sizes = []
        self.keys = {}

    def root(self, index):
        while index != self.parents[index]:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def merge(self, first, second):
        a, b = self.root(first), self.root(second)
        if a != b:
            if self.sizes[a] < self.sizes[b]:
                a, b = b, a
            self.parents[b] = a
            self.sizes[a] += self.sizes[b]

    def add(self, keys):
        index = len(self.parents)
        self.parents.append(index)
        self.sizes.append(1)
        for key in keys:
            self.merge(index, self.keys.setdefault(key, index))
        return index


def build_components(rows, reservations):
    """Build over the entire acquired prefix and all supplied verified prior-role records."""
    sets = DisjointSets()
    candidates, prior = {}, defaultdict(list)
    for row in rows:
        require(isinstance(row, SourceRow) and row.ref not in candidates, "candidate source reference is duplicate or malformed")
        candidates[row.ref] = row, sets.add(row.keys)
    for reservation in reservations:
        require(isinstance(reservation, Reservation), "invalid prior-role reservation")
        prior[reservation.role].append(sets.add(reservation.keys))
    grouped, marked = defaultdict(list), defaultdict(set)
    for row, index in candidates.values():
        grouped[sets.root(index)].append(row)
    for role, indices in prior.items():
        for index in indices:
            marked[sets.root(index)].add(role)
    return tuple(sorted((Component(tuple(sorted(members, key=lambda row: row.ref)), frozenset(marked[root]),
                                   str(min(int(row.publisher_id) for row in members)))
                         for root, members in grouped.items()), key=lambda comp: int(comp.minimum_publisher_id)))


def provisional_counts(components, qualified):
    """Count bands after global closure. Return owner-only representatives separately."""
    all_rows = {row.ref for comp in components for row in comp.members}
    require(all(ref in all_rows and band in BANDS for ref, band in qualified.items()), "qualification supplied an unknown row or band")
    representatives = {band: [] for band in BANDS}
    blocked_roles = Counter()
    qualified_components = blocked_components = 0
    for component in components:
        admitted = [row for row in component.members if row.ref in qualified]
        if component.roles:
            blocked_components += 1
            blocked_roles.update(component.roles)
        if not admitted:
            continue
        qualified_components += 1
        if component.roles:
            continue
        rep = min(admitted, key=lambda row: (digest(ROW_DOMAIN + row.publisher_id), int(row.publisher_id), row.ref))
        representatives[qualified[rep.ref]].append((digest(ROLE_DOMAIN + component.minimum_publisher_id),
                                                     int(component.minimum_publisher_id), rep.ref))
    rosters = {band: tuple(ref for _, _, ref in sorted(entries)) for band, entries in representatives.items()}
    counts = {"candidate_rows": len(all_rows), "candidate_components": len(components), "blocked_components": blocked_components,
              "blocked_components_by_known_role": dict(sorted(blocked_roles.items())), "qualified_components_before_overlap_exclusion": qualified_components,
              "known_scope_independent_candidates_by_width": {band: len(rows) for band, rows in rosters.items()}}
    return counts, rosters
