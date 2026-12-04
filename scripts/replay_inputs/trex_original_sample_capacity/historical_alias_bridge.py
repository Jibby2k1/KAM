"""Reproduce old KAM identity digests in memory for the T-REx component audit."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import ModuleType


STUDY = "kam-trex-legacy-exact-history-bridge-v1"
CODE_PINS = {
    "source_components": "6dc2d2f6927230ff716f0348a178605231ac5f0e38de68bc27b0de2e6816ac82",
    "history_inventory": "5f996586ac478c7aabb86b181b2af0353fb54073550b1eb8d1637edac9d20665",
    "project_history": "6cc5c374774f10037091346e709099b41c5eaafcf2b7f4645d76ea04d8ba3300",
}
NQ_MANIFESTS = "nq_13_original_manifests"
FIT64 = "twowiki_natural_fit64"
MATCH_NAMESPACES = ("article_title", "body_exact", "evidence_sentence_exact")
ALL_ROLES = ("nq", "hotpotqa", "2wiki", "quac", "maven", "wikisql", "wikidata")
PUBLIC_NAMESPACES = ("entity_qid", *MATCH_NAMESPACES)
LEGACY_KINDS = {
    "legacy_title": "article_title", "wiki_page": "article_title", "body_exact": "body_exact",
    "witness_exact": "evidence_sentence_exact",
}
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
MAX_LEDGER_BYTES = 32_000_000


class BridgeError(ValueError):
    """Only fixed, row-free conditions are suitable for aggregated failure logs."""


def require(ok, reason):
    if not ok:
        raise BridgeError(reason)


def is_pin(value):
    return type(value) is str and PIN.fullmatch(value) is not None


@contextmanager
def _bind_module(name, module):
    had_previous = name in sys.modules
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if had_previous:
            sys.modules[name] = previous
        else:
            del sys.modules[name]


def _modules(directory):
    directory = Path(directory)
    source = {name: (directory / f"{name}.py").read_bytes() for name in CODE_PINS}
    require(all(sha256(data).hexdigest() == CODE_PINS[name] for name, data in source.items()),
            "legacy_code_pin_mismatch")

    def load(name):
        path = directory / f"{name}.py"
        module = ModuleType(f"_kam_trex_legacy_{name}")
        module.__file__ = str(path)
        # Authenticate and execute the exact bytes, independent of existing bytecode caches.
        with _bind_module(module.__name__, module):
            exec(compile(source[name], str(path), "exec"), module.__dict__)
        return module

    graph = load("source_components")
    with _bind_module("source_components", graph):
        return graph, load("history_inventory"), load("project_history")


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_ledger_member")
        result[key] = value
    return result


def _bad_constant(_value):
    raise BridgeError("invalid_ledger_json_constant")


def _read_owner_ledger(path, expected):
    path = Path(path)
    require(path.is_absolute() and is_pin(expected), "ledger_path_or_pin")
    info = path.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not (info.st_mode & 0o077),
            "ledger_directory_not_owner_only")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_uid == os.geteuid() and not (before.st_mode & 0o077)
                and 0 < before.st_size <= MAX_LEDGER_BYTES, "ledger_file_not_owner_only_or_size")
        data = handle.read(MAX_LEDGER_BYTES + 1)
        require(len(data) == before.st_size and sha256(data).hexdigest() == expected, "ledger_pin_mismatch")
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_json, parse_constant=_bad_constant)
    except (UnicodeError, json.JSONDecodeError):
        raise BridgeError("invalid_ledger_json") from None


@dataclass(frozen=True)
class _Source:
    role: str
    authorities: tuple[str, ...]
    status: str
    permitted: frozenset[str]


def _old_nq_pins(history):
    return frozenset(pin for _, pin, _ in history.REGISTRY.values())


def _fixed_sources(history, project):
    archive = frozenset(project.HOTPOT_ARCHIVE.values())
    hotpot_authored = archive | frozenset(project.HOTPOT_PUBLISHER)
    nq_base = _old_nq_pins(history)
    nq_shards = frozenset(project.NQ_SOURCES.values())

    def nq_authority(pins):
        return nq_base < pins <= nq_base | nq_shards

    def hotpot_authority(pins):
        return pins in (archive, hotpot_authored)

    return {
        project.NQ_ROLE: ("nq", nq_authority, frozenset(LEGACY_KINDS)),
        project.HOTPOT_ROLE: ("hotpotqa", hotpot_authority, frozenset(LEGACY_KINDS)),
        project.EVIDENCE_ROLE: ("hotpotqa", lambda pins: pins == {project.EVIDENCE_FIT}, frozenset(("legacy_title",))),
        FIT64: ("2wiki", lambda pins: pins == {project.LOCKED_ROLES[FIT64][0]},
                frozenset(("legacy_title", "wiki_page", "body_exact"))),
    }


def _capsule_sources(payload, history, project):
    require(type(payload) is dict and set(payload) == {"study", "sources", "entries", "unavailable"}
            and payload["study"] == project.STUDY
            and all(type(payload[key]) is list for key in ("sources", "entries", "unavailable")), "legacy_capsule_schema")
    fixed = _fixed_sources(history, project)
    observed, accepted = set(), {}
    for row in payload["sources"]:
        require(type(row) is dict and set(row) == {"role", "authority_sha256", "status"}
                and type(row["role"]) is str and row["role"] not in observed, "legacy_capsule_source_schema")
        name = row["role"]
        observed.add(name)
        if name not in fixed:
            continue
        role, allowed_authority, permitted = fixed[name]
        status, pins = row["status"], row["authority_sha256"]
        require(status in ("partial_projection", "verified_projection") and type(pins) is list
                and all(map(is_pin, pins)) and pins == sorted(set(pins)) and allowed_authority(frozenset(pins)),
                "legacy_capsule_source_authority")
        if name == project.HOTPOT_ROLE and frozenset(pins).isdisjoint(project.HOTPOT_PUBLISHER):
            require(status == "partial_projection", "authored_hotpot_context_not_joined")
            permitted = permitted - {"witness_exact"}
        if name == project.EVIDENCE_ROLE:
            require(status == "partial_projection", "evidence_fit_projection_not_title_only")
        if name == FIT64:
            require(status == "verified_projection", "twowiki_fit_projection_incomplete")
        accepted[name] = _Source(role, tuple(pins), status, permitted)
    unavailable = set()
    for row in payload["unavailable"]:
        require(type(row) is dict and set(row) == {"role", "reason"} and type(row["role"]) is str
                and type(row["reason"]) is str and row["role"] not in unavailable, "legacy_capsule_unavailable_schema")
        unavailable.add(row["role"])
    require(not set(accepted) & unavailable, "legacy_capsule_role_conflict")
    return observed, accepted


def _project_capsule(payload, graph, history, project, nq_anchors):
    observed, sources = _capsule_sources(payload, history, project)
    index, exact_records = defaultdict(set), defaultdict(set)
    nq_ids = set()
    for row in payload["entries"]:
        require(type(row) is dict and set(row) == {"role", "keys"} and type(row["role"]) is str
                and row["role"] in observed and type(row["keys"]) is list and bool(row["keys"]),
                "legacy_capsule_entry_schema")
        name = row["role"]
        if name not in sources:
            continue
        source = sources[name]
        keys = row["keys"]
        require(all(type(key) is list and len(key) == 2 and all(type(word) is str for word in key) for key in keys)
                and keys == sorted(keys), "legacy_capsule_typed_keys")
        record = tuple(tuple(key) for key in keys)
        require(len(set(record)) == len(record) and record not in exact_records[name], "legacy_capsule_repeats")
        exact_records[name].add(record)
        for kind, key in record:
            require(kind in graph.NAMESPACES and (kind == "nq_id" or is_pin(key)), "legacy_capsule_key_domain")
            if kind == "nq_id":
                require(name == project.NQ_ROLE and graph.ID_PATTERN.fullmatch(key), "unexpected_legacy_publisher_id")
            if kind in LEGACY_KINDS:
                require(kind in source.permitted, "unexpected_legacy_comparable_namespace")
                index[name, LEGACY_KINDS[kind]].add(key)
        if name == project.NQ_ROLE:
            identities = [value for kind, value in record if kind == "nq_id"]
            legacy_titles = {value for kind, value in record if kind == "legacy_title"}
            pages = {value for kind, value in record if kind == "wiki_page"}
            require(len(identities) == 1 and len(legacy_titles) == 1 and pages == legacy_titles
                    and sum(kind == "body_exact" for kind, _ in record) == 1, "nq_body_source_identity")
            identity, = identities
            require(identity not in nq_ids, "repeated_historical_nq_source_anchor")
            nq_ids.add(identity)
            if nq_anchors is not None:
                anchors = nq_anchors.get(identity)
                require(anchors and {(key.namespace, key.value) for key in anchors}.issubset(record),
                        "historical_nq_source_anchor_mismatch")
    for name in sources:
        require(exact_records[name] and index[name, "article_title"], "legacy_capsule_scope_empty")
        if name != project.EVIDENCE_ROLE:
            require(index[name, "body_exact"], "legacy_capsule_body_scope_empty")
    return sources, index


def _lookup_index(sources, by_source):
    by_digest = defaultdict(set)
    for (name, kind), hashes in by_source.items():
        for key in hashes:
            by_digest[kind, key].add(sources[name].role)
    return {key: frozenset(value) for key, value in by_digest.items()}


@dataclass(frozen=True, repr=False)
class LegacyHistoryBridge:
    _graph: object = field(repr=False)
    _by_digest: dict = field(repr=False)
    _safe: dict = field(repr=False)

    def match(self, title, text, evidence_sentences=()):
        """Return role and namespace matches only, never old or fresh identities."""
        require(type(title) is str and type(text) is str and not isinstance(evidence_sentences, str), "candidate_identity_shape")
        keys = (("article_title", self._graph.legacy_title(title)), ("body_exact", self._graph.exact_text(text)))
        found = set()

        def add(kind, normalized):
            if normalized:
                digest = self._graph.digest(normalized)
                found.update((role, kind) for role in self._by_digest.get((kind, digest), ()))

        for kind, normalized in keys:
            add(kind, normalized)
        for sentence in evidence_sentences:
            require(type(sentence) is str, "candidate_exact_sentence_type")
            add("evidence_sentence_exact", self._graph.exact_text(sentence))
        return frozenset(found)

    def coverage(self):
        """A detached aggregate with commitments, count scalars and fixed role names only."""
        return json.loads(json.dumps(self._safe))


def _coverage(history, project, sources, index, ledger_pin):
    source_book = {NQ_MANIFESTS: "nq", **{name: result[0] for name, result in _fixed_sources(history, project).items()}}
    details = {}
    for name, role in source_book.items():
        source = sources.get(name)
        kinds = {kind: len(index.get((name, kind), ())) for kind in PUBLIC_NAMESPACES}
        details[name] = {"role": role, "authority_sha256": list(source.authorities) if source else [],
                         "source_status": source.status if source else "unavailable", "distinct_keys": kinds}
    public = {}
    for role in ALL_ROLES:
        names = [name for name in sources if sources[name].role == role]
        public[role] = {}
        for kind in PUBLIC_NAMESPACES:
            distinct = set().union(*(index.get((name, kind), set()) for name in names))
            public[role][kind] = {"status": "partial" if distinct else "unavailable", "identities": len(distinct)}
    return {
        "study": STUDY, "legacy_code_sha256": CODE_PINS.copy(), "owner_ledger_sha256": ledger_pin,
        "named_sources": details, "roles": public, "namespace_semantics": {
            "article_title": "legacy_nfkc_casefold_underscore_whitespace",
            "body_exact": "whole_trex_article_equals_one_retained_normalized_body",
            "evidence_sentence_exact": "explicit_candidate_span_equals_one_retained_normalized_witness",
        },
        "unreconstructed_roles": ["later_hotpot_native_top64", "later_twowiki_native_167",
                                   "nq_unreconstructed_bodies_or_revisions", "quac", "maven", "wikisql", "wikidata",
                                   "redirects_paraphrases_and_pretraining", "original_optimizer_windows"],
        "individual_identities_exported": False,
    }


def load_bridge(*, legacy_code_dir, nq_manifest_dir=None, ledger_path=None, ledger_sha256=None):
    """Read only the exact existing public role manifests and a separately pinned private capsule."""
    require((ledger_path is None) == (ledger_sha256 is None), "missing_independent_ledger_pin")
    graph, history, project = _modules(legacy_code_dir)
    sources, index, anchors = {}, defaultdict(set), None
    if nq_manifest_dir is not None:
        _, anchors, _ = history.trusted_reservations(Path(nq_manifest_dir))
        words = index[NQ_MANIFESTS, "article_title"]
        words.update(key.value for keys in anchors.values() for key in keys if key.namespace == "legacy_title")
        require(words and all(map(is_pin, words)), "nq_title_commitments_absent")
        sources[NQ_MANIFESTS] = _Source("nq", tuple(sorted(_old_nq_pins(history))), "verified_title_projection",
                                       frozenset(("legacy_title",)))
    if ledger_path is not None:
        payload = _read_owner_ledger(ledger_path, ledger_sha256)
        extra, keys = _project_capsule(payload, graph, history, project, anchors)
        sources.update(extra)
        index.update(keys)
    return LegacyHistoryBridge(graph, _lookup_index(sources, index), _coverage(history, project, sources, index, ledger_sha256))


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-code-dir", required=True, type=Path)
    parser.add_argument("--nq-manifest-dir", type=Path)
    parser.add_argument("--ledger-path", type=Path)
    parser.add_argument("--ledger-sha256")
    try:
        safe = load_bridge(**vars(parser.parse_args())).coverage()
    except BridgeError as exc:
        raise SystemExit(f"Legacy history bridge stopped ({exc})") from None
    except (OSError, ValueError, KeyError, TypeError, RecursionError, ImportError):
        raise SystemExit("Legacy history bridge stopped (authenticated_source_or_runtime)") from None
    print(json.dumps(safe, sort_keys=True, separators=(",", ":")))
