"""Authenticated two-pass, source-only Natural Questions publisher-train census."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import gzip
from hashlib import file_digest, sha256
import hmac
from html import unescape
import json
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import mkdtemp

import fresh_nq_geometry as geometry
import history_inventory as history
import source_components as graph
import train_annotation as annotation


STUDY = "kam-nq-fresh-publisher-train-source-v1"
META_STUDY = "kam-nq-fresh-source-object-metadata-v1"
LEDGER_STUDY = "kam-nq-fresh-cross-domain-reservations-v1"
MEMBERSHIP_STUDY = "kam-nq-fresh-source-provisional-membership-v1"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG_PIN = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
SHARDS = (
    ("nq-train-21.jsonl.gz", 890472815, "c8d0b1f4cdf78fd658185e92bf1ece16fd16cdde4d27da5221d1a37688ee935e"),
    ("nq-train-29.jsonl.gz", 872982425, "cb3c96df23bbb9097b61ce1a524c3eb375165404da72d9f0a51eff9744d75643"),
    ("nq-train-37.jsonl.gz", 894411832, "bcbf932a71ef07f0217a2620ec395854c2f200e18829c2f28400e52ad9799aaf"),
    ("nq-train-07.jsonl.gz", 838940867, "7d1ee955d5a8dee1dc024e7b6a278314c85514f046d40d56ad5f1c2bb1fd794a"),
    ("nq-train-14.jsonl.gz", 892523839, "7f28f63e565bfa3b9013a62000da6e070c2cdd2aa6f9fc5cfb14365a1a98ab0f"),
    ("nq-train-03.jsonl.gz", 885313666, "272b2fcdc37cf23ab4bcdf831a84e3b755da066ad4727cdded57a383a18f45de"),
)
SLUG = re.compile(r"[a-z][a-z0-9_-]{0,127}\Z", re.ASCII)
WITNESS_POLICY = "complete_source_annotated_sentence_8_words_5_unique_v1"
BASELINE_LIMITS = ("complete_historical_body_and_witness_coverage_unverified", "whole_official_dev_fence_unverified",
                   "original_optimizer_window_overlap_unverified", "fresh_rendered_input_digests_not_used_as_graph_keys",
                   "unlogged_or_backbone_pretraining_exposure_unobserved")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(record):
    return (json.dumps(record, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def decode_json(data):
    def pairs(items):
        result = dict(items)
        require(len(result) == len(items), "duplicate JSON keys")
        return result

    def nonfinite(_):
        raise ValueError("nonfinite JSON is outside the source contract")

    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=nonfinite)
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("source JSON is not valid UTF-8 JSON") from None
    require(type(value) is dict, "source JSON record has a non-object root")
    return value


def owner_directory(path):
    item = path.lstat()
    require(stat.S_ISDIR(item.st_mode) and item.st_uid == os.geteuid() and item.st_mode & 0o077 == 0,
            "an ordinary owner-only directory is required")


def snapshot(stream):
    item = os.fstat(stream.fileno())
    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns


@contextmanager
def ordinary_file(path, private=False):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        item = os.fstat(stream.fileno())
        require(stat.S_ISREG(item.st_mode) and (not private or item.st_uid == os.geteuid() and item.st_mode & 0o077 == 0),
                "file custody or type differs from the registered input")
        yield stream


def pinned_bytes(path, pin, private=False, *, check_only=False):
    require(type(pin) is str and graph.DIGEST.fullmatch(pin), "an independent full SHA-256 is required")
    with ordinary_file(path, private) as stream:
        before = snapshot(stream)
        if check_only:
            content, actual = None, file_digest(stream, "sha256").hexdigest()
        else:
            content = stream.read()
            actual = sha256(content).hexdigest()
        require(actual == pin and snapshot(stream) == before, "a sealed source input failed its exact SHA-256")
    return content


def metadata_rows(payload, maximum, registered=SHARDS):
    require(set(payload) == {"study", "objects"} and payload["study"] == META_STUDY and type(payload["objects"]) is list,
            "invalid publisher-object metadata authority")
    admitted = {}
    allowed = {name: (size, pin) for name, size, pin in registered}
    for row in payload["objects"]:
        require(type(row) is dict and set(row) == {"name", "bytes", "sha256", "generation", "crc32c"}
                and type(row["name"]) is str and row["name"] in allowed and row["name"] not in admitted
                and type(row["bytes"]) is int and (row["bytes"], row["sha256"]) == allowed[row["name"]]
                and (row["generation"] is None or type(row["generation"]) is str and row["generation"].isascii()
                     and row["generation"].isdecimal() and int(row["generation"]) > 0)
                and (row["crc32c"] is None or type(row["crc32c"]) is str
                     and re.fullmatch(r"[A-Za-z0-9+/]{6}==", row["crc32c"]) is not None),
                "upstream metadata disagrees with the exact compressed object registry")
        admitted[row["name"]] = row
    require(all(name in admitted for name, _, _ in registered[:maximum]), "publisher metadata omits a requested prefix member")
    return admitted


def parse_extra(payload):
    require(set(payload) == {"study", "sources", "entries", "unavailable"} and payload["study"] == LEDGER_STUDY
            and all(type(payload[key]) is list for key in ("sources", "entries", "unavailable")), "unrecognized optional history ledger")
    roles, unavailable = {}, {}
    for source in payload["sources"]:
        require(type(source) is dict and set(source) == {"role", "authority_sha256", "status"}
                and type(source["role"]) is str and SLUG.fullmatch(source["role"]) and source["role"] not in roles
                and source["status"] in ("verified_projection", "partial_projection")
                and type(source["authority_sha256"]) is list and bool(source["authority_sha256"])
                and all(type(pin) is str and graph.DIGEST.fullmatch(pin) for pin in source["authority_sha256"])
                and len(source["authority_sha256"]) == len(set(source["authority_sha256"])),
                "invalid optional history source authority")
        roles[source["role"]] = source
    for item in payload["unavailable"]:
        require(type(item) is dict and set(item) == {"role", "reason"} and all(
            type(item[key]) is str and SLUG.fullmatch(item[key]) for key in ("role", "reason"))
            and item["role"] not in unavailable and (item["role"] not in roles or roles[item["role"]]["status"] == "partial_projection"),
            "invalid unavailable history role or unsafe status label")
        unavailable[item["role"]] = item["reason"]
    entries, role_keys = [], defaultdict(list)
    per_role = Counter()
    for row in payload["entries"]:
        require(type(row) is dict and set(row) == {"role", "keys"} and type(row["role"]) is str and row["role"] in roles
                and type(row["keys"]) is list and bool(row["keys"]) and all(type(key) is list and len(key) == 2
                and all(type(value) is str for value in key) for key in row["keys"]), "untyped or uncommitted extra historical identity")
        keys = frozenset(graph.Key(*key) for key in row["keys"])
        require(len(keys) == len(row["keys"]), "duplicate typed keys within an extra history entry")
        entries.append(graph.Reservation(row["role"], keys))
        role_keys[row["role"]].append(keys)
        per_role[row["role"]] += 1
    return entries, {"named_sources": {role: {**metadata, "entries": per_role[role], "distinct_by_key": history.coverage(role_keys[role])}
                                      for role, metadata in sorted(roles.items())}, "unavailable": dict(sorted(unavailable.items()))}


@dataclass(frozen=True)
class OpenShard:
    name: str
    source: object
    initial: tuple

    def rows(self):
        require(snapshot(self.source) == self.initial, "a verified publisher shard changed before a source pass")
        self.source.seek(0)
        with gzip.GzipFile(fileobj=self.source, mode="rb") as stream:
            for ordinal, line in enumerate(stream, start=1):
                require(bool(line.strip()), "publisher JSONL has an empty record")
                yield ordinal, decode_json(line)
        require(snapshot(self.source) == self.initial, "a verified publisher shard changed during a source pass")


def open_shard(stack, directory, name, metadata):
    source = stack.enter_context(ordinary_file(directory / name))
    before = snapshot(source)
    require(before[2] == metadata["bytes"] and file_digest(source, "sha256").hexdigest() == metadata["sha256"]
            and snapshot(source) == before, "publisher shard does not match its exact compressed bytes")
    return OpenShard(name, source, before)


def known_witness_sentences(row, tokens):
    """Project complete informative publisher-annotated sentences without applying eligibility filters."""
    html = row.get("document_html")
    records, candidates = row.get("annotations"), row.get("long_answer_candidates")
    if type(html) is not str or type(records) is not list or type(candidates) is not list:
        return (), "annotation_coordinates_unavailable"
    raw = None
    sentences, invalid = set(), 0
    for record in records:
        answer = record.get("long_answer") if type(record) is dict else None
        index = answer.get("candidate_index") if type(answer) is dict else None
        if type(index) is not int or index < 0:
            continue
        try:
            if raw is None:
                raw = html.encode("utf-8", errors="strict")
            bounds = annotation.coordinates(answer)
            require(index < len(candidates) and bounds == annotation.coordinates(candidates[index]),
                    "publisher witness coordinates do not reproduce their candidate")
            span = annotation.resolve_span(bounds, raw, tokens)
            before = tokens[span.first_token:span.stop_token]
            previous = span.first_byte
            for token in before:
                lo, hi = token.get("start_byte"), token.get("end_byte")
                require(type(lo) is int and type(hi) is int and previous <= lo < hi <= span.stop_byte
                        and annotation.is_boundary(raw, lo) and annotation.is_boundary(raw, hi),
                        "publisher witness token offsets do not form a valid interval")
                previous = hi
        except (ValueError, TypeError, KeyError, UnicodeError):
            invalid += 1
            continue
        text = " ".join(token["token"] for token in before if not token["html_token"]).strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            words = annotation.words(sentence)
            if sentence.endswith((".", "!", "?")) and len(words) >= 8 and len(set(words)) >= 5:
                sentences.add(sentence)
    status = "annotation_coordinates_partial" if invalid else "informative_witness_projected" if sentences else "no_informative_witness"
    return tuple(sorted(sentences)), status


def source_reference(shard, ordinal):
    return f"{shard}:{ordinal:012d}"


def project(shard, ordinal, row):
    source_id = graph.canonical_id(row.get("example_id"))
    require(type(row.get("example_id")) is int, "a source record lacks an exact publisher example ID")
    title, _, wiki_aliases, page_status = graph.page_evidence(row.get("document_url"), row.get("document_title"))
    aliases = set(wiki_aliases)
    # The annotation parser also recognizes the legacy publisher host and index
    # path spellings. Retain these validated aliases even if the row is ineligible.
    try:
        article = annotation.parse_identity(row)
    except annotation.SourceFormatError:
        article = None
    if article is not None:
        for name in article.title_keys:
            aliases.update(graph.article_keys(page=name))
    if type(row.get("document_title")) is str and row["document_title"].strip():
        entity_rendered = unescape(row["document_title"])
        if entity_rendered.strip() and "\ufffd" not in entity_rendered and not any(ord(c) < 32 for c in entity_rendered):
            aliases.update(graph.article_keys(page=entity_rendered))
    tokens = row.get("document_tokens")
    if type(tokens) is list and tokens and all(type(token) is dict and type(token.get("token")) is str
            and bool(token["token"]) and type(token.get("html_token")) is bool for token in tokens):
        body = " ".join(token["token"] for token in tokens if not token["html_token"]).strip() or None
        witnesses, witness_status = known_witness_sentences(row, tokens)
    else:
        body, witnesses, witness_status = None, (), "document_tokens_unavailable"
    question = row.get("question_text")
    if type(question) is not str or not question.strip():
        question = None
    keys = graph.article_keys(publisher_id=source_id, page=title, question=question, complete_body=body,
                              witnessed_sentences=witnesses, aliases=aliases)
    if body is not None and type(row.get("document_title")) is str and row["document_title"].strip():
        # Apply source-body combination to every known title alias we can
        # authenticate as text, including the declared spelling.
        body_words = graph.legacy_words(body)
        titles = (row["document_title"],) + (() if article is None else article.title_keys)
        keys |= frozenset(graph.text_key("legacy_title_body_words", graph.legacy_title(page) + "\x1f" + body_words)
                          for page in titles if body_words and graph.legacy_title(page))
    audit = {"question_projected": int(question is not None), "complete_body_projected": int(body is not None),
             "page_or_alias_projected": int(bool(aliases)), "exact_witness_sentence_key_rows": int(bool(witnesses)),
             **dict.fromkeys(page_status, 1), witness_status: 1}
    return graph.SourceRow(source_reference(shard, ordinal), source_id, keys), audit


@dataclass(frozen=True)
class Qualified:
    band: str
    shard: str
    ordinal: int
    publisher_id: str
    pitch: str


def capture_geometry(payload, row, shard, ordinal):
    require(type(payload) is dict and payload["example_id"] == graph.canonical_id(row.get("example_id"))
            and payload["band"] in graph.BANDS, "represented geometry changed its publisher identity or width band")
    concise = {key: payload[key] for key in ("band", "prompt_width", "receiver", "views_sha256", "target_sha256", "geometry")}
    return Qualified(payload["band"], shard, ordinal, payload["example_id"], sha256(json_bytes(concise)).hexdigest())


def assess_prefix(shards, projected, projection_audit, known, renderer, previous=None):
    components = graph.build_components(projected, known)
    candidates = {row.ref: row for component in components if not component.roles for row in component.members}
    rendered, outcomes, per_shard = {}, Counter(), {}
    previous = {} if previous is None else previous
    for shard in shards:
        check_count, tested = 0, 0
        for ordinal, row in shard.rows():
            check_count += 1
            ref = source_reference(shard.name, ordinal)
            candidate = candidates.get(ref)
            if candidate is None:
                continue
            require(graph.canonical_id(row.get("example_id")) == candidate.publisher_id,
                    "second pass publisher ID did not reproduce its first-pass graph row")
            tested += 1
            if ref in previous:
                status, value = previous[ref]
            else:
                status, payload = renderer(row)
                require(type(status) is str and status in geometry.REASONS and (status == "eligible") == (payload is not None),
                        "source geometry renderer returned an inconsistent decision")
                value = capture_geometry(payload, row, shard.name, ordinal) if payload is not None else None
            outcomes[status] += 1
            rendered[ref] = status, value
        per_shard[shard.name] = {"rows_second_pass": check_count, "unreserved_rows_geometry_candidate": tested}
    require(sum(item["rows_second_pass"] for item in per_shard.values()) == len(projected)
            and sum(outcomes.values()) == len(candidates) == len(rendered), "graph and second-pass role accounting did not close")
    qualified = {ref: item for ref, (_, item) in rendered.items() if item is not None}
    counts, ranked = graph.provisional_counts(components, {ref: item.band for ref, item in qualified.items()})
    for name, item in per_shard.items():
        first = projection_audit[name]
        require(first["rows_first_pass"] == item["rows_second_pass"], "a source shard lost first-to-second pass records")
        item.update(first)
    return {**counts, "by_shard": per_shard, "geometry_decisions": dict(sorted(outcomes.items())),
            "provisional_gate_passed": all(len(ranked[band]) >= 56 for band in graph.BANDS)}, ranked, rendered


def run_prefixes(shard_factory, maximum, reservations, renderer, registered=SHARDS):
    opened, rows, first_pass, receipts = [], [], {}, []
    cached = {}
    ranked = None
    for prefix in range(2, maximum + 1, 2):
        for name, _, _ in registered[len(opened):prefix]:
            shard = shard_factory(name)
            opened.append(shard)
            audit = Counter()
            for ordinal, raw in shard.rows():
                row, counts = project(name, ordinal, raw)
                rows.append(row)
                audit.update(counts)
                audit["rows_first_pass"] += 1
            require(audit["rows_first_pass"] > 0, "a registered publisher shard is empty")
            first_pass[name] = dict(audit)
        receipt, ranked, cached = assess_prefix(opened, rows, first_pass, reservations, renderer, cached)
        receipts.append({"prefix": prefix, "shards": [shard.name for shard in opened], **receipt})
        if receipt["provisional_gate_passed"]:
            return receipts, ranked, cached
    return receipts, None, cached


def tokenizer_at(path):
    raw_tokenizer = path / "model" / "tokenizer.json"
    raw_config = path / "model" / "tokenizer_config.json"
    pinned_bytes(raw_tokenizer, TOKENIZER_PIN, check_only=True)
    pinned_bytes(raw_config, TOKENIZER_CONFIG_PIN, check_only=True)
    from prepare_kam_long_sparse import load_locked_tokenizer

    tokenizer, location = load_locked_tokenizer(path)
    require(location == raw_tokenizer and tokenizer.is_fast, "unexpected tokenizer path or representation")
    return tokenizer


def owner_key(path):
    owner_directory(path.parent)
    with ordinary_file(path, private=True) as handle:
        key = handle.read(33)
    require(len(key) == 32, "the owner membership key must be exactly 32 bytes")
    return key


def sealed_roles(ranked, results, key):
    commitment = sha256(b"kam-nq-fresh-source:v1:membership-key:" + key).hexdigest()
    roles = {"engineering": [], "confirmation": []}
    for band in graph.BANDS:
        require(len(ranked[band]) >= 56, "attempted a provisional seal below registered width capacity")
        for role, subset in (("engineering", ranked[band][:8]), ("confirmation", ranked[band][8:56])):
            for ref in subset:
                item = results[ref][1]
                identity = hmac.digest(key, b"kam-nq-fresh-source:v1:case:" + item.publisher_id.encode("ascii"), "sha256").hex()
                roles[role].append({"case_hmac": identity, "band": band, "source_member": item.shard,
                                    "line_ordinal": item.ordinal, "geometry_sha256": item.pitch})
    require(len({item["case_hmac"] for cases in roles.values() for item in cases}) == 112,
            "provisional sealed roles overlap at the case level")
    return commitment, roles


def write_private(path, record):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        body = json_bytes(record)
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(body).hexdigest()


def publish(out, safe, ranked, results, key=None):
    owner_directory(out.parent)
    require(not os.path.lexists(out), "source census output already exists")
    scratch = Path(mkdtemp(prefix=".nq-source-census-", dir=out.parent))
    try:
        if ranked is not None and key is not None:
            pin, roles = sealed_roles(ranked, results, key)
            commitments = {}
            lineage = {name: safe[name] for name in ("protocol_sha256", "metadata_sha256", "history_ledger_sha256", "tokenizer_sha256",
                                                       "tokenizer_config_sha256", "graph_sha256", "geometry_sha256", "annotation_sha256")}
            for name, entries in roles.items():
                commitments[name] = write_private(scratch / f"{name}.private.json", {"study": MEMBERSHIP_STUDY, **lineage,
                    "role": name, "candidate_scope": "provisional_known_overlap_only", "first_passing_prefix": safe["first_passing_prefix"],
                    "membership_key_sha256": pin, "rows": entries})
            safe = {**safe, "provisional_membership_sealed": True, "membership_key_sha256": pin, "membership_files_sha256": commitments}
        else:
            safe = {**safe, "provisional_membership_sealed": False}
        digest = write_private(scratch / "source-capacity.safe.json", safe)
        require(not os.path.lexists(out), "source census output already exists")
        os.rename(scratch, out)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    return digest


def module_hash(module):
    with ordinary_file(Path(module.__file__)) as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(args):
    require(args.seal == (args.hmac_key is not None), "only a requested provisional role seal uses an owner HMAC key")
    require((args.extra_ledger is None) == (args.extra_ledger_sha256 is None), "additional history needs an independent complete SHA-256")
    pinned_bytes(args.protocol, args.protocol_sha256, check_only=True)
    owner_directory(args.out.parent)
    require(not os.path.lexists(args.out), "source census output already exists")
    metadata = metadata_rows(decode_json(pinned_bytes(args.metadata, args.metadata_sha256)), args.max_prefix)
    known, _, history_report = history.trusted_reservations(args.nq_manifests)
    extra_report = {"named_sources": {}, "unavailable": {}}
    if args.extra_ledger is not None:
        extra, extra_report = parse_extra(decode_json(pinned_bytes(args.extra_ledger, args.extra_ledger_sha256, private=True)))
        known += tuple(extra)
    key = owner_key(args.hmac_key) if args.seal else None
    tokenizer = tokenizer_at(args.tokenizer_root)
    helpers = geometry.load_archived_helpers()
    with ExitStack() as stack:
        def member(name):
            return open_shard(stack, args.shard_root, name, metadata[name])

        def renderer(row):
            return geometry.render_candidate(row, tokenizer, helpers)

        prefixes, ranked, results = run_prefixes(member, args.max_prefix, known, renderer)
    final = prefixes[-1]
    safe = {"study": STUDY, "protocol_sha256": args.protocol_sha256, "metadata_sha256": args.metadata_sha256,
            "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "graph_sha256": module_hash(graph),
            "history_projector_sha256": module_hash(history), "annotation_sha256": module_hash(annotation),
            "geometry_sha256": module_hash(geometry), "tokenizer_sha256": TOKENIZER_PIN, "tokenizer_config_sha256": TOKENIZER_CONFIG_PIN,
            "history_ledger_sha256": args.extra_ledger_sha256, "source_metadata": [metadata[name] for name in final["shards"]],
            "historical_nq": history_report, "additional_known_history": extra_report, "overlap_scope": "authenticated_known_roles_only",
            "scope_limits": list(BASELINE_LIMITS), "witness_graph_policy": WITNESS_POLICY, "prefixes": prefixes,
            "first_passing_prefix": final["prefix"] if ranked is not None else None,
            "status": "provisional_capacity_pass" if ranked is not None else "registered_rule_stopped" if final["prefix"] == 6
                      else "expand_only_to_next_registered_prefix",
            "model_run": False, "mechanism_or_score_used": False, "observer_review": "not_run", "worker_tokens_materialized": False}
    print(publish(args.out, safe, ranked, results, key), "source-capacity.safe.json")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("protocol", "metadata", "shard-root", "nq-manifests", "tokenizer-root", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("protocol-sha256", "metadata-sha256"):
        cli.add_argument(f"--{name}", required=True)
    for name in ("extra-ledger", "hmac-key"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--extra-ledger-sha256")
    cli.add_argument("--max-prefix", type=int, choices=(2, 4, 6), default=2)
    cli.add_argument("--seal", action="store_true")
    run(cli.parse_args())


if __name__ == "__main__":
    main()
