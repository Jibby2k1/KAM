"""Owner-only census of two affirmative MAVEN-Arg event–argument links."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import unicodedata
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


STUDY = "kam-maven-arg-native-role-capacity-v1"
REVISION = "b2672448a933510c815f45322ced6226a3ffef9e"
PUBLISHER_OBJECT = "google-drive:1JmSbAimW4STxp0eqsCfN_JE9MAfCy4hB"
ARCHIVE_NAME = "MAVEN-Arg.zip"
ARCHIVE_PIN = "d535cee2ea29293e5f20339a851be021328197a1b3148dc771510324f7ec53f1"
ARCHIVE_BYTES = 33_611_154
LIMIT = 512
MAX_SOURCE_ROWS = 20_000
MAX_MEMBER_BYTES = 256 * 2**20
MAX_LINE_BYTES = 2**20
MAX_SELECTED_WORDS = 1_200_000
MIN_COMPONENTS = 32
MIN_HARD_COMPONENTS = 12
HASH = re.compile(r"[0-9a-f]{64}\Z")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
TOPIC_SUFFIX = re.compile(r"\s*\([^()]*\)\s*$")
BAD_TYPES = {"other", "unknown", "misc", "miscellaneous"}
PRONOUNS = set("he her hers him his i it its me my our ours she their theirs them they us we you your yours".split())
BASELINES = ("nearest_mention", "sole_same_segment_mention", "most_mentions", "first_mention", "shorter_option")
HISTORY_KINDS = ("title", "body", "passage")
EOF = object()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def words(value):
    return tuple(WORDS.findall(unicodedata.normalize("NFKC", value).casefold()))


def normalize(value):
    return " ".join(words(value))


def digest(data):
    return sha256(data).hexdigest()


def text_digest(value):
    return digest(value.encode("utf-8"))


def identity_hash(tag, value):
    return text_digest(f"{STUDY}:{tag}\0{value}")


def file_sha(handle):
    handle.seek(0)
    hasher = sha256()
    while chunk := handle.read(2**20):
        hasher.update(chunk)
    handle.seek(0)
    return hasher.hexdigest()


def regular(path, *, owner_only=False, max_bytes=MAX_MEMBER_BYTES):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    handle = os.fdopen(fd, "rb")
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= max_bytes, "unexpected file type or byte size")
        if owner_only:
            require(info.st_uid == os.getuid() and not info.st_mode & 0o077, "training data must be owner-only")
        return handle
    except BaseException:
        handle.close()
        raise


def pinned_json(path, pin, *, owner_only=False):
    require(type(pin) is str and HASH.fullmatch(pin), "expected frozen lowercase SHA-256")
    with regular(path, owner_only=owner_only) as handle:
        raw = handle.read()
    require(digest(raw) == pin, "JSON input differs from frozen SHA-256")
    return json.loads(raw)


def checked_authority(lock):
    expected = {"study", "publisher_revision", "publisher_version", "publisher_object",
                "archive_filename", "archive_sha256", "archive_bytes", "train_member", "train_bytes", "train_sha256",
                "intended_use_basis", "history_sha256"}
    require(set(lock) == expected and lock["study"] == STUDY and lock["publisher_revision"] == REVISION
            and lock["publisher_version"] == "1.0" and lock["publisher_object"] == PUBLISHER_OBJECT
            and lock["intended_use_basis"] == "acl-2024-ethical-considerations:event-argument-research",
            "invalid publisher identity or research-use authority")
    require(all(type(lock[k]) is str and HASH.fullmatch(lock[k])
                for k in ("archive_sha256", "train_sha256", "history_sha256")), "missing actual archive, member or history pin")
    require(type(lock["archive_bytes"]) is int and
            (lock["archive_filename"], lock["archive_bytes"], lock["archive_sha256"]) ==
            (ARCHIVE_NAME, ARCHIVE_BYTES, ARCHIVE_PIN), "publisher archive metadata differs from the verified Drive object")
    require(type(lock["train_member"]) is str, "expected the exact publisher training-member path")
    member = PurePosixPath(lock["train_member"])
    require(not member.is_absolute() and ".." not in member.parts and member.name == "train.jsonl"
            and str(member) == lock["train_member"]
            and type(lock["train_bytes"]) is int and 0 < lock["train_bytes"] <= MAX_MEMBER_BYTES,
            "admit only the declared publisher training member")
    return lock


def verify_archive_training_member(path, lock):
    with regular(path, owner_only=True, max_bytes=lock["archive_bytes"]) as handle:
        require(os.fstat(handle.fileno()).st_size == lock["archive_bytes"] and file_sha(handle) == lock["archive_sha256"],
                "owner archive does not match the frozen publisher object")
        with ZipFile(handle) as archive:
            train = [item for item in archive.infolist() if PurePosixPath(item.filename).name == "train.jsonl"]
            require(len(train) == 1, "expected a single publisher training member")
            (info,) = train
            require(info.filename == lock["train_member"] and info.file_size == lock["train_bytes"]
                    and info.compress_type in (ZIP_STORED, ZIP_DEFLATED) and not info.flag_bits & 1,
                    "training member path, byte length or ZIP encoding changed")
            with archive.open(info) as member:
                require(file_sha(member) == lock["train_sha256"], "training member digest differs inside publisher ZIP")
        require(file_sha(handle) == lock["archive_sha256"], "archive bytes changed during training-member binding")


def checked_history(history):
    require(set(history) == {"study", "fingerprints", "coverage"} and history["study"] == STUDY
            and type(history["coverage"]) is dict
            and set(history["fingerprints"]) == set(HISTORY_KINDS), "invalid historical reservations")
    for key, entries in history["fingerprints"].items():
        require(type(entries) is list and len(set(entries)) == len(entries)
                and all(type(value) is str and HASH.fullmatch(value) for value in entries),
                "historical reservations must be unique hashes")
    require(all(type(key) is str and type(value) is str and value in ("complete", "partial", "unavailable")
                for key, value in history["coverage"].items()), "unexpected history coverage status")
    require(set(history["coverage"]) == {"hotpotqa", "twowiki", "docred", "wikisql", "ropes"},
            "every named historical exposure must have a coverage decision")
    return {key: set(values) for key, values in history["fingerprints"].items()}, Counter(history["coverage"].values())


def nonempty(value):
    return type(value) is str and bool(value.strip())


def load_line(handle):
    raw = handle.readline(MAX_LINE_BYTES + 1)
    require(len(raw) <= MAX_LINE_BYTES, "training member contains an oversized article")
    return json.loads(raw) if raw else EOF


def sample_catalog(handle, *, limit=LIMIT):
    """Use document IDs and titles only in the roster pass."""
    require(0 < limit <= LIMIT, "sampling exceeds the frozen development cap")
    entries = {}
    handle.seek(0)
    while True:
        offset = handle.tell()
        row = load_line(handle)
        if row is EOF:
            break
        require(type(row) is dict and nonempty(row.get("id")) and nonempty(row.get("title"))
                and row["id"] not in entries and len(entries) < MAX_SOURCE_ROWS,
                "invalid or duplicate publisher document identity")
        entries[row["id"]] = (row["title"], offset)
    ordering = sorted(entries, key=lambda value: (identity_hash("article", value), value))
    return len(entries), [(key, *entries[key]) for key in ordering[:limit]]


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Entity:
    kind: str
    mentions: tuple[Span, ...]


@dataclass(frozen=True)
class Event:
    event_id: str
    kind: tuple[int, str]
    triggers: tuple[Span, ...]
    roles: dict


@dataclass(frozen=True)
class Document:
    title: str
    body: str
    events: tuple[Event, ...]
    entities: dict


def overlap(a, b):
    return a.start < b.end and b.start < a.end


def offsets(body, pair, expected):
    require(type(pair) is list and len(pair) == 2 and all(type(x) is int for x in pair) and nonempty(expected),
            "invalid publisher span shape")
    start, end = pair
    require(0 <= start < end <= len(body) and body[start:end] == expected,
            "native source offset failed its exact character round trip")
    return Span(start, end, expected)


def mentions(body, rows, name, seen_ids):
    require(type(rows) is list and bool(rows), "missing publisher mention list")
    spans = []
    for row in rows:
        key = row["id"]
        require(nonempty(key) and key not in seen_ids, "duplicate publisher mention identity")
        seen_ids.add(key)
        spans.append(offsets(body, row["offset"], row[name]))
    require(len(set(spans)) == len(spans), "duplicate mention extent inside publisher cluster")
    return tuple(sorted(spans, key=lambda span: (span.start, span.end)))


def decode_document(row, key, title):
    require(row["id"] == key and row["title"] == title and nonempty(row.get("document"))
            and type(row.get("events")) is list and type(row.get("entities")) is list,
            "publisher train row changed or lacks owner annotation")
    body = row["document"]
    entities, entity_mentions = {}, set()
    for entity in row["entities"]:
        reference, kind = entity["id"], entity["type"]
        require(nonempty(reference) and nonempty(kind) and reference not in entities, "invalid entity cluster identity")
        entities[reference] = Entity(kind, mentions(body, entity["mention"], "mention", entity_mentions))
    events, by_type, event_ids, trigger_ids = [], {}, set(), set()
    for event in row["events"]:
        identity, number, kind, roles = event["id"], event["type_id"], event["type"], event["argument"]
        require(nonempty(identity) and identity not in event_ids and type(number) is int and number >= 0
                and nonempty(kind) and by_type.get(number, kind) == kind and type(roles) is dict,
                "invalid event cluster, role table or publisher type")
        event_ids.add(identity)
        by_type[number] = kind
        for role, arguments in roles.items():
            require(nonempty(role) and type(arguments) is list, "invalid publisher argument role")
            for argument in arguments:
                if set(argument) == {"entity_id"}:
                    require(argument["entity_id"] in entities, "event role points to an unknown entity")
                else:
                    require(set(argument) == {"content", "offset"}, "unknown source argument representation")
                    offsets(body, argument["offset"], argument["content"])
        triggers = mentions(body, event["mention"], "trigger_word", trigger_ids)
        events.append(Event(identity, (number, kind), triggers, roles))
    return Document(title, body, tuple(sorted(events, key=lambda event: event.event_id)), entities)


def useful_mentions(entity):
    return tuple(span for span in entity.mentions if words(span.text) and normalize(span.text) not in PRONOUNS)


def alias(span_list):
    """A candidate string is picked without seeing a queried event."""
    return min(span_list, key=lambda span: (-len(words(span.text)), -len(span.text), span.start)).text


def contains_word_phrase(text, phrase):
    return f" {phrase} " in f" {normalize(text)} "


def segment_index(segment_starts, point):
    return sum(begin <= point for begin in segment_starts)


def nearest_dist(anchor, spans):
    return min(max(anchor.start - mention.end, mention.start - anchor.end, 0) for mention in spans)


def winner(a, b, *, prefer_small=True):
    if a == b:
        return None
    return int(a > b) if prefer_small else int(a < b)


def same_segment_winner(anchor, by_option, starts):
    segment = segment_index(starts, anchor.start)
    present = [any(segment_index(starts, span.start) == segment for span in spans) for spans in by_option]
    return winner(*present, prefer_small=False)


def audit_baseline(predictions):
    return {"strict": sum(predictions[i] == i for i in (0, 1)) == 2,
            "correct_views": sum(predictions[i] == i for i in (0, 1)),
            "tied_views": sum(result is None for result in predictions)}


@dataclass(frozen=True)
class Family:
    options: tuple[str, str]
    kind: tuple[int, str]
    role: str
    same_trigger_bytes: bool
    compatible_width: bool
    separate_trigger_segments: bool
    lexical_overlap: bool
    baselines: dict

    @property
    def passes(self):
        return (self.same_trigger_bytes and self.compatible_width and self.separate_trigger_segments
                and not self.lexical_overlap)

    @property
    def hard(self):
        return (self.passes and not self.baselines["nearest_mention"]["strict"]
                and not self.baselines["sole_same_segment_mention"]["strict"])


def match_candidates(entities, ids):
    options = [entities[key] for key in ids]
    if options[0].kind != options[1].kind or normalize(options[0].kind) in BAD_TYPES:
        return None, "entity_type_or_uninformative_type"
    mentions_by_option = tuple(useful_mentions(entity) for entity in options)
    if not all(mentions_by_option):
        return None, "missing_visible_nonpronoun_option"
    surfaces = [{normalize(item.text) for item in mentions} for mentions in mentions_by_option]
    if surfaces[0] & surfaces[1] or any(overlap(a, b) for a in mentions_by_option[0] for b in mentions_by_option[1]):
        return None, "candidate_alias_or_extent_collision"
    names = tuple(alias(mentions) for mentions in mentions_by_option)
    canonical = {normalize(name) for name in names}
    if any(normalize(span.text) in canonical
           for identity, other in entities.items() if identity not in ids for span in useful_mentions(other)):
        return None, "canonical_alias_shared_with_third_cluster"
    return (names, mentions_by_option), None


def choose_anchors(left, right, starts):
    possible = ((a, b) for a in left.triggers for b in right.triggers if not overlap(a, b))
    return min(possible, key=lambda pair: (
        pair[0].text != pair[1].text,
        segment_index(starts, pair[0].start) == segment_index(starts, pair[1].start),
        pair[0].start, pair[1].start, pair[0].end, pair[1].end,
    ), default=None)


def make_family(event_kind, role, anchors, candidate, starts):
    options, spans = candidate
    lexical = any(contains_word_phrase(trigger.text + " " + role, normalize(option))
                  for trigger in anchors for option in options)
    units = tuple(len(words(value)) for value in options)
    baseline_predictions = {
        "nearest_mention": [winner(*(nearest_dist(anchor, option) for option in spans)) for anchor in anchors],
        "sole_same_segment_mention": [same_segment_winner(anchor, spans, starts) for anchor in anchors],
        "most_mentions": [winner(*(len(option) for option in spans), prefer_small=False)] * 2,
        "first_mention": [winner(*(option[0].start for option in spans))] * 2,
        "shorter_option": [winner(*units)] * 2,
    }
    return Family(options, event_kind, role, anchors[0].text == anchors[1].text, abs(units[0] - units[1]) <= 1,
                  segment_index(starts, anchors[0].start) != segment_index(starts, anchors[1].start),
                  lexical, {key: audit_baseline(value) for key, value in baseline_predictions.items()})


def families_for(doc):
    counts, reasons = Counter(), Counter()
    by_role = defaultdict(list)
    for event in doc.events:
        for role, arguments in event.roles.items():
            if len(arguments) == 1 and set(arguments[0]) == {"entity_id"}:
                by_role[event.kind, role].append((event, arguments[0]["entity_id"]))
    starts = tuple(match.end() for match in SENTENCE.finditer(doc.body))
    eligible = []
    for (_, role), entries in sorted(by_role.items()):
        for (left, a), (right, b) in combinations(entries, 2):
            counts["same_event_type_and_singleton_role_pairs"] += 1
            if a == b:
                reasons["same_annotated_entity"] += 1
                continue
            candidate, obstruction = match_candidates(doc.entities, (a, b))
            if obstruction:
                reasons[obstruction] += 1
                continue
            counts["different_typed_unambiguous_option_pairs"] += 1
            anchors = choose_anchors(left, right, starts)
            if anchors is None:
                reasons["no_disjoint_trigger_pair"] += 1
                continue
            pair = make_family(left.kind, role, anchors, candidate, starts)
            counts["exact_trigger_copy_pairs"] += pair.same_trigger_bytes
            counts["matched_length_pairs"] += pair.compatible_width
            counts["disjoint_trigger_segments_pairs"] += pair.separate_trigger_segments
            counts["query_answer_surface_overlap_pairs"] += pair.lexical_overlap
            counts["qualified_pairs"] += pair.passes
            counts["hard_geometry_pairs"] += pair.hard
            if pair.passes:
                eligible.append(pair)
    return counts, reasons, eligible


class Components:
    def __init__(self, count):
        self.parent = list(range(count))

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def add(self, left, right):
        a, b = sorted((self.root(left), self.root(right)))
        self.parent[b] = a


def ngrams(tokens, width):
    return {sha256(" ".join(window).encode("utf-8")).digest()
            for window in zip(*(tokens[i:] for i in range(width)))}


def repeated_edges(prior, patterns, i, graph, metrics, category):
    for pattern in patterns:
        previous = prior.setdefault(pattern, i)
        if previous != i:
            graph.add(previous, i)
            metrics[category].add((previous, i))


def normalized_passages(body):
    return {normalize(text) for text in re.split(r"\n+", body) if len(words(text)) >= 24}


def audit_documents(docs, history):
    count = len(docs)
    primary, adverse = Components(count), Components(count)
    shared = {name: {} for name in ("title", "body", "paragraph", "broad_title", "substring", "option_pair")}
    edges = defaultdict(set)
    shingles, sizes = defaultdict(list), []
    reserved, qualified, hard = set(), set(), set()
    counts, rejections, historical_matches = Counter(), Counter(), Counter()
    baseline_totals, representatives = defaultdict(Counter), []
    processed_words = 0
    for i, doc in enumerate(docs):
        tokens, title = words(doc.body), normalize(doc.title)
        processed_words += len(tokens)
        require(processed_words <= MAX_SELECTED_WORDS, "selected article word budget exceeded")
        passages = normalized_passages(doc.body)
        per_doc, reasons, families = families_for(doc)
        counts.update(per_doc)
        rejections.update(reasons)
        hashes = {"title": {text_digest(title)}, "body": {text_digest(" ".join(tokens))},
                  "passage": {text_digest(value) for value in passages}}
        overlaps = {key for key in HISTORY_KINDS if hashes[key] & history[key]}
        contiguous = ngrams(tokens, 24)
        if any(stamp.hex() in history["passage"] for stamp in contiguous):
            overlaps.add("registered_24_word_passage")
        if overlaps:
            reserved.add(i)
            historical_matches.update(overlaps)
        if families:
            qualified.add(i)
            if any(family.hard for family in families):
                hard.add(i)
            representative = next((family for family in families if family.hard), families[0])
            representatives.append((i, representative))
            for name, result in representative.baselines.items():
                baseline_totals[name].update(result)

        repeated_edges(shared["title"], (title,), i, primary, edges, "normalized_title")
        repeated_edges(shared["body"], hashes["body"], i, primary, edges, "exact_body")
        repeated_edges(shared["paragraph"], hashes["passage"], i, primary, edges, "exact_paragraph")
        patterns = ngrams(tokens, 5)
        sizes.append(len(patterns))
        prior_counts = Counter(j for pattern in patterns for j in shingles[pattern])
        for j, intersection in prior_counts.items():
            if 100 * intersection >= 65 * (sizes[j] + sizes[i] - intersection):
                primary.add(j, i)
                edges["whole_document_jaccard"].add((j, i))
        for pattern in patterns:
            shingles[pattern].append(i)

        topic = normalize(TOPIC_SUFFIX.sub("", doc.title))
        repeated_edges(shared["broad_title"], (topic,), i, adverse, edges, "parenthetical_topic")
        repeated_edges(shared["substring"], contiguous, i, adverse, edges, "repeated_24_token_passage")
        options = {tuple(sorted(normalize(value) for value in family.options)) for family in families}
        repeated_edges(shared["option_pair"], options, i, adverse, edges, "same_two_option_surfaces")

    for i in range(count):
        adverse.add(i, primary.root(i))

    def component_summary(graph):
        roots = [graph.root(i) for i in range(count)]
        bad = {roots[i] for i in reserved}
        eligible = {roots[i] for i in qualified} - bad
        hard_eligible = {roots[i] for i in hard} - bad
        sizes = Counter(roots)
        return {
            "all_components": len(sizes), "largest_component_articles": max(sizes.values(), default=0),
            "historically_reserved_components": len(bad),
            "articles_in_historically_reserved_components": sum(sizes[key] for key in bad),
            "qualified_components": len(eligible), "hard_geometry_components": len(hard_eligible),
        }

    groups = {"primary": component_summary(primary), "adverse": component_summary(adverse)}
    strict = groups["adverse"]
    return {
        "funnel_pair_counts": dict(sorted(counts.items())), "pair_rejection_counts": dict(sorted(rejections.items())),
        "article_counts": {"any_qualified_pair": len(qualified), "any_hard_geometry_pair": len(hard),
                           "direct_historical_matches": len(reserved)},
        "direct_historical_matches_by_fingerprint_kind": dict(sorted(historical_matches.items())),
        "components": groups, "distinct_recorded_edge_pairs_by_reason": {
            name: len(pairs) for name, pairs in sorted(edges.items())
        },
        "representative_baseline_counts_before_component_exclusion": dict(baseline_totals),
        "query_without_anchor_position": {
            "literal_same_trigger_families": len(representatives),
            "unavoidable_max_correct_views_for_deterministic_prediction": len(representatives),
            "strict_family_success_ceiling": 0,
        },
        "development_geometry_gate_passes": strict["qualified_components"] >= MIN_COMPONENTS
            and strict["hard_geometry_components"] >= MIN_HARD_COMPONENTS,
    }


def run(source, lock, history, *, limit=LIMIT, allow_small_fixture=False):
    with regular(source, owner_only=True) as handle:
        require(os.fstat(handle.fileno()).st_size == lock["train_bytes"] and file_sha(handle) == lock["train_sha256"],
                "owner file does not match the frozen publisher training member")
        total, catalog = sample_catalog(handle, limit=limit)
        require(allow_small_fixture or len(catalog) == LIMIT, "the pinned train member cannot supply 512 articles")
        selected = []
        for key, title, offset in catalog:
            handle.seek(offset)
            selected.append(decode_document(load_line(handle), key, title))
        result = audit_documents(selected, history)
        require(file_sha(handle) == lock["train_sha256"], "source bytes changed during census")
    roster = json.dumps([key for key, _, _ in catalog], separators=(",", ":"), ensure_ascii=False).encode()
    return {"publisher_training_articles": total, "development_articles": len(catalog),
            "ordered_development_roster_sha256": digest(roster), **result}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--source-lock", required=True, type=Path)
    parser.add_argument("--source-lock-sha256", required=True)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    lock = checked_authority(pinned_json(args.source_lock, args.source_lock_sha256, owner_only=True))
    history_input = pinned_json(args.history, lock["history_sha256"], owner_only=True)
    history, coverage = checked_history(history_input)
    coverage_by_dataset = history_input["coverage"]
    del history_input
    require(not args.out.exists() and args.out.name.endswith(".safe.json"), "choose a fresh safe output path")
    verify_archive_training_member(args.archive, lock)
    report = run(args.train, lock, history)
    report.update({"study": STUDY, "scope": "bounded publisher-train development geometry only",
                   "source_lock_sha256": args.source_lock_sha256, "train_sha256": lock["train_sha256"],
                   "publisher_archive_sha256": lock["archive_sha256"], "archive_training_binding_verified": True,
                   "history_sha256": lock["history_sha256"], "history_coverage_status_counts": dict(coverage),
                   "history_coverage_by_dataset": coverage_by_dataset,
                   "publisher_revision": REVISION, "publication": "aggregate counts only",
                   "protocol_thresholds": {"articles": LIMIT, "eligible_components": MIN_COMPONENTS,
                                           "hard_geometry_components": MIN_HARD_COMPONENTS},
                   "held_rows_opened": False, "model_run": False, "row_records_exported": False,
                   "semantic_review_completed": False})
    raw = (json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    with os.fdopen(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
