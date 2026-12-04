"""Authenticate MATRES author files and publish source capacity counts only."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from html import unescape
from html.parser import HTMLParser
from io import StringIO
import json
import os
from pathlib import Path
import re
import stat
import sys
import unicodedata


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "matres_torque_article_overlap"))
import project_overlap as prior


PROTOCOL_SHA = "03a8df6762ac9985bd6180e0ad5e23067fe961890a981648963975f0bbdb8313"
OVERLAP_RECEIPT_SHA = "b41d16e1ba780958ab7603786eca2b65f0a3af56a6b6f9ca8a27a811a900e7f1"
OVERLAP_CODE_SHA = "34044a2a97e2a16c110f432c8aa02f2459a110b7626d4d24767eda0470665f2c"
COMMIT = "e2b87316ba7b30093bc9ffbc340e6550cab79f67"
OBJECTS = {
    "csv": (427426, "7f00e5dc3c6e1e8b9066aa9ae7689985521d0302"),
    "original": (302877, "56c6626f1e8d1fd1b1f9bf9d1796c9c4eca88bc6"),
    "perturbed": (514658, "2afdfeac6edbd4fb447809fcf4908654f5d5a14e"),
}
LABELS = {"before": "BEFORE", "after": "AFTER", "simultaneous": "EQUAL", "vague": "VAGUE"}
REVERSE = {"BEFORE": "AFTER", "AFTER": "BEFORE", "EQUAL": "EQUAL", "VAGUE": "VAGUE"}
DOMAIN = b"kam-matres-temporal-trio-v1\0"
SENTENCES = re.compile(r"(?<=[.!?])\s+")
WORDS = re.compile(r"\w+")
UNIT = re.compile(r"[A-Za-z0-9_.-]+\Z")
RECORD = re.compile(
    r'<SENTENCE UNITID="([^"<>]+)" DOCID="([^"<>]+)" SOURCE="E1" TARGET="E2" SOURCESENTID="0" '
    r'TARGETSENTID="([01])" LABEL="(BEFORE|AFTER|EQUAL|VAGUE)" SENTDIFF="([01])" PERTURB="([^"<>]*)">([^<]*) </SENTENCE>'
)
REASONS = {"order": r"\border\b", "cue": r"\b(?:indicators?|connectives?|temporal conjunctions?)\b",
           "tense": r"\btense\b", "other": r"\b(?:timex|words?|verbs?|other)\b"}
CUES = frozenset(tuple(x.split()) for x in ("before", "after", "once", "when", "since", "until", "earlier", "later",
                                           "previously", "subsequently", "beforehand", "afterward", "afterwards",
                                           "prior to", "following", "subsequent to"))


class Stop(ValueError):
    """Source-safe failure that never identifies any individual record."""


def require(ok, issue):
    if not ok:
        raise Stop(issue)


def digest(raw):
    return sha256(raw).hexdigest()


def serial(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def words(value):
    return tuple(WORDS.findall(unicodedata.normalize("NFKC", value).casefold()))


@dataclass(frozen=True)
class Tape:
    key: tuple
    label: str
    reason: str
    triggers: tuple


@dataclass(frozen=True)
class Visible:
    paragraphs: tuple
    trigger_words: tuple

    @property
    def tokens(self):
        return words(" ".join(self.paragraphs))


class BodyGraph(HTMLParser):
    """Project the converter's selected paragraphs and <strong> spans."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = None
        self.selected = False
        self.triggers = []
        self.active = None
        self.paragraphs = []
        self.anchors = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            require(self.parts is None, "Unbalanced author paragraph")
            self.parts = []
            self.selected = False
            self.triggers = []
        elif tag == "span" and self.parts is not None:
            self.selected = True
        elif tag == "strong" and self.parts is not None:
            require(self.active is None, "Nested author event marker")
            self.active = []

    def handle_data(self, data):
        if self.parts is not None:
            self.parts.append(data)
        if self.active is not None:
            self.active.append(data)

    def handle_endtag(self, tag):
        if tag == "strong" and self.parts is not None:
            require(self.active is not None, "Unmatched author event marker")
            self.triggers.append(words("".join(self.active)))
            self.active = None
        elif tag == "p":
            require(self.parts is not None and self.active is None, "Incomplete author paragraph")
            if self.selected:
                self.paragraphs.append("".join(self.parts))
                self.anchors.extend(self.triggers)
            self.parts = None


def read_body(body):
    try:
        parser = BodyGraph()
        for segment in body.split("<p>"):
            if "<span" in segment:
                # Match the author converter's literal paragraph boundaries.
                parser.feed("<p>" + segment.replace("</p>", "") + "</p>")
        parser.close()
        require(parser.parts is None and 1 <= len(parser.paragraphs) <= 2,
                "Author body does not contain one or two complete marked paragraphs")
    except (Stop, ValueError):
        return None
    return Visible(tuple(parser.paragraphs), tuple(parser.anchors))


def group_key(doc, unit):
    require(UNIT.fullmatch(unit) is not None, "Invalid author unit identity")
    return prior.canonical(doc), unit


def decode_tape(raw, count):
    lines = raw.decode("utf-8-sig").splitlines()
    require(len(lines) == count + 2 and lines[0] == "<DATA>" and lines[-1] == "</DATA>", "Unexpected author tape root frame")
    records = []
    for line in lines[1:-1]:
        match = RECORD.fullmatch(line)
        require(match is not None and match[3] == match[5], "Unexpected author sentence record schema")
        tokens = [t.split("///") for t in match[7].split()]
        require(tokens and all(len(t) == 4 and t[-1] in {"B", "A", "M", "E1", "E2"} for t in tokens),
                "Unexpected author token frame")
        triggers = [(words(unescape(token)), flag) for token, _, _, flag in tokens if flag in {"E1", "E2"}]
        require([flag for _, flag in triggers] == ["E1", "E2"], "Unexpected author event positions")
        records.append(Tape(group_key(match[2], match[1]), match[4], match[6], tuple(key for key, _ in triggers)))
    return records


def aligned_source(raw, original, edits):
    csv.field_size_limit(max(csv.field_size_limit(), len(raw)))
    table = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
    mandatory = {"_unit_id", "bodygraph", "docid", "decision", "modified bodygraph", "new decision", "reason"}
    require(set(table.fieldnames or ()) == mandatory | {""}, "Unexpected author CSV header")
    groups = defaultdict(list)
    modified = [row for row in table if (row["modified bodygraph"] or "").strip()]
    for row, edit in zip(modified, edits, strict=True):
        key = group_key(row["docid"], row["_unit_id"])
        original_label = LABELS.get(row["decision"].strip())
        edited_label = LABELS.get(row["new decision"].strip())
        reason_matches = row["reason"] == edit.reason or (not row["reason"].strip() and edit.reason == "nan")
        require(key == edit.key and original_label is not None and edited_label == edit.label and reason_matches,
                "Author CSV and edited tape disagree on identity, label, or edit type")
        groups[key].append((row["bodygraph"], original_label, row["modified bodygraph"], edit))
    require(len(groups) == len(original) and len({x.key for x in original}) == len(original), "Author original group inventory differs")
    for anchor, key in zip(original, groups, strict=True):
        require(anchor.key == key and anchor.label == groups[key][0][1] and not anchor.reason,
                "Author CSV and original tape disagree on identity or label")
    return groups


def selected_field(frame, name):
    raw = frame.next()
    require(raw.startswith(b'"'), f"Expected authorized {name} string")
    value = json.loads(raw)
    require(type(value) is str and bool(value), f"Expected nonempty authorized {name}")
    return value


def torque_history(raw):
    frame = prior.Framing(raw)
    seen, rows = set(), {}
    for key in frame.keys():
        require(key not in seen, "Duplicate TORQUE passage key")
        seen.add(key)
        passage, identity = None, None
        for field in frame.keys():
            if field == b'"passage"':
                require(passage is None, "Duplicate TORQUE passage text field")
                passage = selected_field(frame, "passage")
            elif field == b'"events"':
                require(identity is None, "Duplicate TORQUE events object")
                identity = prior.read_id(frame)
            else:
                frame.skip()
        require(identity and passage and identity not in rows, "Missing or duplicate TORQUE history record")
        rows[identity] = passage
    frame.expect(b"")
    return prior.torque_articles(rows.keys()), list(rows.values())


def segments(paragraphs):
    parts = [value for p in paragraphs for sentence in SENTENCES.split(p) if (value := words(sentence))]
    result = {part for part in parts if len(part) >= 8}
    result.update(a + b for a, b in zip(parts, parts[1:]) if len(a) + len(b) >= 8)
    return result


def has_subsequence(haystack, needle):
    return any(word == needle[0] and haystack[i:i + len(needle)] == needle for i, word in enumerate(haystack))


def historical_quarantine(contexts, source_docs, passages):
    source_full = [needle for text in passages if len(needle := words(text)) >= 8]
    source_segments = set().union(*(segments([passage]) for passage in passages))
    recent = defaultdict(set)
    markers = defaultdict(set)
    for doc, excerpts in contexts.items():
        if doc in source_docs:
            markers[doc].add("torque_article_id")
        for view in excerpts:
            tokens = view.tokens
            recent[("excerpt", tokens)].add(doc)
            visible_segments = segments(view.paragraphs)
            for signature in visible_segments:
                recent[("segment", signature)].add(doc)
            if source_segments.intersection(visible_segments):
                markers[doc].add("torque_exact_segment")
            if any(has_subsequence(tokens, source) for source in source_full):
                markers[doc].add("torque_full_passage_text")
    for affected in recent.values():
        if len(affected) > 1:
            for doc in affected:
                markers[doc].add("platinum_cross_article_duplicate")
    return markers


def identity(view, tape, original=None):
    marks = view.trigger_words
    if marks != tape.triggers or len(marks) != 2 or marks[0] == marks[1] or any(len(m) != 1 for m in marks):
        return None
    if any(view.tokens.count(mark[0]) != 1 for mark in marks):
        return None
    if original is None:
        return marks, tape.label
    if marks == original:
        return marks, tape.label
    if marks == original[::-1]:
        return marks, REVERSE[tape.label]
    return None


def difference(a, b):
    prefix = 0
    while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    end_a, end_b = len(a), len(b)
    while end_a > prefix and end_b > prefix and a[end_a - 1] == b[end_b - 1]:
        end_a -= 1
        end_b -= 1
    return a[prefix:end_a], b[prefix:end_b]


def blocks_swap(a, b):
    x, y = difference(a, b)
    return len(x) == len(y) and Counter(a) == Counter(b) and any(x[split:] + x[:split] == y for split in range(1, len(x)))


def tags(reason):
    return tuple(key for key, regex in REASONS.items() if re.search(regex, reason.casefold()))


def classify(original, edited, order, edited_order, y, new_y, reason):
    if tags(reason) == ("order",) and edited_order == order[::-1] and new_y == y and blocks_swap(original, edited):
        return "preserving_reorder"
    if tags(reason) == ("cue",) and edited_order == order and new_y == REVERSE[y]:
        before, after = difference(original, edited)
        if before != after and before in CUES and after in CUES:
            return "cue_reversal"
    return None


def mirror(label):
    require(label in ("BEFORE", "AFTER"), "Mirror requested for an ambiguous label")
    propositions = ("A starts before B", "B starts before A")
    options = (propositions, propositions[::-1])
    target = propositions[int(label == "AFTER")]
    letters = tuple("AB"[arm.index(target)] for arm in options)
    require(letters == (("A", "B") if label == "BEFORE" else ("B", "A")), "Mirrored answers misalign")
    return letters


def audit(groups, originals, source_docs, passages):
    contexts = defaultdict(list)
    unpacked = {}
    bad_docs = set()
    counts = Counter()
    for key, rows in groups.items():
        original = read_body(rows[0][0])
        variants = [(read_body(body), tape) for _, _, body, tape in rows]
        if original is None or any(view is None for view, _ in variants):
            bad_docs.add(key[0])  # A potentially matching text cannot be safely projected.
            counts["malformed_bodygraph_groups"] += 1
        contexts[key[0]].extend(view for view in (original, *(v for v, _ in variants)) if view is not None)
        unpacked[key] = (original, variants)
    markers = historical_quarantine(contexts, source_docs, passages)
    for doc in bad_docs:
        markers[doc].add("unprojectable_history_text")
    rosters = defaultdict(list)
    labeled_edits = Counter()
    for tape in originals:
        label, key = tape.label, tape.key
        rows = groups[key]
        original, variants = unpacked[key]
        if markers[key[0]]:
            counts["history_or_duplicate_quarantined_groups"] += 1
            continue
        if len({(b, y) for b, y, _, _ in rows}) != 1:
            counts["inconsistent_original_groups"] += 1
            continue
        registered = identity(original, tape)
        if registered is None:
            counts["original_anchor_unqualified_groups"] += 1
            continue
        order, _ = registered
        rosters[(key[0], original.tokens, order)].append((key, label, variants))
    witnesses = []
    for (doc, base, order), equivalent in rosters.items():
        if len({item[1] for item in equivalent}) != 1:
            counts["conflicting_duplicate_groups"] += len(equivalent)
            continue
        counts["benign_duplicate_groups_folded"] += len(equivalent) - 1
        options = []
        for key, y, variants in equivalent:
            if y not in ("BEFORE", "AFTER"):
                counts["non_directional_groups"] += 1
                continue
            proposal = defaultdict(list)
            repeats = Counter(view.tokens for view, _ in variants)
            for view, tape in variants:
                candidate = identity(view, tape, order)
                if candidate is None:
                    counts["variant_anchor_unqualified"] += 1
                    continue
                edited_order, new_y = candidate
                if repeats[view.tokens] != 1:
                    counts["repeated_variant_quarantined"] += 1
                    continue
                tagged = tags(tape.reason)
                if tagged in (("order",), ("cue",)):
                    labeled_edits["only_" + tagged[0] + "_aligned"] += 1
                chosen = classify(base, view.tokens, order, edited_order, y, new_y, tape.reason)
                if chosen:
                    proposal[chosen].append((view.tokens, mirror(new_y)))
                    labeled_edits[chosen] += 1
            counts["groups_with_preserving_reorder"] += bool(proposal["preserving_reorder"])
            counts["groups_with_true_cue_reversal"] += bool(proposal["cue_reversal"])
            if all(proposal[kind] for kind in ("preserving_reorder", "cue_reversal")):
                select = lambda kind: min(proposal[kind], key=lambda item: digest(DOMAIN + serial((key, item))))
                item = key, mirror(y), select("preserving_reorder"), select("cue_reversal")
                options.append((digest(DOMAIN + serial(item)), key[0]))
        if options:
            witnesses.append(min(options))
    article_count = len({doc for _, doc in witnesses})
    return {
        "source_decision": "source_capacity_pass_pending_dual_semantic_review" if article_count >= 8 and len(witnesses) >= 24
        else "close_below_exploratory_capacity_floor",
        "required_articles": 8, "required_groups": 24, "eligible_articles": article_count, "eligible_groups": len(witnesses),
        "article_reservation_counts_nonexclusive": dict(sorted(Counter(flag for flags in markers.values() for flag in flags).items())),
        "articles_with_any_reservation": sum(bool(flags) for flags in markers.values()),
        "attrition": dict(sorted(counts.items())), "aligned_and_eligible_edit_counts": dict(sorted(labeled_edits.items())),
        "trio_roster_commitment_sha256": digest(DOMAIN + serial(sorted(witnesses))),
    }


def owner_pin(path, byte_count, blob):
    require(not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o600 and path.stat().st_size == byte_count,
            "Source byte count or owner custody mode differs from the registered input")
    raw = path.read_bytes()
    require(len(raw) == byte_count and prior.git_sha(b"blob", raw) == blob, "Author source Git blob differs")
    return raw


def run(args):
    require(digest((HERE / "PROTOCOL.md").read_bytes()) == PROTOCOL_SHA, "Frozen temporal prospect changed")
    require(digest(Path(prior.__file__).read_bytes()) == OVERLAP_CODE_SHA, "Frozen article overlap implementation changed")
    expected = json.loads(prior.pinned(args.overlap_receipt, OVERLAP_RECEIPT_SHA))
    prior.verified_e399()
    manifest = json.loads(prior.pinned(args.commit_metadata, prior.COMMIT_METADATA_SHA256, prior.COMMIT_METADATA_BYTES))
    require((manifest["sha"], manifest["tree"]["sha"]) == (prior.COMMIT_SHA1, prior.TREE_SHA1), "Upstream Platinum root identity changed")
    raw_tree = prior.pinned(args.platinum_metadata, prior.TREE_METADATA_SHA256, prior.TREE_METADATA_BYTES)
    entries = prior.verify_tree(raw_tree, prior.TREE_SHA1, reported_sha=prior.COMMIT_SHA1)
    require(len(entries) == prior.TREE_ENTRIES, "Unexpected upstream metadata completeness")
    platinum = prior.platinum_stems(entries)
    raw_history = owner_pin(args.torque_cache, prior.TORQUE_BYTES, prior.TORQUE_BLOB_SHA1)
    require(digest(raw_history) == prior.TORQUE_SHA256, "Exact historical TORQUE bytes differ")
    history_docs, passages = torque_history(raw_history)
    require(prior.assessment(history_docs, platinum)["matched_platinum_articles"] == expected["matched_platinum_articles"] and
            len(history_docs) == expected["torque_article_roots"] and len(platinum) == expected["platinum_article_stems"],
            "Prior identity reservation does not replay")
    raw = {kind: owner_pin(getattr(args, kind), size, blob) for kind, (size, blob) in OBJECTS.items()}
    first, altered = decode_tape(raw["original"], 239), decode_tape(raw["perturbed"], 401)
    groups = aligned_source(raw["csv"], first, altered)
    articles = {doc for doc, _ in groups}
    require(articles <= platinum, "Author contrast document outside the pinned Platinum roster")
    result = audit(groups, first, history_docs, passages)
    result.update({
        "study": "kam-matres-temporal-trio-source-v1", "phase": "owner_source_census_only",
        "protocol_sha256": PROTOCOL_SHA, "author_commit": COMMIT,
        "prior_article_overlap_sha256": OVERLAP_RECEIPT_SHA, "torque_source_sha256": prior.TORQUE_SHA256,
        "implementation_sha256": digest(Path(__file__).read_bytes()),
        "raw_sha256_by_publisher_member": {kind: digest(value) for kind, value in raw.items()},
        "contrast_group_count": len(groups), "contrast_edit_count": len(altered), "represented_platinum_articles": len(articles),
        "official_original_direction_counts": dict(sorted(Counter(row.label for row in first).items())),
        "released_edit_tag_counts": dict(sorted(Counter("+".join(tags(row.reason)) or "unclassified" for row in altered).items())),
        "official_edited_direction_counts": dict(sorted(Counter(row.label for row in altered).items())),
        "torque_history_passages": len(passages), "torque_history_labels_read": False,
        "model_run": False, "dual_semantic_review_performed": False,
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("csv", "original", "perturbed", "overlap-receipt", "platinum-metadata", "commit-metadata", "torque-cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        raw = (json.dumps(run(args), sort_keys=True, indent=2) + "\n").encode()
        fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(raw)
    except (Stop, prior.Stop) as exc:
        parser.exit(1, f"MATRES source census stopped: {exc}\n")
    except (OSError, TypeError, ValueError, KeyError, AttributeError, RecursionError, csv.Error):
        parser.exit(1, "MATRES source census stopped on malformed or unavailable inputs.\n")
    print("MATRES aggregate source receipt SHA-256", digest(raw))


if __name__ == "__main__":
    main()
