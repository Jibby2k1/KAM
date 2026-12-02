"""Authenticate frozen FinQA ranks and qualify neutral, token-exact oracle/sham inputs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import hmac
from io import BytesIO
from itertools import combinations, permutations
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import unicodedata

import numpy as np
from tokenizers import Tokenizer


STUDY = "kam-finqa-native-value-intervention-e425-v1"
PROTOCOL = "1459f0c174b7c21890823e9b7cb3d55dc0065a48aaf3a4a2216a77ffa54e2a83"
E424_STUDY = "kam-finqa-evidence-rank-e424-v1"
E424_PROTOCOL = "5c657dce17cd97b8c4def52893b29dafd3e7fb771424d4532a59599bbe349fdf"
SOURCE = "b831f786c0a5be0c17d6e93a60bc0a9481c101beef96151e502130129702e873"
WIRE = "5ddf9db8db8771430e999140a47faab339bf692b2b2a7922881075601c87759b"
DEV_FEATURE = "22d7ce30bd6bc78d35575b6c3bc4827b44d940e3276483f747a24401cd79b959"
DEV_TOKENS = "3b5c59254df59aa10134b389c454c0395318c6e25ebd049d9847beb84ec86fa2"
TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
MIN_PAIRS, MIN_COMPONENTS = 40, 30
ROWS, CANDIDATES = 883, 26834
E424_SEEDS = (424013, 424031, 424043, 424057, 424069)
E424_ARMS = [{"arm": "frozen_cosine", "seed": 0}] + [
    {"arm": arm, "seed": seed}
    for arm in ("true", "permuted", "type_calibrated", "query_blind")
    for seed in E424_SEEDS
]
E424_RANK_FIELDS = {"study", "protocol_sha256", "stage_sha256", "selection_sha256",
                    "token_receipt_sha256", "encoding_receipt_sha256", "tokens_sha256",
                    "features_sha256", "blind_input_sha256", "source_safe_sha256", "rows",
                    "candidates", "arms", "ranking_sha256", "native_gold_opened"}
E424_SELECTION_FIELDS = {"study", "protocol_sha256", "stage_sha256", "fit", "tuning", "device_type",
                         "native_dev_opened", "checkpoints", "tuning_frozen_cosine", "tuning_grid",
                         "choices", "null_support_audit", "matched_exposure"}
ROSTER = {"PROSPECTIVE_E425.md", "qualify_e425.py", "fixture_e425.py", "README.md",
          "GENERATED_FIXTURE.safe.json"}
HERE = Path(__file__).resolve().parent
PIN = re.compile(r"[0-9a-f]{64}\Z")
SITE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]{0,63})/([0-9]{4})/page_([0-9]{1,8})\.pdf-([0-9]{1,8})\Z")
WORDS = re.compile(r"[\w]+", re.UNICODE)
NUM = re.compile(r"(?P<value>[+-]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\s*\.\d+)(?P<percent>\s*%)?")
INTRO = (
    'Use the three evidence slots to answer the question. Return only a JSON array of operations. '
    'An operation is ["name","left","right"]. Allowed names are add, subtract, multiply, divide, '
    'exp, greater, table_max, table_min, table_sum, table_average. Use copied numeric text, constants '
    'such as const_1 and const_100, or #0, #1 for earlier operation results. For a table operation, '
    'copy the exact visible row label as left and use none as right. Return [] if the evidence is '
    'insufficient. Example: [["subtract","30","20"],["divide","#0","20"],["multiply","#1","const_100"]].'
)
USER = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
SPECIAL = [128000, 128006, 128007, 128009, 128006, 128007]
NUMBER_ALIASES = str.maketrans({"−": "-", "–": "-", "﹣": "-", "٬": ","})


class Stop(ValueError):
    """A fixed safe reason code."""


def require(ok, code):
    if not ok:
        raise Stop(code)


def sha(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("ascii")


def no_duplicate(pairs):
    obj = {}
    for name, value in pairs:
        require(name not in obj, "duplicate-json-field")
        obj[name] = value
    return obj


def bad_constant(_value):
    raise Stop("nonfinite-json")


def decode(data):
    try:
        return json.loads(data, object_pairs_hook=no_duplicate, parse_constant=bad_constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        if type(exc) is Stop:
            raise
        raise Stop("invalid-json") from None


def is_pin(value):
    return type(value) is str and PIN.fullmatch(value) is not None


def read(path, wanted, limit, *, private=False):
    require(path.is_absolute() and path.parent == path.parent.resolve(), "noncanonical-input-path")
    require(wanted is None or is_pin(wanted), "bad-input-pin")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        meta = os.fstat(file.fileno())
        require(stat.S_ISREG(meta.st_mode) and 0 < meta.st_size <= limit, "input-size-or-type")
        if private:
            require(stat.S_IMODE(meta.st_mode) == 0o600 and meta.st_uid == os.geteuid(),
                    "input-owner-custody")
        data = file.read(limit + 1)
    require(len(data) == meta.st_size and (wanted is None or sha(data) == wanted), "input-digest")
    return data


def verify_stage(wanted):
    raw = read(HERE / "E425_STAGE.sha256", wanted, 4096)
    members = {}
    for row in raw.decode("ascii").splitlines():
        fields = row.split("  ", maxsplit=1)
        require(len(fields) == 2 and is_pin(fields[0]) and fields[1] in ROSTER
                and fields[1] not in members, "stage-roster")
        members[fields[1]] = fields[0]
    require(set(members) == ROSTER and members["PROSPECTIVE_E425.md"] == PROTOCOL,
            "stage-protocol")
    for filename, digest in members.items():
        read(HERE / filename, digest, 128 * 1024)


def load_rank(raw, rows, candidates, arms):
    try:
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            require(set(archive.files) == {"scores", "candidate_indptr", "ranked_ordinals"}
                    and len(archive.files) == 3, "rank-fields")
            scores = archive["scores"]
            ranks = archive["ranked_ordinals"]
            offsets = archive["candidate_indptr"]
    except (ValueError, EOFError, OSError) as exc:
        if type(exc) is Stop:
            raise
        raise Stop("rank-binary") from None
    require(scores.shape == ranks.shape == (arms, candidates) and scores.dtype == np.float32
            and ranks.dtype == np.int32 and offsets.dtype == np.int64 and offsets.shape == (rows + 1,)
            and offsets[0] == 0 and offsets[-1] == candidates and (np.diff(offsets) > 0).all()
            and np.isfinite(scores).all(), "rank-numeric-geometry")
    top = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        # lexsort explicitly expresses original ordinal as the secondary exact-tie key.
        ordinal = np.broadcast_to(np.arange(end - start), (arms, end - start))
        reconstructed = np.lexsort((ordinal, -scores[:, start:end]), axis=1)
        require(np.array_equal(reconstructed, ranks[:, start:end]), "rank-stable-tie-replay")
        top.append(tuple(int(i) for i in reconstructed[0, :3]))
    return offsets, top


def authenticate_e424(rank, selection, selection_pin, stage_pin):
    require(type(rank) is dict and set(rank) == E424_RANK_FIELDS and
            type(selection) is dict and set(selection) == E424_SELECTION_FIELDS, "e424-envelope-fields")
    for envelope in (rank, selection):
        require(envelope["study"] == E424_STUDY and envelope["protocol_sha256"] == E424_PROTOCOL
                and envelope["stage_sha256"] == stage_pin, "e424-envelope-identity")
    require(selection["native_dev_opened"] is False and selection["device_type"] in ("cpu", "cuda")
            and rank["native_gold_opened"] is False and rank["selection_sha256"] == selection_pin
            and rank["blind_input_sha256"] == WIRE and rank["source_safe_sha256"] == SOURCE
            and rank["encoding_receipt_sha256"] == DEV_FEATURE and rank["token_receipt_sha256"] == DEV_TOKENS
            and rank["rows"] == ROWS and rank["candidates"] == CANDIDATES and rank["arms"] == E424_ARMS
            and all(is_pin(rank[k]) for k in ("ranking_sha256", "features_sha256", "tokens_sha256")),
            "e424-rank-upstream-binding")


def normal(text, form="NFKC"):
    return " ".join(unicodedata.normalize(form, text).casefold().split())


def payload(candidate):
    return candidate["text"] if candidate["kind"] == "text" else candidate["author_text"]


def checked_text(text):
    require(type(text) is str, "source-text-type")
    try:
        text.encode("utf-8")
    except UnicodeError:
        raise Stop("source-text-encoding") from None


def pool_fingerprint(candidates, *, normalized):
    def tree(value):
        if type(value) is list:
            return [tree(v) for v in value]
        return normal(value, "NFC") if normalized and type(value) is str else value

    return sha(encode([{k: tree(v) for k, v in c.items() if k != "author_text"} for c in candidates]))


def candidate_ids(candidates):
    ids, state, text_i, table_i, header = [], 0, 0, 0, None
    for ordinal, candidate in enumerate(candidates):
        need_base = {"ordinal", "zone", "kind"}
        require(type(candidate) is dict and type(candidate.get("ordinal")) is int
                and candidate["ordinal"] == ordinal, "candidate-ordinal")
        zone = candidate.get("zone")
        require(zone in ("pre", "post", "table"), "candidate-zone")
        destination = ("pre", "post", "table").index(zone)
        require(destination >= state, "candidate-author-order")
        state = destination
        if state < 2:
            require(set(candidate) == need_base | {"text"} and candidate["kind"] == "text", "text-candidate-fields")
            checked_text(candidate["text"])
            ids.append(f"text_{text_i}")
            text_i += 1
        else:
            require(set(candidate) == need_base | {"corner", "columns", "row_label", "cells", "author_text"}
                    and candidate["kind"] == "table" and type(candidate["columns"]) is list
                    and type(candidate["cells"]) is list, "table-candidate-fields")
            corner, label, columns, cells = (candidate[k] for k in ("corner", "row_label", "columns", "cells"))
            for text in (corner, label, candidate["author_text"], *columns, *cells):
                checked_text(text)
            if table_i == 0:
                header = (corner, columns)
                require(corner == label and columns == cells, "table-header-row")
            require((corner, columns) == header and not any(cell.strip() for cell in cells[len(columns):]),
                    "table-shared-header-or-extra-cell")
            original = (corner + " " if corner else "") + "".join(
                f"the {label} of {head} is {cell} ; " for head, cell in zip(columns, cells))
            require(re.sub(r" +", " ", original).strip() == candidate["author_text"], "table-author-render")
            ids.append(f"table_{table_i}")
            table_i += 1
    require(bool(table_i), "missing-author-table")
    return ids


@dataclass(frozen=True)
class Record:
    question: str
    candidates: list
    own: frozenset
    top: tuple
    component: int
    page: str


def report_components(ledger):
    neighbors = defaultdict(list)
    keys = []
    for i, item in enumerate(ledger):
        pair = (("report", item["report"]), ("pool", item["normalized_candidate_pool_sha256"]))
        keys.append(pair)
        for key in pair:
            neighbors[key].append(i)
    groups, visited, group = [-1] * len(ledger), set(), 0
    for first in range(len(ledger)):
        if groups[first] >= 0:
            continue
        groups[first], pending = group, [first]
        while pending:
            for key in keys[pending.pop()]:
                if key in visited:
                    continue
                visited.add(key)
                for related in neighbors[key]:
                    if groups[related] < 0:
                        groups[related] = group
                        pending.append(related)
        group += 1
    return groups


def load_projection(raw, groups, address, receipt, offsets, top):
    n = len(top)
    require(type(address) is dict and set(address) == {"rows", "structural_twin_ordinal_pairs", "blind_wire_sha256"}
            and address["blind_wire_sha256"] == sha(raw), "ordinal-key-binding")
    wire = [decode(line) for line in raw.splitlines()]
    ledger = [decode(line) for line in groups.splitlines()]
    supports = address["rows"]
    require(type(supports) is list and len(wire) == len(ledger) == len(supports) == n
            and receipt["census"]["questions"] == n
            and receipt["census"]["ordered_candidate_instances"] == offsets[-1], "projection-denominator")
    out, author_ids = [], set()
    group_keys = {"ordinal", "author_id", "company", "report", "page", "component", "candidate_ids",
                  "candidate_pool_sha256", "normalized_candidate_pool_sha256", "normalized_question_sha256"}
    for i, (row, g, sidecar) in enumerate(zip(wire, ledger, supports, strict=True)):
        require(type(row) is dict and set(row) == {"ordinal", "question", "candidates"}
                and type(g) is dict and set(g) == group_keys and type(sidecar) is dict
                and set(sidecar) == {"ordinal", "support_ordinals"} and
                all(type(obj["ordinal"]) is int and obj["ordinal"] == i for obj in (row, g, sidecar)),
                "projection-row-geometry")
        q, choices = row["question"], row["candidates"]
        checked_text(q)
        require(bool(q.strip()) and type(choices) is list and len(choices) == offsets[i + 1] - offsets[i],
                "projection-inventory-length")
        ids = candidate_ids(choices)
        m = SITE.fullmatch(g["author_id"]) if type(g["author_id"]) is str else None
        require(m is not None and g["author_id"] not in author_ids and type(g["component"]) is int
                and g["component"] >= 0, "projection-report-identity")
        company, year, page, _question = m.groups()
        require(g["company"] == company and g["report"] == f"{company}/{year}"
                and g["page"] == f"{company}/{year}/page_{page}.pdf" and g["candidate_ids"] == ids
                and g["candidate_pool_sha256"] == pool_fingerprint(choices, normalized=False)
                and g["normalized_candidate_pool_sha256"] == pool_fingerprint(choices, normalized=True)
                and g["normalized_question_sha256"] == sha(encode(normal(q, "NFC"))), "projection-ledger-parity")
        author_ids.add(g["author_id"])
        own = sidecar["support_ordinals"]
        require(type(own) is list and own and all(type(x) is int and 0 <= x < len(ids) for x in own)
                and own == sorted(set(own)), "authored-support-slot")
        out.append(Record(q, choices, frozenset(own), top[i], g["component"], g["page"]))
    require(report_components(ledger) == [r.component for r in out], "projection-report-graph")
    pairs = address["structural_twin_ordinal_pairs"]
    census = receipt["census"]
    require(type(pairs) is list and len(pairs) == census["native_twins"]["greedy_disjoint_pairs"]
            and len({r.component for r in out}) == census["groups"]["strict_report_components"],
            "projection-pair-or-component-count")
    return out, pairs


def load_native(args):
    require(all(is_pin(p) for p in (args.e424_stage_sha256, args.rank_sha256, args.selection_sha256)),
            "native-pin-shape")
    rank = decode(read(args.rank_receipt, args.rank_sha256, 64 * 1024, private=True))
    selection = decode(read(args.selection, args.selection_sha256, 512 * 1024, private=True))
    authenticate_e424(rank, selection, args.selection_sha256, args.e424_stage_sha256)
    offsets, top = load_rank(read(args.rank_data, rank["ranking_sha256"], 9 * 1024**2, private=True),
                             ROWS, CANDIDATES, len(E424_ARMS))
    receipt = decode(read(args.projection / "source.safe.json", SOURCE, 2 * 1024**2, private=True))
    require(receipt["status"] == "complete_development_source_projection"
            and receipt["source_role"] == "official-development" and receipt["commit"] ==
            "0f16e2867befa6840783e58be38c9efb9229d742"
            and receipt["artifacts"]["blind-wire.jsonl"] == WIRE, "source-commitment")
    files = args.projection / "owner-private"
    def native_bytes(name):
        return read(files / name, receipt["artifacts"][name], 24 * 1024**2, private=True)
    return load_projection(native_bytes("blind-wire.jsonl"), native_bytes("owner-group-index.jsonl"),
                           decode(native_bytes("address-only-intervention.json")), receipt, offsets, top)


@dataclass(frozen=True)
class Signature:
    payload: str
    numbers: frozenset
    row_label: tuple
    visible_words: tuple


def numeric(text):
    out = set()
    cleaned = unicodedata.normalize("NFKC", text).translate(NUMBER_ALIASES)
    for match in NUM.finditer(cleaned):
        literal = "".join(match["value"].replace(",", "").split())
        require(len(literal) <= 128, "numeric-literal-too-long")
        num = Decimal(literal).copy_abs()
        out.add(num)
        if match["percent"]:
            # Scale the exponent exactly without Decimal context rounding.
            digits = num.as_tuple()
            out.add(Decimal((0, digits.digits, digits.exponent - 2)))
    return frozenset(out)


def signature(candidate):
    text = payload(candidate)
    if candidate["kind"] == "text":
        numbers, label = numeric(text), ()
    else:
        label_text = candidate["row_label"]
        numbers = frozenset().union(*(numeric(v) for v in (label_text, *candidate["cells"])))
        label = tuple(WORDS.findall(normal(label_text)))
    return Signature(normal(text), numbers, label, tuple(WORDS.findall(normal(text))))


def contains(words, phrase):
    return bool(phrase) and any(words[i:i + len(phrase)] == phrase
                                for i in range(len(words) - len(phrase) + 1))


def overlaps(first, other):
    return (first.payload == other.payload or bool(first.numbers & other.numbers)
            or contains(first.visible_words, other.row_label)
            or contains(other.visible_words, first.row_label))


def no_marker(text):
    return "<|" not in text and "|>" not in text


def quoted(text):
    checked_text(text)
    require(no_marker(text), "reserved-source-marker")
    # Encode all non-LF Unicode line separators explicitly without changing the decoded string.
    single = json.dumps(text, ensure_ascii=False)
    return "".join(f"\\u{ord(char):04x}" if char in "\u0085\u2028\u2029" else char
                   for char in single)


@dataclass(frozen=True)
class Render:
    raw: str
    ids: tuple
    chars: tuple
    tokens: tuple


def renderer(tokenizer, question, values):
    require(len(values) == 3, "render-slot-count")
    raw, spans = USER + INTRO + "\n\n", []
    for index, value in enumerate(values, 1):
        raw += f"Evidence slot {index}"
        frame = "\n" + quoted(value) + "\n\n"
        spans.append((len(raw), len(raw) + len(frame)))
        raw += frame
    raw += "Question\n" + quoted(question) + ASSISTANT
    encoded = tokenizer.encode(raw, add_special_tokens=False)
    ids, positions = tuple(encoded.ids), tuple(encoded.offsets)
    require([i for i in ids if i >= 128000] == SPECIAL, "unexpected-template-special-tokens")
    result = []
    for low, high in spans:
        region = [i for i, (left, right) in enumerate(positions) if left < high and right > low]
        if not region or any(not (low <= positions[i][0] < positions[i][1] <= high) for i in region):
            result.append(None)
        else:
            left, right = region[0], region[-1] + 1
            covered = tokenizer.decode(list(ids[left:right]), skip_special_tokens=False)
            result.append((left, right) if covered == raw[low:high] and len(region) == right - left else None)
    return Render(raw, ids, tuple(spans), tuple(result))


def outside(sequence, separators):
    offset, pieces = 0, []
    for low, high in separators:
        pieces.append(sequence[offset:low])
        offset = high
    return (*pieces, sequence[offset:])


def match_geometry(one, two, changed):
    selected_one = [one.tokens[i] for i in changed]
    selected_two = [two.tokens[i] for i in changed]
    if len(one.ids) != len(two.ids) or selected_one != selected_two or any(x is None for x in selected_one):
        return False
    char_one, char_two = ([view.chars[i] for i in changed] for view in (one, two))
    return (outside(one.raw, char_one) == outside(two.raw, char_two)
            and outside(one.ids, selected_one) == outside(two.ids, selected_two))


@dataclass(frozen=True)
class Match:
    baseline: tuple
    oracle: tuple
    sham: tuple
    changed: tuple
    views: tuple
    matched_control: bool


def rewrite(base, positions, replacements):
    result = list(base)
    for i, value in zip(positions, replacements, strict=True):
        result[i] = value
    return tuple(result)


def match_endpoint(tokenizer, info, rival, signatures):
    base, own, candidates = info.top, info.own, info.candidates
    if len(base) != 3:
        return None, "cosine_pool_short"
    missing = sorted(own - set(base))
    require(bool(missing), "endpoint-complete-was-not-filtered")
    original_payloads = {signatures[y].payload for y in base}
    if any(signatures[x].payload in original_payloads for x in missing):
        return None, "missing_surface_already_selected"
    possible = sorted(rival - own - set(base))
    if len(possible) < len(missing):
        return None, "too_few_unused_rival_exclusive"
    if not all(no_marker(text) for text in (info.question, *(payload(candidates[x]) for x in (*base, *missing)))):
        return None, "reserved_source_marker"
    possible = [x for x in possible if no_marker(payload(candidates[x]))]
    if len(possible) < len(missing):
        return None, "reserved_source_marker"

    def render(slots):
        return renderer(tokenizer, info.question, [payload(candidates[i]) for i in slots])

    seen = Counter()
    factual = render(base)
    for changed in combinations((i for i, x in enumerate(base) if x not in own), len(missing)):
        retained = set(base) - {base[i] for i in changed}
        blocked = own | retained
        clean = [x for x in possible if signatures[x].payload not in original_payloads
                 and all(not overlaps(signatures[x], signatures[y]) for y in blocked)]
        if len(clean) < len(missing):
            continue
        seen["survived_literal_and_label_veto"] += 1
        for left_set in permutations(missing):
            for right_set in permutations(clean, len(missing)):
                if len({signatures[i].payload for i in right_set}) != len(right_set):
                    continue
                if any(candidates[a]["kind"] != candidates[b]["kind"]
                       for a, b in zip(left_set, right_set, strict=True)):
                    continue
                o, s = rewrite(base, changed, left_set), rewrite(base, changed, right_set)
                if len({signatures[i].payload for i in o}) != 3:
                    continue
                seen["survived_slot_type_and_duplicate_veto"] += 1
                oracle, sham = render(o), render(s)
                if match_geometry(oracle, sham, changed):
                    control = match_geometry(factual, oracle, changed)
                    return Match(base, o, s, changed, (oracle, sham, factual), control), "matched"
    if seen["survived_slot_type_and_duplicate_veto"]:
        return None, "exact_token_geometry_miss"
    if seen["survived_literal_and_label_veto"]:
        return None, "slot_type_or_payload_duplicate_miss"
    return None, "visible_literal_or_row_label_veto"


def qualify(records, pairs, tokenizer):
    matched, endpoints, pair_counts = [], Counter(), Counter()
    seen, components, source_components = set(), set(), set()
    all_flags = ("short", "one_complete", "both_complete", "both_miss")
    pair_counts.update(dict.fromkeys(all_flags, 0))
    for pair in pairs:
        require(type(pair) in (list, tuple) and len(pair) == 2
                and all(type(x) is int for x in pair), "twin-pair-shape")
        a, b = pair
        require(0 <= a < b < len(records) and a not in seen and b not in seen, "twin-disjoint-roster")
        seen.update(pair)
        one, two = records[a], records[b]
        require(one.component == two.component and one.page == two.page and one.candidates == two.candidates
                and normal(one.question, "NFC") != normal(two.question, "NFC")
                and len(one.own) == len(two.own) and 1 <= len(one.own) <= 3
                and bool(one.own - two.own) and bool(two.own - one.own), "twin-source-join")
        require(Counter(one.candidates[i]["kind"] for i in one.own) ==
                Counter(two.candidates[i]["kind"] for i in two.own), "twin-support-geometry")
        source_components.add(one.component)
        if len(one.top) < 3 or len(two.top) < 3:
            pair_counts["short"] += 1
            continue
        completed = int(one.own <= set(one.top)) + int(two.own <= set(two.top))
        pair_counts[("both_miss", "one_complete", "both_complete")[completed]] += 1
        if completed:
            continue
        signatures = [signature(candidate) for candidate in one.candidates]
        first, reason_a = match_endpoint(tokenizer, one, two.own, signatures)
        second, reason_b = match_endpoint(tokenizer, two, one.own, signatures)
        endpoints.update((reason_a, reason_b))
        if first is not None and second is not None:
            matched.append((a, b, one.component, first, second))
            components.add(one.component)
    hist, widths, largest = Counter(), Counter(), 0
    bands = (128, 256, 384, 512, 768, 1024, 2048, 4096, 8192)
    for _, _, _, first, second in matched:
        hist.update((len(first.changed), len(second.changed)))
        for item in (first, second):
            length = len(item.views[0].ids)
            widths[next((bound for bound in bands if length <= bound), "above_8192")] += 1
            largest = max(length, largest)
    counts = {
        "structural_frozen_pairs": len(pairs),
        "structural_report_components": len(source_components),
        "cosine_anchor_pair_census": dict(pair_counts),
        "both_miss_endpoint_census": dict(endpoints),
        "qualified_disjoint_pairs": len(matched),
        "qualified_report_components": len(components),
        "qualified_endpoints": 2 * len(matched),
        "qualified_endpoint_replacement_count": dict(sorted(hist.items())),
        "qualified_endpoint_input_token_width_buckets": {str(k): widths[k] for k in widths},
        "qualified_endpoint_max_input_tokens": largest,
        "qualified_exact_factual_control_endpoints": sum(int(x.matched_control) + int(y.matched_control)
                                                         for _, _, _, x, y in matched),
        "qualified_exact_factual_control_pairs": sum(x.matched_control and y.matched_control
                                                     for _, _, _, x, y in matched),
        "min_pairs": MIN_PAIRS,
        "min_report_components": MIN_COMPONENTS,
        "pair_floor_passed": len(matched) >= MIN_PAIRS,
        "component_floor_passed": len(components) >= MIN_COMPONENTS,
    }
    return counts, matched


def nonce(key, tag, values):
    return hmac.digest(key, encode([STUDY, tag, *values]), "sha256").hex()


def wire_bytes(matched, key):
    outputs, sidecar, anchors = [], [], []
    for a, b, group, first, second in matched:
        twin = nonce(key, "twin", [a, b])
        for row, rival, match in ((a, b, first), (b, a, second)):
            endpoint = nonce(key, "endpoint", [row, rival])
            for role, slots, view in zip(("oracle", "sham", "factual"),
                                         (match.oracle, match.sham, match.baseline), match.views, strict=True):
                if role == "factual" and not match.matched_control:
                    continue
                ident = nonce(key, "view", [row, rival, role])
                destination = anchors if role == "factual" else outputs
                destination.append({"id": ident, "input_ids": view.ids})
                sidecar.append({"id": ident, "twin": twin, "endpoint": endpoint, "native_ordinal": row,
                                "rival_ordinal": rival, "report_component": group, "role": role,
                                "visible_slot_ordinals": slots, "baseline_slot_ordinals": match.baseline,
                                "intervention_slots_1based": [i + 1 for i in match.changed],
                                "replaced_carrier_character_spans": [view.chars[i] for i in match.changed],
                                "replaced_carrier_utf8_byte_spans": [
                                    [len(view.raw[:x].encode("utf-8")) for x in view.chars[i]]
                                    for i in match.changed],
                                "replaced_carrier_token_spans": [view.tokens[i] for i in match.changed],
                                "original_prompt_sha256": sha(match.views[2].raw.encode("utf-8")),
                                "prompt_sha256": sha(view.raw.encode("utf-8"))})
    require(len(sidecar) == len({r["id"] for r in sidecar}) == len(outputs) + len(anchors), "blind-id-collision")
    return tuple(b"".join(encode(item) for item in sorted(data, key=lambda item: item["id"]))
                 for data in (outputs, anchors, sidecar))


def make_result(counts, matches, pins, key=None):
    ready = counts["pair_floor_passed"] and counts["component_floor_passed"]
    safe = {"study": STUDY, "scope": "official-development structural twins, no answer or prediction access",
            "status": "qualified" if ready else "stopped_below_matched_pair_or_component_floor",
            "pins": pins, "counts": counts, "native_program_or_answer_key_opened": False,
            "predictions_or_grader_opened": False, "post_rank_pair_reselection": False,
            "private_wire_written": ready and key is not None}
    return safe, wire_bytes(matches, key) if safe["private_wire_written"] else None


def write_new(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def owner_output(path, safe, wires):
    require(path.is_absolute() and path.parent == path.parent.resolve()
            and not path.exists() and not path.is_symlink(), "output-must-be-fresh")
    work = Path(tempfile.mkdtemp(dir=path.parent, prefix=".e425-"))
    try:
        if wires is not None:
            inference, schedule = work / "inference-private", work / "owner-schedule-private"
            inference.mkdir(mode=0o700)
            schedule.mkdir(mode=0o700)
            targets = (inference / "paired-reader.jsonl", inference / "same-width-factual.jsonl",
                       schedule / "role-join.jsonl")
            for target, raw in zip(targets, wires, strict=True):
                write_new(target, raw)
            safe["private_artifact_sha256"] = {t.name: sha(blob) for t, blob in zip(targets, wires, strict=True)}
        result = encode(safe)
        write_new(work / "qualification.safe.json", result)
        require(not path.exists() and not path.is_symlink(), "output-must-be-fresh")
        work.rename(path)
    finally:
        if work.exists():
            shutil.rmtree(work)
    return sha(result)


def load_tokenizer(path, config):
    raw = read(path, TOKENIZER, 12 * 1024**2)
    conf = read(config, TOKENIZER_CONFIG, 128 * 1024)
    require(decode(conf)["bos_token"] == "<|begin_of_text|>", "tokenizer-config-bos")
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    for token, id_ in (("begin_of_text", 128000), ("start_header_id", 128006),
                       ("end_header_id", 128007), ("eot_id", 128009)):
        require(tokenizer.token_to_id(f"<|{token}|>") == id_, "tokenizer-template-control-id")
    return tokenizer


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("projection", "rank-receipt", "rank-data", "selection", "tokenizer", "tokenizer-config", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    for arg in ("stage-sha256", "e424-stage-sha256", "rank-sha256", "selection-sha256"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--blinding-key", type=Path,
                        help="optional owner-only 32 byte path, read only after the count gate passes")
    args = parser.parse_args()
    try:
        verify_stage(args.stage_sha256)
        tokenizer = load_tokenizer(args.tokenizer, args.tokenizer_config)
        records, twins = load_native(args)
        counts, matches = qualify(records, twins, tokenizer)
        key = None
        if args.blinding_key is not None and counts["pair_floor_passed"] and counts["component_floor_passed"]:
            key = read(args.blinding_key, None, 32, private=True)
            require(len(key) == 32, "blinding-key-length")
        pins = {"stage_sha256": args.stage_sha256, "protocol_sha256": PROTOCOL, "projection_sha256": SOURCE,
                "rank_sha256": args.rank_sha256, "selection_sha256": args.selection_sha256,
                "e424_stage_sha256": args.e424_stage_sha256, "tokenizer_sha256": TOKENIZER,
                "tokenizer_config_sha256": TOKENIZER_CONFIG}
        safe, wires = make_result(counts, matches, pins, key)
        print(owner_output(args.output, safe, wires))
    except Stop as exc:
        print("qualification rejected: " + str(exc))
        raise SystemExit(2) from None
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        print("qualification rejected: invalid-input-or-owner-io")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
