"""Test prompt geometry, scope interventions and leakage using invented records."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re


# All records are generated. The strings below identify fictional stations and
# future dates for the fixture only. Only their aliases reach the reader.
STATIONS = ("fictional-coast", "fictional-valley", "fictional-ridge", "fictional-plain")
DATES = ("2204-02-01", "2204-02-02", "2204-02-03", "2204-02-04")
STATION_ALIASES = ("K F", "L H", "M J", "N P")
DATE_ALIASES = ("C R", "D S", "E T", "G V")
FOCAL_SCOPES = tuple(product(range(2), repeat=2))
# Outcome-blind, balanced checkerboard over packet slots. Keep this distinct
# from the precipitation checkerboard or the packet membership can leak it.
PACKET_SCOPES = (((1, 1), (2, 2), (0, 0), (2, 3)),
                 ((0, 1), (3, 2), (1, 0), (3, 3)))
BACKGROUND = {(2, 2): 17, (2, 3): 0, (3, 2): 0, (3, 3): 21}
CATEGORIES = ("recorded zero", "at least 1.0 mm")
WITHHELD = "9 9 9"
INSTRUCTIONS = "Amounts are in tenths of a millimeter. 9 9 9 means unavailable."
PAYLOAD = r"[0-9] [0-9] [0-9]"
ALIAS = r"[A-Z] [A-Z]"
ROW = re.compile(rf"Station (?P<station>{ALIAS}) \| Date (?P<date>{ALIAS}) \| "
                 rf"Value (?P<value>{PAYLOAD}) \| Copy (?P<copy>{PAYLOAD})")
QUESTION = re.compile(rf"What precipitation was recorded for (?:station {ALIAS} and date {ALIAS}|"
                      rf"date {ALIAS} and station {ALIAS})\?")
WORLDS = ("full", "hide_all_four", "rescue_target", "same_category_sham")


@dataclass(frozen=True)
class Observation:
    scope: tuple[int, int]
    amount_tenths: int | None


@dataclass(frozen=True)
class Mirrors:
    station_aliases: bool
    date_aliases: bool
    cue_order: bool
    candidate_order: bool
    record_order: bool
    option_order: bool


def aliases(bank, swap):
    return (*bank[1::-1], *bank[2:]) if swap else bank


def amount_text(amount):
    if amount is None:
        return WITHHELD
    if not 0 <= amount < 999:
        raise ValueError("the reserved missing value must remain outside the observed support")
    return " ".join(f"{amount:03d}")


def category(amount):
    if amount == 0:
        return 0
    if amount is not None and amount >= 10:
        return 1
    raise ValueError("the fixture accepts only measured zero or at least 1.0 mm")


def make_packets(orientation):
    focal = {scope: (10 + 4 * index if is_wet else 0)
             for index, (scope, is_wet) in enumerate(zip(FOCAL_SCOPES, orientation, strict=True))}
    inventory = focal | BACKGROUND
    return tuple(tuple(Observation(scope, inventory[scope]) for scope in packet) for packet in PACKET_SCOPES)


def sham_donor(scope, wanted_category):
    # Two candidates with the same queried date or the same queried station.
    # The choice of which factor to preserve is fixed by the scope coordinates
    # and never by the measured amount. The grader alone matches category.
    station, date = scope
    if (station + date) % 2 == 0:
        candidate_scopes = ((2, date), (3, date))
        flip = date
    else:
        candidate_scopes = ((station, 2), (station, 3))
        flip = station
    index = wanted_category ^ flip
    return Observation(candidate_scopes[index], 30 + 2 * station + date if wanted_category else 0)


def intervene(packets, scope, name):
    if name == "full":
        return packets
    if name not in WORLDS:
        raise ValueError("unknown evidence world")
    result = []
    for packet in packets:
        rows = []
        for observation in packet:
            if observation.scope not in FOCAL_SCOPES:
                rows.append(observation)
            elif observation.scope != scope or name == "hide_all_four":
                rows.append(Observation(observation.scope, None))
            elif name == "rescue_target":
                rows.append(observation)
            else:
                rows.append(sham_donor(scope, category(observation.amount_tenths)))
        result.append(tuple(rows))
    return tuple(result)


def render(packets, target, mirrors):
    stations = aliases(STATION_ALIASES, mirrors.station_aliases)
    dates = aliases(DATE_ALIASES, mirrors.date_aliases)
    lines = [INSTRUCTIONS]
    for candidate, packet in enumerate(reversed(packets) if mirrors.candidate_order else packets, 1):
        lines.append(f"Evidence packet {candidate}:")
        for observation in reversed(packet) if mirrors.record_order else packet:
            s, d = observation.scope
            measurement = amount_text(observation.amount_tenths)
            lines.append(f"Station {stations[s]} | Date {dates[d]} | Value {measurement} | Copy {measurement}")
    s, d = target
    cues = (f"station {stations[s]}", f"date {dates[d]}")
    first, second = reversed(cues) if mirrors.cue_order else cues
    lines.append(f"What precipitation was recorded for {first} and {second}?")
    labels = CATEGORIES[::-1] if mirrors.option_order else CATEGORIES
    lines.extend((f"A. {labels[0]}", f"B. {labels[1]}"))
    return "\n".join(lines)


def audit_reader_schema(prompt):
    lines = prompt.splitlines()
    if (len(lines) != 14 or lines[0] != INSTRUCTIONS or lines[1] != "Evidence packet 1:"
            or lines[6] != "Evidence packet 2:" or not QUESTION.fullmatch(lines[-3])
            or not lines[-2].startswith("A. ") or not lines[-1].startswith("B. ")
            or {line[3:] for line in lines[-2:]} != set(CATEGORIES)):
        raise AssertionError("prompt exposes extra metadata or violates the registered layout")
    rows = [ROW.fullmatch(line) for line in (*lines[2:6], *lines[7:11])]
    if any(row is None or row["value"] != row["copy"] for row in rows):
        raise AssertionError("a payload copy leaked or a rendered field changed")
    identities = [(row["station"], row["date"]) for row in rows]
    if len(set(identities)) != len(identities):
        raise AssertionError("multiple row identities can match the same queried scope")
    return {(row["station"], row["date"]): row["value"] for row in rows}


def audit_mirror_actions():
    packets = make_packets((0, 1, 1, 0))
    plain = Mirrors(*([False] * 6))
    base = render(packets, (0, 0), plain)
    lines = base.splitlines()

    def mirrored(**switch):
        return render(packets, (0, 0), replace(plain, **switch))

    def swap_mentions(text, left, right):
        mapping = {left: right, right: left}
        return re.sub(f"{left}|{right}", lambda match: mapping[match[0]], text)

    assert mirrored(station_aliases=True) == swap_mentions(base, *STATION_ALIASES[:2])
    assert mirrored(date_aliases=True) == swap_mentions(base, *DATE_ALIASES[:2])
    assert mirrored(cue_order=True).splitlines() == [
        *lines[:-3], "What precipitation was recorded for date C R and station K F?", *lines[-2:]
    ]
    assert mirrored(candidate_order=True).splitlines() == [
        *lines[:2], *lines[7:11], lines[6], *lines[2:6], *lines[11:]
    ]
    assert mirrored(record_order=True).splitlines() == [
        *lines[:2], *reversed(lines[2:6]), lines[6], *reversed(lines[7:11]), *lines[11:]
    ]
    assert mirrored(option_order=True).splitlines() == [
        *lines[:-2], f"A. {CATEGORIES[1]}", f"B. {CATEGORIES[0]}"
    ]


def audit_derivation(prompts, packets, scope, mirrors):
    s, d = scope
    stations = aliases(STATION_ALIASES, mirrors.station_aliases)
    dates = aliases(DATE_ALIASES, mirrors.date_aliases)
    target = (stations[s], dates[d])
    typed = {world: audit_reader_schema(prompt) for world, prompt in prompts.items()}
    observed = [row for packet in packets for row in packet if row.scope == scope]
    assert len(observed) == 1
    answer = category(observed[0].amount_tenths)
    hidden = typed["hide_all_four"]
    assert {identity for identity, amount in hidden.items() if amount == WITHHELD} == {
        (stations[u], dates[v]) for u, v in FOCAL_SCOPES}
    assert len(set(map(len, (prompt.encode("ascii") for prompt in prompts.values())))) == 1
    for visible in ("full", "rescue_target"):
        display = typed[visible][target]
        assert display != WITHHELD and int(display.replace(" ", "")) == observed[0].amount_tenths
        labels = prompts[visible].splitlines()[-2:]
        expected_option_index = answer ^ mirrors.option_order
        assert labels[expected_option_index][3:] == CATEGORIES[answer]
    sham = typed["same_category_sham"]
    rescue = typed["rescue_target"]
    assert len(sham) == len(rescue) == len(hidden)
    insertions = set(sham) - set(hidden)
    assert len(insertions) == 1 and set(hidden) - set(sham) == {target}
    donor_identity, = insertions
    assert sum(x == y for x, y in zip(donor_identity, target, strict=True)) == 1
    donor = sham_donor(scope, answer)
    assert donor_identity == (stations[donor.scope[0]], dates[donor.scope[1]])
    assert int(sham[donor_identity].replace(" ", "")) == donor.amount_tenths
    assert category(donor.amount_tenths) == answer
    assert all(sham[identity] == hidden[identity] for identity in set(hidden) - {target})
    assert {identity for identity in rescue if rescue[identity] != hidden[identity]} == {target}
    assert set(typed["full"]) == set(hidden)
    hidden_lines = prompts["hide_all_four"].splitlines()
    changed_lines = {world: [i for i, (new, old) in enumerate(zip(prompt.splitlines(), hidden_lines, strict=True))
                             if new != old] for world, prompt in prompts.items()}
    assert len(changed_lines["full"]) == 4
    assert changed_lines["rescue_target"] == changed_lines["same_category_sham"]
    assert len(changed_lines["rescue_target"]) == 1
    assert changed_lines["rescue_target"][0] in changed_lines["full"]
    assert tuple(hidden_lines[i] for i in (-3, -2, -1)) == tuple(prompts["full"].splitlines()[-3:])
    return typed


def token_geometry(encoding, prompt):
    # Compare affected field spans in full-context token coordinates. Offsets
    # may include leading spaces, so count each token that overlaps the field.
    spans = []
    for match in re.finditer(ROW.pattern, prompt):
        for name in ("station", "date", "value", "copy"):
            begin, end = match.span(name)
            tokens = tuple(i for i, (lo, hi) in enumerate(encoding.offsets) if lo < end and hi > begin)
            if not tokens:
                raise AssertionError("a rendered evidence field vanished in tokenization")
            spans.append(tokens)
    return len(encoding.ids), tuple(spans)


def audit_tokenizer(path, cases):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    expected = None
    for begin in range(0, len(cases), 256):
        prompts = cases[begin:begin + 256]
        encodings = tokenizer.encode_batch(prompts, add_special_tokens=False)
        for encoding, prompt in zip(encodings, prompts, strict=True):
            geometry = token_geometry(encoding, prompt)
            expected = expected or geometry
            if geometry != expected:
                raise AssertionError(f"prompt or evidence-field token geometry moved for {path.name}")
    return {"sha256": sha256(path.read_bytes()).hexdigest(), "prompt_tokens": expected[0],
            "evidence_field_spans": len(expected[1]), "cases": len(cases)}


def audit_chat_wrapper(tokenizer_path, config_path, cases):
    from reader_tokens import ASSISTANT_SUFFIX, OPTION_IDS, USER_PREFIX, PinnedLlamaChat

    chat = PinnedLlamaChat(tokenizer_path, config_path)
    header_width = len(USER_PREFIX)
    memo = {}
    checked_pairs = 0
    widths = set()
    wrapped_layouts = set()
    expected_edits = {"full": 8, "rescue_target": 2, "same_category_sham": 3}
    field_names = ("station", "date", "value", "copy")

    def encoding(body):
        if body not in memo:
            raw = chat.raw(body)
            wrapped = chat.raw(chat.wrap(body))
            ids = chat.encode(body)
            if ids != [*USER_PREFIX, *raw.ids, *ASSISTANT_SUFFIX]:
                raise AssertionError("the Llama template changed the body token tape")
            _, raw_spans = token_geometry(raw, body)
            _, wrapped_spans = token_geometry(wrapped, chat.wrap(body))
            expected_spans = tuple(tuple(i + header_width for i in span) for span in raw_spans)
            if wrapped_spans != expected_spans:
                raise AssertionError("Llama chat wrapping changed an evidence field coordinate")
            fields = tuple(row[name] for row in ROW.finditer(body) for name in field_names)
            memo[body] = (raw.ids, ids, wrapped_spans, fields)
            widths.add(len(ids))
            wrapped_layouts.add(wrapped_spans)
        return memo[body]

    for start in range(0, len(cases), len(WORLDS)):
        grouped = dict(zip(WORLDS, cases[start:start + len(WORLDS)], strict=True))
        base_raw, base_wrap, _, base_fields = encoding(grouped["hide_all_four"])
        for world, expected_fields in expected_edits.items():
            raw, wrapped, spans, fields = encoding(grouped[world])
            edited_fields = [i for i, (old, new) in enumerate(zip(base_fields, fields, strict=True)) if new != old]
            if len(edited_fields) != expected_fields:
                raise AssertionError("world edited the wrong number of evidence fields")
            raw_edits = {i + header_width for i, (old, new) in enumerate(zip(base_raw, raw, strict=True)) if old != new}
            wrapped_edits = {i for i, (old, new) in enumerate(zip(base_wrap, wrapped, strict=True)) if old != new}
            allowed = set().union(*(spans[index] for index in edited_fields))
            if (raw_edits != wrapped_edits or not wrapped_edits <= allowed
                    or any(set(spans[index]).isdisjoint(wrapped_edits) for index in edited_fields)):
                raise AssertionError("the wrapper moved or added tokens outside the registered edits")
            checked_pairs += 1
    if len(widths) != 1 or len(wrapped_layouts) != 1:
        raise AssertionError("Llama chat geometry changed between generated views")
    return {"prompt_tokens": next(iter(widths)), "evidence_field_spans": len(next(iter(wrapped_layouts))),
            "registered_edit_pairs": checked_pairs, "option_tokens": OPTION_IDS,
            "tokenizer_sha256": sha256(tokenizer_path.read_bytes()).hexdigest(),
            "config_sha256": sha256(config_path.read_bytes()).hexdigest()}


def reject_leak(prompt):
    try:
        audit_reader_schema(prompt)
    except AssertionError:
        return
    raise AssertionError("the audit accepted a corrupted reader prompt")


def fixture(tokenizers, chat_files=None):
    assert len(STATIONS) == len(set(STATIONS)) == len(STATION_ALIASES)
    assert len(DATES) == len(set(DATES)) == len(DATE_ALIASES)
    assert len(set((*STATION_ALIASES, *DATE_ALIASES))) == 8
    assert {len(alias.encode("ascii")) for alias in (*STATION_ALIASES, *DATE_ALIASES)} == {3}
    assert {scope: index for index, packet in enumerate(PACKET_SCOPES) for scope in packet
            if scope in FOCAL_SCOPES} == {scope: scope[0] ^ scope[1] for scope in FOCAL_SCOPES}
    audit_mirror_actions()
    cases, geometry = [], set()
    mirror_configurations = tuple(Mirrors(*switches) for switches in product((False, True), repeat=6))
    for mirrors in mirror_configurations:
        hidden_by_target = {}
        for orientation in product((0, 1), repeat=4):
            packets = make_packets(orientation)
            fixed_evidence = {name: set() for name in ("full", "hide_all_four")}
            for scope in FOCAL_SCOPES:
                prompts = {name: render(intervene(packets, scope, name), scope, mirrors) for name in WORLDS}
                audit_derivation(prompts, packets, scope, mirrors)
                hidden = prompts["hide_all_four"]
                assert hidden_by_target.setdefault(scope, hidden) == hidden
                for name, evidence in fixed_evidence.items():
                    evidence.add("\n".join(prompts[name].splitlines()[:-3]))
                geometry.update(len(prompt.encode("ascii")) for prompt in prompts.values())
                cases.extend(prompts.values())
            assert all(len(evidence) == 1 for evidence in fixed_evidence.values())
        assert len(hidden_by_target) == 4
    assert len(geometry) == 1
    probe = cases[1]
    reject_leak(probe.replace("Copy 9 9 9", "Copy 0 0 0", 1))
    reject_leak(probe.replace(INSTRUCTIONS, INSTRUCTIONS + "\nRole: diagnostic", 1))
    report = {"generated_only": True, "mirrors": len(mirror_configurations), "orientations": 16,
              "checkerboard_orientations": 2, "noncheckerboard_orientations": 14,
              "reader_views": len(cases), "unique_reader_views": len(set(cases)),
              "prompt_bytes": next(iter(geometry)), "retained_scope_rows_per_world": 8,
              "tokens": [audit_tokenizer(path, cases) for path in tokenizers]}
    if chat_files is not None:
        report["llama_chat"] = audit_chat_wrapper(*chat_files, cases)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, action="append", default=[])
    parser.add_argument("--llama-chat-tokenizer", type=Path)
    parser.add_argument("--llama-chat-config", type=Path)
    args = parser.parse_args()
    chat_files = (args.llama_chat_tokenizer, args.llama_chat_config)
    if any(chat_files) and not all(chat_files):
        parser.error("Llama chat tokenizer and config must be provided together")
    print(json.dumps(fixture(args.tokenizer, chat_files if all(chat_files) else None), sort_keys=True))


if __name__ == "__main__":
    main()
