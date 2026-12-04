"""Render the sealed western NOAA development transport factorial."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import os
from pathlib import Path
import re
import stat

import reader_tokens as base


STUDY = "kam-noaa-western-reader-transport-wire-v1"
PROSPECT_COMMIT = "388ea3cc07e2f47ff22c617d719e655dc1c86b4a"
PROSPECT_SHA256 = "2823f2351f76ee996ae1decd20b231acb6bacb657c86a0f69e7464fe47ffa0cf"
BASE_RENDERER_SHA256 = "ed9296769cc162990181e8853f79b8a0c08b86986eca1fff628a378ec7d835af"
PRIMARY = "decimal_literal"
MEASUREMENT = ("spaced", "decimal")
VOCABULARY = ("letter", "literal")
SEMANTIC_ORDERS = (("No", "Yes"), ("Yes", "No"))
LITERAL_IDS = (2822, 9642)
DISPLAY_TOKEN_IDS = {"letter": (base.OPTION_IDS, base.OPTION_IDS),
                     "literal": (LITERAL_IDS, LITERAL_IDS[::-1])}
CELLS = tuple(f"{representation}_{vocabulary}" for representation, vocabulary in product(MEASUREMENT, VOCABULARY))
ARMS = {f"{representation}_{vocabulary}.{control}": (representation, vocabulary, control)
        for representation, vocabulary, control in product(MEASUREMENT, VOCABULARY, base.ARMS)}
UNIT_LINE = {"spaced": "Amounts are in tenths of a millimeter. Read the separate digits as one value.",
             "decimal": "Amounts are in millimeters."}
RECORD = {
    "spaced": base.OBSERVATION,
    "decimal": re.compile(r"Station ([KL] [FH]) \| Date ([CD] [RS]) \| Amount (\d{1,4}\.\d)"),
}
TAPE_NAME = "transport-token-tape.private.json"
RECEIPT_NAME = "transport-token-render.safe.json"


class TransportChat(base.PinnedLlamaChat):
    """Keep the shipped chat template and verify the direct literal continuations."""

    def __init__(self, tokenizer_path, config_path):
        super().__init__(tokenizer_path, config_path)
        if tuple(tuple(self.raw(word).ids) for word in SEMANTIC_ORDERS[0]) != tuple((i,) for i in LITERAL_IDS):
            raise ValueError("the authenticated tokenizer changed the frozen No/Yes token IDs")

    def encode_transport(self, body, vocabulary):
        ids = self.encode(body)
        if vocabulary == "literal":
            wrapped = self.wrap(body)
            for token, token_id in zip(SEMANTIC_ORDERS[0], LITERAL_IDS, strict=True):
                if self.raw(wrapped + token).ids != [*ids, token_id]:
                    raise ValueError("a literal answer is not the one-token native chat continuation")
        return ids


def question(scope):
    station, day = scope
    return (f"Was at least 1.0 mm of precipitation recorded for station {base.STATION_ALIASES[station]} "
            f"and date {base.DATE_ALIASES[day]}?")


def packets(scope, control):
    if control not in base.ARMS:
        raise ValueError("unregistered evidence control")
    return ((scope,),) if control == "target_only" else base.PACKET_SCOPES


def format_amount(amount, representation):
    base.checked_amount(amount)
    if representation == "spaced":
        return " ".join(f"{amount:05d}")
    if representation == "decimal":
        integral, tenth = divmod(amount, 10)
        return f"{integral}.{tenth}"
    raise ValueError("unregistered observation representation")


def response_lines(vocabulary, mirror):
    choices = SEMANTIC_ORDERS[mirror]
    if vocabulary == "literal":
        return ("Reply with the exact word as displayed below.", *choices)
    if vocabulary == "letter":
        return ("Reply with the letter A or B only.", *[f"{letter}. {text}" for letter, text in
                                                       zip(base.OPTIONS, choices, strict=True)])
    raise ValueError("unregistered response vocabulary")


def render(native, scope, representation, vocabulary, control, mirror):
    lines = [UNIT_LINE[representation]]
    for index, packet in enumerate(packets(scope, control), 1):
        lines.append(f"Evidence packet {index}:")
        for station, day in packet:
            amount = format_amount(native[station, day], representation)
            lines.append(f"Station {base.STATION_ALIASES[station]} | Date {base.DATE_ALIASES[day]} | Amount {amount}")
    return "\n".join([*lines, question(scope), *response_lines(vocabulary, mirror)])


def audit_body(body, native, scope, representation, vocabulary, control, mirror):
    prefix, *tail = body.rsplit("\n", 3)
    lines = iter(prefix.splitlines())
    if tuple(tail) != response_lines(vocabulary, mirror) or next(lines, None) != UNIT_LINE[representation]:
        raise ValueError("transport prompt changed the output order or declared measurement unit")
    visited = set()
    for index, packet in enumerate(packets(scope, control), 1):
        if next(lines, None) != f"Evidence packet {index}:":
            raise ValueError("transport prompt changed the fixed packet order")
        for wanted in packet:
            match = RECORD[representation].fullmatch(next(lines, ""))
            if match is None:
                raise ValueError("native observation did not roundtrip through the transport format")
            actual = (base.STATION_ALIASES.index(match[1]), base.DATE_ALIASES.index(match[2]))
            shown = match[3]
            if representation == "spaced":
                amount = int(shown.replace(" ", ""))
            else:
                integral, tenth = shown.split(".")
                amount = 10 * int(integral) + int(tenth)
            if actual != wanted or actual in visited or amount != native[wanted]:
                raise ValueError("transport prompt changed a native amount, order, or scope")
            visited.add(actual)
    if next(lines, None) != question(scope) or next(lines, None) is not None:
        raise ValueError("the fixed yes-or-no question or its queried scope changed")
    return prefix


def field_spans(chat, body, representation):
    text = chat.wrap(body)
    offsets = chat.raw(text).offsets
    spans = []
    for match in RECORD[representation].finditer(text):
        for field in (1, 2, 3):
            lo, hi = match.span(field)
            indices = tuple(i for i, (begin, end) in enumerate(offsets) if begin < hi and end > lo)
            if not indices:
                raise ValueError("a scope or amount vanished in the authenticated chat tokenizer")
            spans.append(indices)
    return tuple(spans)


def render_tape(evidence, requests, chat):
    contexts, views = base.validate(evidence, requests)
    rows, widths, fixed_banks = [], {arm: Counter() for arm in ARMS}, {}
    geometries = defaultdict(set)
    for identity, (context_id, scope) in sorted(views.items()):
        native = contexts[context_id]
        presentations, shared = {}, {}
        for arm, (representation, vocabulary, control) in ARMS.items():
            pair = []
            for mirror in range(len(SEMANTIC_ORDERS)):
                body = render(native, scope, representation, vocabulary, control, mirror)
                prefix = audit_body(body, native, scope, representation, vocabulary, control, mirror)
                tokens = chat.encode_transport(body, vocabulary)
                layout = field_spans(chat, body, representation)
                if len(layout) != 3 * (1 if control == "target_only" else len(base.ALL_SCOPES)):
                    raise ValueError("tokenized observation geometry lost one or more typed fields")
                same = (prefix, layout)
                if shared.setdefault((representation, control), same) != same:
                    raise ValueError("changing response vocabulary or order moved the question or evidence")
                if control == "full":
                    bank = prefix.rsplit("\n", 1)[0]
                    if fixed_banks.setdefault((context_id, representation), bank) != bank:
                        raise ValueError("full evidence changed across scopes of one native context")
                geometries[arm].add(layout)
                pair.append(tokens)
            if len(pair[0]) != len(pair[1]) or pair[0] == pair[1]:
                raise ValueError("the two option orders must be distinct and equally wide without padding")
            widths[arm][str(len(pair[0]))] += 2
            presentations[arm] = pair
        rows.append({"id": identity, "presentations": presentations})
    return rows, {arm: dict(counter) for arm, counter in widths.items()}, dict(geometries)


def owns_directory(path):
    info = path.stat(follow_symlinks=False)
    return stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.geteuid()


def payload(evidence, requests, chat):
    rows, widths, geometry = render_tape(evidence, requests, chat)
    pins = {"evidence_sha256": base.EVIDENCE_PIN, "requests_sha256": base.REQUESTS_PIN,
            "tokenizer_sha256": base.TOKENIZER_PIN, "tokenizer_config_sha256": base.CONFIG_PIN,
            "base_renderer_sha256": BASE_RENDERER_SHA256,
            "transport_renderer_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    wire = {"study": STUDY, "pins": pins, "protocol_sha256": PROSPECT_SHA256,
            "display_token_ids_by_order": DISPLAY_TOKEN_IDS, "semantic_answer_order": SEMANTIC_ORDERS,
            "native_width_histograms": widths, "rows": rows}
    raw = base.canonical_json(wire)
    aggregate = {"study": STUDY, "protocol_commit": PROSPECT_COMMIT, "protocol_sha256": PROSPECT_SHA256,
                 "pins": pins, "token_tape_sha256": sha256(raw).hexdigest(), "contexts": len(evidence["contexts"]),
                 "views": len(rows), "presentations": len(rows) * len(ARMS) * len(SEMANTIC_ORDERS),
                 "primary_cell": PRIMARY, "native_width_histograms": widths,
                 "distinct_observation_token_geometries": {arm: len(layouts) for arm, layouts in geometry.items()},
                 "display_token_ids_by_order": DISPLAY_TOKEN_IDS, "semantic_answer_order": SEMANTIC_ORDERS,
                 "every_scope_and_native_amount_roundtripped": True, "both_native_answer_orders_verified": True,
                 "same_evidence_and_question_across_output_vocabularies": True,
                 "independent_role_opened": False, "model_evaluated": False}
    return raw, aggregate


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("evidence", "requests", "tokenizer", "tokenizer-config", "protocol", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if not owns_directory(args.output_dir.parent) or args.output_dir.exists() or args.output_dir.is_symlink():
        raise ValueError("rendering requires a fresh child of an owner-only directory")
    base.read_pin(args.protocol, PROSPECT_SHA256)
    base.read_pin(Path(base.__file__), BASE_RENDERER_SHA256)
    evidence = base.private_input(args.evidence, base.EVIDENCE_PIN)
    requests = base.private_input(args.requests, base.REQUESTS_PIN)
    chat = TransportChat(args.tokenizer, args.tokenizer_config)
    raw, aggregate = payload(evidence, requests, chat)
    args.output_dir.mkdir(mode=0o700)
    base.exclusive_write(args.output_dir / TAPE_NAME, raw)
    base.exclusive_write(args.output_dir / RECEIPT_NAME, base.canonical_json(aggregate))
    print(base.canonical_json(aggregate).decode(), end="")


if __name__ == "__main__":
    main()
