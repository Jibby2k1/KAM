"""Render sealed western development evidence into owner-only Llama competence tokens."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat


STUDY = "kam-noaa-western-reader-wire-v1"
SOURCE_COMMIT = "36e11c87"
EVIDENCE_PIN = "63cb8f032d59dd8579a8aa06febdd12761c7141f6084aac54cca28af3b1391be"
REQUESTS_PIN = "e862391b76abe9ee5b14291862dae900fc40118817d570a62760bbc2075d43ce"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONFIG_PIN = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
OPTIONS = ("A", "B")
OPTION_IDS = (32, 33)
CATEGORY_LABELS = ("recorded zero", "at least 1.0 mm")
USER_PREFIX = (128000, 128006, 882, 128007, 271)
ASSISTANT_SUFFIX = (128009, 128006, 78191, 128007, 271)
ARMS = ("target_only", "full")
PACKET_SCOPES = (((0, 0), (1, 1)), ((0, 1), (1, 0)))
ALL_SCOPES = frozenset(scope for packet in PACKET_SCOPES for scope in packet)
STATION_ALIASES = ("K F", "L H")
DATE_ALIASES = ("C R", "D S")
ID_PATTERN = re.compile(r"[0-9a-f]{64}")
OBSERVATION = re.compile(r"Station ([KL] [FH]) \| Date ([CD] [RS]) \| Amount ((?:[0-9] ){4}[0-9])")
TAPE_NAME = "worker-token-tape.private.json"
RECEIPT_NAME = "token-render.safe.json"


def read_pin(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"pinned file failed authentication: {path.name}")
    return data


class PinnedLlamaChat:
    """Render one user message and an empty assistant turn with the shipped template."""

    def __init__(self, tokenizer_path, config_path):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        tokens = read_pin(tokenizer_path, TOKENIZER_PIN)
        config = json.loads(read_pin(config_path, CONFIG_PIN))
        self.tokenizer = Tokenizer.from_str(tokens.decode("utf-8"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = environment.from_string(config["chat_template"])
        self.special = {name: config[name] for name in ("bos_token", "eos_token")}
        if tuple(tuple(self.raw(letter).ids) for letter in OPTIONS) != tuple((i,) for i in OPTION_IDS):
            raise ValueError("the actual tokenizer changed the answer letter IDs")

    def raw(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def wrap(self, body):
        if body.strip() != body or "<|" in body:
            raise ValueError("the reader message contains a special marker or extra edge whitespace")
        return self.template.render(messages=[{"role": "user", "content": body}],
                                    add_generation_prompt=True, **self.special)

    def encode(self, body):
        text = self.wrap(body)
        ids = self.raw(text).ids
        if tuple(ids[:len(USER_PREFIX)]) != USER_PREFIX or tuple(ids[-len(ASSISTANT_SUFFIX):]) != ASSISTANT_SUFFIX:
            raise ValueError("chat wrapping moved the user header, BOS or assistant boundary")
        if self.tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("wrapped prompt failed its exact native tokenizer roundtrip")
        for letter, token in zip(OPTIONS, OPTION_IDS, strict=True):
            if self.raw(text + letter).ids != [*ids, token]:
                raise ValueError("the answer letter is not the registered one-token chat continuation")
        return ids


def private_input(path, pin):
    mode = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(mode.st_mode) or mode.st_uid != os.getuid() or stat.S_IMODE(mode.st_mode) != 0o600:
        raise ValueError(f"worker evidence lacks owner-only file custody: {path.name}")
    return json.loads(read_pin(path, pin))


def require_fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError("worker input contains missing or unexpected fields")


def opaque_id(value):
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError("worker roster contains a malformed opaque identifier")
    return value


def checked_scope(value):
    if not isinstance(value, list) or len(value) != 2 or any(type(n) is not int for n in value):
        raise ValueError("worker scope must consist of two integer alias slots")
    scope = tuple(value)
    if scope not in ALL_SCOPES:
        raise ValueError("worker scope is outside the four-cell grid")
    return scope


def checked_amount(value):
    if type(value) is not int or not (value == 0 or 10 <= value <= 99_999):
        raise ValueError("amount is outside the registered two-endpoint decimal support")
    return value


def validate(evidence, requests):
    require_fields(evidence, ("contexts",))
    require_fields(requests, ("requests",))
    if len(evidence["contexts"]) != 28 or len(requests["requests"]) != 112:
        raise ValueError("worker roster differs from the sealed 28-context development release")
    contexts = {}
    seen_observations = set()
    for case in evidence["contexts"]:
        require_fields(case, ("context_id", "observations"))
        context_id = opaque_id(case["context_id"])
        if context_id in contexts or len(case["observations"]) != len(ALL_SCOPES):
            raise ValueError("duplicated context or missing/extra native rows")
        observations = {}
        for row in case["observations"]:
            require_fields(row, ("observation_id", "scope", "amount_tenths"))
            observation_id = opaque_id(row["observation_id"])
            scope = checked_scope(row["scope"])
            if observation_id in seen_observations or scope in observations:
                raise ValueError("duplicate observation or scope in worker evidence")
            seen_observations.add(observation_id)
            observations[scope] = checked_amount(row["amount_tenths"])
        contexts[context_id] = observations
    views = {}
    roster = set()
    for row in requests["requests"]:
        require_fields(row, ("view_id", "context_id", "scope"))
        view_id, context_id = (opaque_id(row[key]) for key in ("view_id", "context_id"))
        scope = checked_scope(row["scope"])
        if view_id in views or (context_id, scope) in roster or context_id not in contexts:
            raise ValueError("duplicate or unlinked per-question worker row")
        roster.add((context_id, scope))
        views[view_id] = context_id, scope
    if roster != {(identity, scope) for identity in contexts for scope in ALL_SCOPES}:
        raise ValueError("the four separate reader requests do not cover each source context exactly")
    if (set(contexts) & seen_observations or set(views) & seen_observations or set(views) & set(contexts)):
        raise ValueError("the opaque identifier domains overlap")
    return contexts, views


def render(native, target, arm, reverse_options):
    if arm not in ARMS:
        raise ValueError("unknown reader presentation")
    packets = ((target,),) if arm == "target_only" else PACKET_SCOPES
    lines = ["Amounts are in tenths of a millimeter. Read the separate digits as one value."]
    for i, packet in enumerate(packets, 1):
        lines.append(f"Evidence packet {i}:")
        for s, d in packet:
            amount = " ".join(f"{native[(s, d)]:05d}")
            lines.append(f"Station {STATION_ALIASES[s]} | Date {DATE_ALIASES[d]} | Amount {amount}")
    s, d = target
    lines.append(f"What precipitation was recorded for station {STATION_ALIASES[s]} and date {DATE_ALIASES[d]}?")
    lines.append("Answer with A or B.")
    labels = CATEGORY_LABELS[::-1] if reverse_options else CATEGORY_LABELS
    lines.extend((f"A. {labels[0]}", f"B. {labels[1]}"))
    return "\n".join(lines)


def audit_body(text, native, scope, arm, reverse_options):
    lines = text.splitlines()
    rows = [OBSERVATION.fullmatch(line) for line in lines if line.startswith("Station ")]
    if any(row is None for row in rows):
        raise ValueError("native observation cannot roundtrip through the reader format")
    recovered = {(STATION_ALIASES.index(row[1]), DATE_ALIASES.index(row[2])): int(row[3].replace(" ", ""))
                 for row in rows}
    expected = native if arm == "full" else {scope: native[scope]}
    if len(rows) != len(recovered) or recovered != expected:
        raise ValueError("reader prompt has incorrect, duplicated or extra native values")
    st, day = scope
    if lines[-4] != f"What precipitation was recorded for station {STATION_ALIASES[st]} and date {DATE_ALIASES[day]}?":
        raise ValueError("queried station and date did not roundtrip")
    if tuple(line[3:] for line in lines[-2:]) != (CATEGORY_LABELS[::-1] if reverse_options else CATEGORY_LABELS):
        raise ValueError("reader prompt moved one of the fixed answer choices")


def field_geometry(chat, body):
    text = chat.wrap(body)
    encoding = chat.raw(text)
    spans = []
    for match in OBSERVATION.finditer(text):
        for field in range(1, 4):
            begin, end = match.span(field)
            span = tuple(i for i, (lo, hi) in enumerate(encoding.offsets) if lo < end and hi > begin)
            if not span:
                raise ValueError("an observation field vanished in chat tokenization")
            spans.append(span)
    return tuple(spans)


def render_tape(evidence, requests, chat):
    contexts, views = validate(evidence, requests)
    records = []
    width_by_arm = {}
    field_geometry_by_arm = {}
    fixed_full_banks = {}
    for view_id in sorted(views):
        context_id, scope = views[view_id]
        native = contexts[context_id]
        presentations = {}
        for arm in ARMS:
            tapes = []
            bodies = [render(native, scope, arm, mirror) for mirror in (False, True)]
            if bodies[0].splitlines()[:-2] != bodies[1].splitlines()[:-2]:
                raise ValueError("the option mirror changed more than the options")
            if arm == "full":
                evidence_bank = tuple(bodies[0].splitlines()[:-4])
                if fixed_full_banks.setdefault(context_id, evidence_bank) != evidence_bank:
                    raise ValueError("questions from one context do not share the two full evidence packets")
            for mirror, body in enumerate(bodies):
                audit_body(body, native, scope, arm, bool(mirror))
                ids = chat.encode(body)
                if width_by_arm.setdefault(arm, len(ids)) != len(ids):
                    raise ValueError("tokenized widths vary within an arm")
                layout = field_geometry(chat, body)
                if field_geometry_by_arm.setdefault(arm, layout) != layout:
                    raise ValueError("native record field token coordinates vary within an arm")
                tapes.append(ids)
            presentations[arm] = tapes
        records.append({"id": view_id, "presentations": presentations})
    return records, width_by_arm, {arm: len(spans) for arm, spans in field_geometry_by_arm.items()}


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def exclusive_write(path, content):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(content)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--tokenizer-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("the renderer requires a fresh owner-only output directory")
    evidence = private_input(args.evidence, EVIDENCE_PIN)
    requests = private_input(args.requests, REQUESTS_PIN)
    chat = PinnedLlamaChat(args.tokenizer, args.tokenizer_config)
    rows, widths, field_counts = render_tape(evidence, requests, chat)
    pins = {"evidence_sha256": EVIDENCE_PIN, "requests_sha256": REQUESTS_PIN,
            "tokenizer_sha256": TOKENIZER_PIN, "tokenizer_config_sha256": CONFIG_PIN,
            "renderer_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    wire = canonical_json({"study": STUDY, "pins": pins, "option_tokens": OPTION_IDS, "rows": rows})
    aggregate = {"study": STUDY, "source_commit": SOURCE_COMMIT, "pins": pins,
                 "token_tape_sha256": sha256(wire).hexdigest(), "contexts": len(evidence["contexts"]),
                 "views": len(rows), "presentations": len(rows) * len(ARMS) * 2,
                 "tokens_by_arm": widths, "observation_field_spans_by_arm": field_counts,
                 "option_tokens": OPTION_IDS, "bos_token_id": USER_PREFIX[0],
                 "all_chat_roundtrips": True, "all_scope_measurement_roundtrips": True,
                 "model_evaluated": False}
    args.output_dir.mkdir(mode=0o700)
    exclusive_write(args.output_dir / TAPE_NAME, wire)
    exclusive_write(args.output_dir / RECEIPT_NAME, canonical_json(aggregate))
    print(json.dumps(aggregate, sort_keys=True))


if __name__ == "__main__":
    main()
