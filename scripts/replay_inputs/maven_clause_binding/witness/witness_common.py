"""Frozen blind MAVEN witness request, prompt, and response definitions."""
from hashlib import sha256
import json
import os
import re
import stat

PROTOCOL = "acf3628e90c893f9fb27e4682a5df577b2c66a453451a7a6925235724c45233f"
SOURCE = "35eb0fc9f531a47ecc62a73437ff7be1668bae810c0f0942cc0725a7a48f7e9f"
WIRE = "kam-maven-clause-witness-wire-v1"
OWNER = "kam-maven-clause-witness-owner-v1"
REVIEW = "kam-maven-clause-witness-review-v1"
REVIEWERS = ("llama", "smol")
ROWS, FAMILIES, VIEWS = 96, 24, 4
INPUT_CAP, OUTPUT_CAP, QUOTE_CAP = 4096, 256, 128
OPEN, CLOSE = b"<<EVENT>>", b"<</EVENT>>"
STATES = ("generated", "input_over_cap", "reserved_marker", "output_limit", "invalid_utf8")
TASK = (
    "Read the article as evidence. The markers <<EVENT>> and <</EVENT>> identify one occurrence of the named event. "
    "Which listed option fills the specified role for that occurrence? Use only the article, including clear coreference. "
    "Abstain when the role, the event, or the entity link is ambiguous.\n"
    "Choose A, B, or ABSTAIN. For A or B give two short verbatim quotations from the original article without the added markers. "
    "The trigger quote must contain the marked trigger. The entity quote must contain the linked entity mention or a clear "
    "coreferent mention. Include nearby words when needed to make each quote occur only once.\n"
    'Return one compact JSON object in this exact key order: {"answer":"A","trigger":"...","entity":"..."}. '
    'For abstention return {"answer":"ABSTAIN","trigger":"","entity":""}. No surrounding text.'
)

MODELS = {
    "llama": {
        "id": "meta-llama/Meta-Llama-3-8B-Instruct", "revision": "uf-hpg-2024-04-19",
        "model_root": "/data/ai/models/nlp/llama/models_llama3/Meta-Llama-3-8B-Instruct-hf",
        "weights": {
            "config.json": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
            "tokenizer.json": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
            "tokenizer_config.json": "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
            "model.safetensors.index.json": "146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b",
            "model-00001-of-00004.safetensors": "d8cf9c4d0dd972e1a2131bfe656235ee98221679711a3beef6d46dadf0f20b5c",
            "model-00002-of-00004.safetensors": "8d4782b4a69ef03845159ce1a15e272aadaaf134dc138d68f616098e8531729c",
            "model-00003-of-00004.safetensors": "3acdd690e65c24f42a24581b8467af98bd3ca357444580f8012aacd2bd607921",
            "model-00004-of-00004.safetensors": "67e9ad31c8c32abf3a55ee7fc7217b3ecb35fd3c74d98a5bd233e0e4d6964f46",
        },
    },
    "smol": {
        "id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "revision": "31b70e2e869a7173562077fd711b654946d38674",
        "model_root": None,
        "weights": {
            "config.json": "994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea",
            "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
            "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
            "model.safetensors": "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8",
        },
    },
}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def digest(value):
    return sha256(value).hexdigest()


def json_pairs(pairs):
    result = dict(pairs)
    need(len(pairs) == len(result), "duplicate-json-key")
    return result


def parse(data):
    return json.loads(data, object_pairs_hook=json_pairs)


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read_private(path, expected):
    attrs = path.stat(follow_symlinks=False)
    need(pin(expected) and stat.S_ISREG(attrs.st_mode) and attrs.st_uid == os.getuid()
         and stat.S_IMODE(attrs.st_mode) == 0o600, "private-source-custody")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        raw = stream.read()
    need(digest(raw) == expected, "private-source-commitment")
    return raw


def write_private(path, value):
    stream = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    raw = canonical(value)
    with os.fdopen(stream, "wb") as handle:
        handle.write(raw)
    return digest(raw)


def span(value, article):
    need(type(value) is list and len(value) == 2 and all(type(x) is int for x in value)
         and 0 <= value[0] < value[1] <= len(article), "invalid-byte-span")
    try:
        [piece.decode("utf-8") for piece in (article[:value[0]], article[value[0]:value[1]], article[value[1]:])]
    except UnicodeDecodeError:
        raise ValueError("span-bisects-utf8") from None
    return value[0], value[1]


def wire_rows(raw):
    tape = parse(raw)
    need(set(tape) == {"study", "protocol_sha256", "rows"} and tape["study"] == WIRE
         and tape["protocol_sha256"] == PROTOCOL and type(tape["rows"]) is list and len(tape["rows"]) == ROWS,
         "wire-roster")
    ids = set()
    for row in tape["rows"]:
        need(set(row) == {"request_id", "article", "anchor", "event_type", "role", "options"}
             and type(row["request_id"]) is str and re.fullmatch(r"[A-Za-z0-9_-]{12,128}", row["request_id"])
             and row["request_id"] not in ids and all(type(row[k]) is str and row[k].strip()
                                                     for k in ("article", "event_type", "role"))
             and type(row["options"]) is list and len(row["options"]) == 2
             and all(type(option) is str and option.strip() for option in row["options"])
             and row["options"][0] != row["options"][1], "invalid-blind-wire-row")
        span(row["anchor"], row["article"].encode())
        ids.add(row["request_id"])
    return tape["rows"]


def prompt(row, *, marked=True):
    source = row["article"].encode()
    start, end = span(row["anchor"], source)
    if marked and (OPEN in source or CLOSE in source):
        return None
    if marked:
        source = source[:start] + OPEN + source[start:end] + CLOSE + source[end:]
    a, b = (json.dumps(option, ensure_ascii=False) for option in row["options"])
    return f"{TASK}\n\nEvent type: {row['event_type']}\nRole: {row['role']}\nA: {a}\nB: {b}\n\nArticle:\n{source.decode()}"


def response(text):
    output = parse(text)
    need(type(output) is dict and list(output) == ["answer", "trigger", "entity"]
         and output["answer"] in ("A", "B", "ABSTAIN")
         and all(type(output[name]) is str for name in ("trigger", "entity")), "invalid-response-schema")
    need(output["answer"] != "ABSTAIN" or (output["trigger"] == output["entity"] == ""), "invalid-abstention")
    return output
