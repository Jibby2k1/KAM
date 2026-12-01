"""Immutable RULER stage provenance and private wire helpers."""
from hashlib import file_digest, sha256
from pathlib import Path
import json
import re
import struct


HERE = Path(__file__).resolve().parent
HEX = re.compile(r"[0-9a-f]{64}\Z")
TOKEN_FILES = {
    "config.json": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
    "tokenizer.json": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config.json": "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
    "special_tokens_map.json": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def checked(path, expected):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected, "SHA-256 mismatch for " + path.name)
    return raw


def keyed(triple):
    return "-".join(map(str, triple))


def spec():
    execution = read(HERE / "execution.json")
    panel_protocol = json.loads(checked(HERE / "panel-protocol.json", execution["panel_protocol_sha256"]))
    admission = json.loads(checked(HERE / "panel-admission.json", execution["panel_admission_sha256"]))
    check(not admission["model_scored"] and admission["execution_lock_sha256"] ==
          execution["materialization_lock_sha256"], "Unexpected panel commitment")
    locks = read(HERE / "stage-lock.json")
    for name, pin in locks["code_and_config_sha256"].items():
        check(digest(HERE / name) == pin, "Stage lock mismatch for " + name)
    check(execution["native_context"] == panel_protocol["model_native_context_tokens"] == 8192 and
          execution["generation_cap"] == panel_protocol["generation_tokens"] == 128 and
          execution["batch"] == 1, "Unexpected model context or decode configuration")
    return execution, panel_protocol, admission


def token_sha(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def blind_rows(blind, name, execution, panel_protocol, admission, tokenizer):
    check(blind.resolve().name == "blind" and name in panel_protocol["panels"], "Expected exact blind panel and phase")
    rel = f"blind/{name}.jsonl"
    commitment = admission["artifacts"][rel]
    raw = checked(blind / f"{name}.jsonl", commitment["sha256"])
    size = panel_protocol["panels"][name]["num_samples"]
    rows = [json.loads(item) for item in raw.splitlines()]
    check(len(raw) == commitment["bytes"] and len(rows) == size and len({r["id"] for r in rows}) == size,
          "Wrong blind byte or unique-row count")
    width = panel_protocol["panels"][name]["max_seq_length"]
    out = []
    for row in rows:
        check(set(row) == {"id", "input", "answer_prefix", "prompt_tokens", "prompt_ids_sha256_le_u32"} and
              HEX.fullmatch(row["id"]), "Unexpected blind metadata")
        prompt = row["input"] + row["answer_prefix"]
        ids = tokenizer.encode(prompt, add_special_tokens=False, truncation=False)
        check(len(ids) == row["prompt_tokens"] and token_sha(ids) == row["prompt_ids_sha256_le_u32"] and
              ids[0] == execution["registered_bos"] and ids.count(ids[0]) == 1,
              "Official prompt token sequence changed")
        check(len(ids) + execution["generation_cap"] <= width <= execution["native_context"],
              "Prompt plus official generation cap exceeds original declared context")
        out.append((row["id"], ids))
    return out


def declared_stop_ids(generation_ids, model_eos, tokenizer, execution):
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eot_pin = execution["registered_end_of_turn"]
    eos_pin = execution["registered_end_of_text"]
    raw = (generation_ids,) if isinstance(generation_ids, int) else tuple(generation_ids or ())
    check(eot == eot_pin and tokenizer.eos_token_id == model_eos == eos_pin and
          len(set(raw)) == len(raw) and bool(raw) and set(raw) <= {eot_pin, eos_pin},
          "Unexpected registered model/tokenizer EOS or end-of-turn settings")
    return frozenset(raw)
