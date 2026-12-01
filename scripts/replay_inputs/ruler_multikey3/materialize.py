"""Run and independently audit the pinned NVIDIA UUID-only RULER task functions."""
from argparse import ArgumentParser, Namespace
import ast
from array import array
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path
import random
import re
import runpy
import statistics
import sys
import uuid

import numpy as np
import yaml


HERE = Path(__file__).resolve().parent
TARGET_FUNCTIONS = {"generate_random_uuid", "generate_random", "generate_input_output", "generate_samples"}
UUIDV4 = "[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
START = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
END = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
HEADER = "A special magic uuid is hidden within the following text. Make sure to memorize it. I will quiz you about the uuid afterwards.\n"
QUERY = re.compile(rf"\nWhat is the special magic uuid for ({UUIDV4}) mentioned in the provided text\?\Z")
RECORD = re.compile(rf"One of the special magic uuids for ({UUIDV4}) is: ({UUIDV4})\.\Z")
PREFIX = " The special magic uuid for {} mentioned in the provided text is"
EXPECTED = {"type_haystack": "needle", "type_needle_k": "uuids", "type_needle_v": "uuids",
            "num_needle_k": 1, "num_needle_v": 1, "num_needle_q": 1}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(payload):
    return sha256(payload).hexdigest()


def read_checked(path, expected):
    payload = path.read_bytes()
    require(digest(payload) == expected, "Pinned bytes changed for " + path.name)
    return payload


def line(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def put(path, content):
    with path.open("xb") as f:
        f.write(content)
    return {"bytes": len(content), "sha256": digest(content)}


def functions(path, names, context):
    source = ast.parse(path.read_bytes(), filename=str(path))
    selected = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in selected} == names and len(selected) == len(names),
            "Pinned author function roster changed")
    isolated = ast.Module(body=selected, type_ignores=[])
    exec(compile(isolated, str(path), "exec"), context)
    return context


def definitions(path):
    cfg = yaml.safe_load((path / "scripts/synthetic.yaml").read_bytes())["niah_multikey_3"]
    require(cfg == {"task": "niah", "args": EXPECTED}, "Pinned NVIDIA task changed")
    task = runpy.run_path(str(path / "scripts/data/synthetic/constants.py"))["TASKS"]["niah"]
    model = runpy.run_path(str(path / "scripts/data/template.py"))["Templates"]["meta-llama3"]
    require(task["tokens_to_generate"] == 128 and model == START + "{task_template}" + END,
            "Pinned task generation reserve or wrapping changed")
    return task, model


class OfficialHFCounting:
    def __init__(self, codec):
        self.codec = codec

    def text_to_tokens(self, text):
        return self.codec.tokenize(text)


def generate(niah, task, template, codec, spec):
    opts = Namespace(
        **EXPECTED, random_seed=spec["seed"], tokens_to_generate=task["tokens_to_generate"],
        max_seq_length=spec["max_seq_length"], model_template_token=0, remove_newline_tab=False,
        template=template.format(task_template=task["template"]) + task["answer_prefix"],
    )
    random.seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    # Exact active niah.py globals for type_haystack=needle and UUID keys/values.
    needle = "One of the special magic {type_needle_v} for {key} is: {value}."
    generator = functions(niah, TARGET_FUNCTIONS, {
        "args": opts, "random": random, "uuid": uuid, "TOKENIZER": OfficialHFCounting(codec),
        "haystack": needle, "needle": needle, "TASKS": {"niah": task},
        "tqdm": iter, "logger": logging.getLogger("ruler-upstream"),
    })
    return generator["generate_samples"](spec["num_samples"], opts.max_seq_length, "")


def parse_original(input_text, assistant_prefix):
    require(input_text.startswith(START + HEADER) and input_text.endswith(END),
            "Raw NVIDIA task/chat boundary differs")
    user = input_text[len(START):-len(END)]
    question = QUERY.search(user)
    require(question is not None, "Missing exact one-key question")
    key = question[1]
    require(assistant_prefix == PREFIX.format(key), "Wrong prefixed assistant continuation")
    haystack = user[len(HEADER):question.start()]
    records = [RECORD.fullmatch(x) for x in haystack.splitlines()]
    require(len(records) > 1 and all(records), "Needle haystack departed from official line grammar")
    pairs = tuple(m.groups() for m in records)
    require(len(set(k for k, _ in pairs)) == len(pairs) and len(set(v for _, v in pairs)) == len(pairs),
            "UUID collision within a key or payload column")
    hits = [(i, v) for i, (k, v) in enumerate(pairs) if k == key]
    require(len(hits) == 1 and all(re.fullmatch(UUIDV4, x) for p in pairs for x in p),
            "Independent exact UUID lookup failed")
    record_index, answer = hits[0]
    return user, pairs, key, record_index, answer


def id_digest(ids):
    words = array("I", ids)
    require(words.itemsize == 4, "Expected 32-bit token indices")
    if sys.byteorder != "little":
        words.byteswap()
    return digest(words.tobytes())


def normalized_score_api(upstream):
    f = functions(upstream / "scripts/eval/evaluate.py", {"postprocess_pred"}, {"re": re})
    scoring = runpy.run_path(str(upstream / "scripts/eval/synthetic/constants.py"))["TASKS"]["niah"]["metric_fn"]
    return f["postprocess_pred"], scoring


def score_predictions(predictions, truth, upstream):
    postprocess, score = normalized_score_api(upstream)
    require(predictions and len(predictions) == len(truth) and
            all(len(ref) == 1 and re.fullmatch(UUIDV4, ref[0]) for ref in truth), "Wrong one-key scoring geometry")
    clean = [postprocess(pred, {}) for pred in predictions]
    hits = [ref[0].lower() in pred.lower() for pred, ref in zip(clean, truth, strict=True)]
    exact = [ref[0] == pred for pred, ref in zip(clean, truth, strict=True)]
    official = score(clean, truth)
    require(round(sum(hits) / len(hits) * 100.0, 2) == official, "Exact upstream scorer differs")
    return {"official_ruler": official, "strict_em_percentage": round(100 * sum(exact) / len(exact), 2),
            "official_hits": sum(hits), "strict_hits": sum(exact),
            "null_continuations": sum(not pred for pred in clean), "rows": len(clean)}


def fixture(upstream):
    _, model = definitions(upstream)
    wanted = str(uuid.UUID(int=42, version=4))
    unwanted = str(uuid.UUID(int=56, version=4))
    query = str(uuid.UUID(int=83, version=4))
    distractor = str(uuid.UUID(int=97, version=4))
    records = f"One of the special magic uuids for {query} is: {wanted}.\nOne of the special magic uuids for {distractor} is: {unwanted}."
    input_text = model.format(task_template=HEADER + records +
                              f"\nWhat is the special magic uuid for {query} mentioned in the provided text?")
    parts = parse_original(input_text, PREFIX.format(query))
    require(parts[2:] == (query, 0, wanted), "Independent generated parser fixture failed")
    # Use a UUID with alphabetic digits so this tests case and whitespace separately.
    uppercase = "deadbeef-1111-4222-a333-444444444444"
    trials = ["  " + uppercase + "\n", "answer: " + uppercase, uppercase.upper(), "", "wrong\x00"]
    row = score_predictions(trials, [[uppercase]] * len(trials), upstream)
    require((row["official_hits"], row["strict_hits"], row["null_continuations"]) == (3, 1, 1),
            "Official/strict scorer fixture did not distinguish text additions and case")
    print("Independent UUID reader and exact NVIDIA evaluator fixtures passed.")


def materialize(upstream, tokenizer, out):
    from transformers import AutoTokenizer

    lock_raw = (HERE / "execution-lock.json").read_bytes()
    lock = json.loads(lock_raw)
    require(lock["locked_before_generation"], "Missing exact preregistration")
    for p, pins in ((HERE, lock["local_sha256"]), (upstream, lock["upstream_sha256"]),
                    (tokenizer, lock["tokenizer_sha256"])):
        for name, expected in pins.items():
            read_checked(p / name, expected)
    require(lock["python_version"] == sys.version.split()[0] and
            lock["runtime"] == {name: version(name) for name in lock["runtime"]}, "Tokenizer/RNG runtime changed")
    protocol = json.loads((HERE / "protocol.json").read_bytes())
    codec = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False)
    config = json.loads((tokenizer / "config.json").read_bytes())
    require(config["max_position_embeddings"] == protocol["model_native_context_tokens"] == 8192,
            "Wrong registered Llama native context")
    task, wrapper = definitions(upstream)
    fixture(upstream)
    out.mkdir(mode=0o700)
    for folder in ("blind", "truth"):
        (out / folder).mkdir(mode=0o700)
    owners, opaque_ids = set(), set()
    receipts, counts = {}, {}
    for panel_id, spec in protocol["panels"].items():
        source = generate(upstream / "scripts/data/synthetic/niah.py", task, wrapper, codec, spec)
        require(len(source) == spec["num_samples"], "Author generator returned wrong row count")
        blind, truth, lengths, needle_counts, target_quartiles = [], [], [], [], Counter()
        for i, row in enumerate(source):
            user, pairs, key, record_index, answer = parse_original(row["input"], row["answer_prefix"])
            require(row["index"] == i and row["outputs"] == [answer],
                    "Independent exact parser disagrees with the generated answer")
            distinct = {element for pair in pairs for element in pair}
            require(len(distinct) == 2 * len(pairs) and owners.isdisjoint(distinct),
                    "Repeated key/value inside or across sealed streams")
            owners.update(distinct)
            prompt = row["input"] + row["answer_prefix"]
            rendered = codec.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                                 add_generation_prompt=True) + row["answer_prefix"]
            require(rendered == prompt, "Legacy NVIDIA Llama wrapper is not byte-exact for registered tokenizer")
            ids = codec.encode(prompt, add_special_tokens=False, truncation=False)
            require(ids[0] == codec.bos_token_id and ids.count(codec.bos_token_id) == 1 and
                    len(codec.tokenize(prompt)) == len(ids), "Prompt wrapper or width changed")
            reserve = protocol["generation_tokens"]
            require(len(ids) + reserve == row["length"] == row["length_w_model_temp"] and
                    len(ids) + reserve <= spec["max_seq_length"] <= config["max_position_embeddings"],
                    "Native context overflow or official width breakdown")
            char_index = row["input"].find(answer)
            require(char_index >= 0 and row["input"].count(answer) == 1,
                    "Gold payload is not unique in the original prompt")
            target_position = len(codec.encode(row["input"][:char_index], add_special_tokens=False))
            require(target_position == row["token_position_answer"] and 0 < target_position < len(ids),
                    "Exact target token offset changed")
            opaque = digest(line([protocol["upstream_commit"], panel_id, spec["seed"], i]))
            require(opaque not in opaque_ids, "Unexpected opaque ID collision")
            opaque_ids.add(opaque)
            blind.append({"id": opaque, "input": row["input"], "answer_prefix": row["answer_prefix"],
                          "prompt_tokens": len(ids), "prompt_ids_sha256_le_u32": id_digest(ids)})
            truth.append({"id": opaque, "outputs": [answer], "target_token_position": target_position,
                          "canonical_record_index": record_index, "number_of_records": len(pairs)})
            lengths.append(len(ids))
            needle_counts.append(len(pairs))
            target_quartiles[min(3, 4 * record_index // len(pairs))] += 1

        for kind, rows in (("blind", blind), ("truth", truth)):
            name = f"{kind}/{panel_id}.jsonl"
            receipts[name] = put(out / name, b"".join(map(line, rows)))
        counts[panel_id] = {
            "rows": len(blind), "seed": spec["seed"], "nominal_tokens_including_generation": spec["max_seq_length"],
            "prompt_tokens_min": min(lengths), "prompt_tokens_median": statistics.median(lengths),
            "prompt_tokens_max": max(lengths), "total_reserve_tokens": reserve,
            "records_min": min(needle_counts), "records_max": max(needle_counts),
            "target_record_position_quartile_counts": [target_quartiles[i] for i in range(4)],
            "unique_exact_query_matches": len(blind),
        }
    safe = {"execution_lock_sha256": digest(lock_raw), "source_sha256": lock["upstream_sha256"],
            "counts": counts, "artifacts": receipts, "unique_uuids_across_keys_and_values": len(owners),
            "unique_private_query_ids": len(opaque_ids), "widths_independently_generated": True,
            "no_essay_or_third_party_filler": True, "official_prompt_wrapper_no_truncation": True,
            "model_scored": False}
    print("Count-only RULER admission SHA-256", put(out / "admission.json", line(safe))["sha256"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=HERE / "official-main")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--fixture", action="store_true")
    a = p.parse_args()
    if a.fixture:
        fixture(a.upstream)
    elif a.tokenizer and a.out:
        materialize(a.upstream, a.tokenizer, a.out)
    else:
        p.error("--tokenizer and --out are required without --fixture")
