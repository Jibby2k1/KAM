"""Render the frozen invented four-view families as label-free Llama tokens."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from reader_tokens import CONFIG_PIN, OPTION_IDS, TOKENIZER_PIN, PinnedLlamaChat


PROTOCOL_PIN = "f20f8a9d7ac1a19a7f34597f1ac85437fe350147485a2b4f737805d3732c0048"
WIRE_STUDY = "kam-quartz-style-reader-canary-wire-v1"
KEY_STUDY = "kam-quartz-style-reader-canary-grade-key-v1"
FAMILY_STUDY = "kam-quartz-invented-rule-families-v1"
ARMS = ("full", "scenario_only", "rule_only", "full_nuisance")
FACTORS = tuple(product((0, 1), repeat=2))
FIELDS = {"id", "candidates", "input_attribute", "target_attribute", "rule_text", "scenario_text", "question", "nuisance"}


def digest(data):
    return sha256(data).hexdigest()


def encode(document):
    return (json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def opaque(*parts):
    return digest(encode([WIRE_STUDY, *parts]))


def plain_text(text):
    return (isinstance(text, str) and text == text.strip() and len(text) > 1
            and all(char.isprintable() for char in text) and "<|" not in text)


def validate_families(data):
    if set(data) != {"study", "records"} or data["study"] != FAMILY_STUDY or len(data["records"]) != 24:
        raise ValueError("expected the registered 24-family invented inventory")
    ids, domain_pairs, all_names = set(), set(), set()
    for family in data["records"]:
        if set(family) != FIELDS or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", family["id"]):
            raise ValueError("unexpected family fields or identifier")
        for field in ("candidates", "rule_text", "scenario_text"):
            pair = family[field]
            if (type(pair) is not list or len(pair) != 2 or not all(map(plain_text, pair))
                    or pair[0].casefold() == pair[1].casefold()):
                raise ValueError("every candidate, rule and scenario pair must contain two distinct strings")
        if not all(plain_text(family[field]) for field in ("input_attribute", "target_attribute", "question", "nuisance")):
            raise ValueError("expected plain attributes, question and nuisance")
        names = {name.casefold() for name in family["candidates"]}
        pair = family["input_attribute"].casefold(), family["target_attribute"].casefold()
        if family["id"] in ids or pair in domain_pairs or names & all_names or pair[0] == pair[1]:
            raise ValueError("families reused a label, attribute pair or named candidate")
        if any(name in rule.casefold() for name in names for rule in family["rule_text"]):
            raise ValueError("a rule revealed candidate names")
        if not all(all(name in scenario.casefold() for name in names) and pair[1] not in scenario.casefold()
                   for scenario in family["scenario_text"]):
            raise ValueError("a scenario lacks both ordered candidates or includes the target attribute")
        if any(label in family["nuisance"].casefold() for label in (*names, *pair)):
            raise ValueError("nuisance repeats a candidate or task attribute")
        ids.add(family["id"])
        domain_pairs.add(pair)
        all_names.update(names)
    return data["records"]


def render_prompt(family, arm, rule, scenario, order):
    fields = ["Answer the question for the setup described. Reply with A or B."]
    if arm != "scenario_only":
        fields.append("Setup rule: " + family["rule_text"][rule])
    if arm == "full_nuisance":
        fields.append("Extra note: " + family["nuisance"])
    if arm != "rule_only":
        fields.append("Scenario: " + family["scenario_text"][scenario])
    left, right = family["candidates"][::order]
    fields.extend(("Question: " + family["question"], f"A. {left}", f"B. {right}"))
    return "\n".join(fields)


def render_family(family, chat):
    views = {}
    for left, right in FACTORS:
        views[left, right] = {
            arm: [chat.encode(render_prompt(family, arm, left, right, order)) for order in (1, -1)]
            for arm in ARMS
        }
        for tokens in views[left, right].values():
            if len(tokens[0]) != len(tokens[1]) or tokens[0] == tokens[1]:
                raise ValueError(f"candidate reversal lost equal-width native geometry in {family['id']}")
    for left, right in FACTORS:
        if (views[left, right]["scenario_only"] != views[1-left, right]["scenario_only"]
                or views[left, right]["rule_only"] != views[left, 1-right]["rule_only"]):
            raise ValueError("an omitted factor remained visible")
    full = {tuple(tokens) for view in views.values() for tokens in view["full"]}
    if len(full) != 8:
        raise ValueError("the registered both-factor views did not remain distinct")
    return views


def render(family_data, pins, chat):
    pairs = []
    for family in validate_families(family_data):
        family_id = opaque("family", family["id"])
        for indices, models in render_family(family, chat).items():
            left, right = indices
            row_id = opaque("view", family_id, left, right)
            pairs.append(({"id": row_id, "presentations": models},
                          {"id": row_id, "family": family_id, "rule_index": left,
                           "scenario_index": right, "gold": left ^ right}))
    pairs.sort(key=lambda pair: pair[0]["id"])
    rows, keys = (list(column) for column in zip(*pairs, strict=True))
    wire = encode({"study": WIRE_STUDY, "option_tokens": list(OPTION_IDS), "pins": pins, "rows": rows})
    key = encode({"study": KEY_STUDY, "wire_sha256": digest(wire), "protocol_sha256": PROTOCOL_PIN, "rows": keys})
    safe = encode({"study": WIRE_STUDY, "pins": pins, "wire_sha256": digest(wire), "grade_key_sha256": digest(key),
                   "families": 24, "views": len(rows), "native_presentations": len(rows) * len(ARMS) * 2,
                   "single_factor_hidden_complement_tokens_exact": True,
                   "all_mirror_pairs_exact_width": True, "publisher_source_read": False})
    return wire, key, safe


def write_release(destination, outputs):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".canary-render-", dir=destination.parent) as directory:
        stage = Path(directory) / "release"
        for role in ("worker", "owner"):
            (stage / role).mkdir(mode=0o700, parents=True)
        for path, data in zip(("worker/wire.private.json", "owner/grade-key.private.json", "render.safe.json"),
                              outputs, strict=True):
            with (stage / path).open("xb") as target:
                target.write(data)
        stage.rename(destination)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("families", "protocol", "tokenizer", "tokenizer-config", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--families-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    family_bytes = args.families.read_bytes()
    if digest(family_bytes) != args.families_sha256 or digest(args.protocol.read_bytes()) != PROTOCOL_PIN:
        raise ValueError("frozen family inventory or canary protocol differs")
    pins = {"protocol_sha256": PROTOCOL_PIN, "tokenizer_sha256": TOKENIZER_PIN,
            "tokenizer_config_sha256": CONFIG_PIN, "renderer_sha256": digest(Path(__file__).read_bytes()),
            "family_inventory_sha256": args.families_sha256}
    chat = PinnedLlamaChat(args.tokenizer, args.tokenizer_config)
    outputs = render(json.loads(family_bytes), pins, chat)
    write_release(args.out, outputs)
    print(outputs[-1].decode().strip())


if __name__ == "__main__":
    main()
