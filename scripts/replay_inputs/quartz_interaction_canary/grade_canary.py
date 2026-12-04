"""Grade only the sealed invented QuartZ-style reader canary in owner custody."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from tempfile import TemporaryDirectory

import numpy as np


STUDY = "kam-quartz-style-reader-canary-owner-grade-v1"
WIRE_STUDY = "kam-quartz-style-reader-canary-wire-v1"
WORKER_STUDY = "kam-quartz-style-reader-canary-worker-results-v1"
KEY_STUDY = "kam-quartz-style-reader-canary-grade-key-v1"
PROTOCOL_PIN = "f20f8a9d7ac1a19a7f34597f1ac85437fe350147485a2b4f737805d3732c0048"
MODEL_PIN = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONFIG_PIN = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
ARMS = ("full", "scenario_only", "rule_only", "full_nuisance")
PIN_FIELDS = {"protocol_sha256", "tokenizer_sha256", "tokenizer_config_sha256",
              "renderer_sha256", "family_inventory_sha256"}
FAMILIES, QUERIES = 24, 96
MIN_FAMILIES, MIN_QUERIES = 12, 82
DRAWS, BOOTSTRAP_SEED = 20_000, 612743
HASH = re.compile(r"[0-9a-f]{64}")
CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
CHAT_PREFIX = (128000, 128006, 882, 128007, 271)
CHAT_SUFFIX = (128009, 128006, 78191, 128007, 271)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_digest(value):
    return isinstance(value, str) and bool(HASH.fullmatch(value))


def check_path(path, *, directory=False, private=True):
    info = path.stat(follow_symlinks=False)
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    require(expected(info.st_mode), "expected a regular file or real owner directory")
    if private:
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "canary inputs and release directory require owner custody")


def authenticate(path, pin, *, private=True):
    check_path(path, private=private)
    content = path.read_bytes()
    require(is_digest(pin) and sha256(content).hexdigest() == pin, f"commitment mismatch for {path.name}")
    return content


def reject_duplicate_fields(items):
    result = {}
    for field, value in items:
        require(field not in result, "a sealed JSON input contains a duplicate field")
        result[field] = value
    return result


def sealed_object(content):
    return json.loads(content, object_pairs_hook=reject_duplicate_fields)


def require_fields(item, names, message):
    require(isinstance(item, dict) and set(item) == set(names), message)


def validate_wire(wire):
    require_fields(wire, ("study", "option_tokens", "pins", "rows"), "unexpected label-free wire schema")
    require(wire["study"] == WIRE_STUDY and wire["option_tokens"] == [32, 33] and type(wire["rows"]) is list
            and len(wire["rows"]) == QUERIES, "unexpected wire study, option tokens or roster size")
    pins = wire["pins"]
    require_fields(pins, PIN_FIELDS, "unexpected sealed source pin fields")
    require(all(map(is_digest, pins.values())) and pins["protocol_sha256"] == PROTOCOL_PIN
            and pins["tokenizer_sha256"] == TOKENIZER_PIN and pins["tokenizer_config_sha256"] == CONFIG_PIN,
            "wire source pins failed the frozen prospect authority")
    rows = {}
    for row in wire["rows"]:
        require_fields(row, ("id", "presentations"), "wire row exposes extra fields or lacks presentations")
        require(is_digest(row["id"]) and row["id"] not in rows, "duplicated or malformed wire row identity")
        presentations = row["presentations"]
        require_fields(presentations, ARMS, "a wire row is missing a registered visibility arm")
        for pair in presentations.values():
            require(type(pair) is list and len(pair) == 2 and all(type(mirror) is list for mirror in pair)
                    and len(CHAT_PREFIX) + len(CHAT_SUFFIX) < len(pair[0]) == len(pair[1]) <= 8192
                    and pair[0] != pair[1], "invalid equal-length ordinary and reversed presentations")
            for mirror in pair:
                require(tuple(mirror[:len(CHAT_PREFIX)]) == CHAT_PREFIX
                        and tuple(mirror[-len(CHAT_SUFFIX):]) == CHAT_SUFFIX
                        and all(type(token) is int and 0 <= token < CHAT_PREFIX[0]
                                for token in mirror[len(CHAT_PREFIX):-len(CHAT_SUFFIX)]),
                        "wire mirror lost pinned native chat geometry")
        rows[row["id"]] = presentations
    return rows


def validate_raw(raw, rows, pins, wire_pin, model_pin):
    require_fields(raw, ("study", "wire_sha256", "source_pins", "protocol_sha256", "model_receipt_sha256",
                         "gpu", "job", "records"), "unexpected blinded worker result schema")
    require(raw["study"] == WORKER_STUDY and raw["wire_sha256"] == wire_pin
            and raw["source_pins"] == pins and raw["protocol_sha256"] == PROTOCOL_PIN
            and raw["model_receipt_sha256"] == model_pin,
            "worker result does not bind the exact wire, source pins, model and protocol")
    require(isinstance(raw["gpu"], str) and bool(raw["gpu"].strip())
            and isinstance(raw["job"], str) and raw["job"].isascii() and raw["job"].isdecimal()
            and int(raw["job"]) > 0 and len(raw["records"]) == QUERIES, "worker run identity or count is incomplete")
    result = {}
    for expected, row in zip(rows, raw["records"], strict=True):
        require_fields(row, ("id", "margins"), "a blinded outcome record contains extra or missing fields")
        require(row["id"] == expected, "worker result row ordering differs from the sealed wire")
        margins = row["margins"]
        require_fields(margins, ARMS, "worker result is missing a registered margin arm")
        for pair in margins.values():
            require(type(pair) is list and len(pair) == 2
                    and all(type(value) in (int, float) and math.isfinite(value) for value in pair),
                    "invalid finite raw mirror margins")
        result[expected] = margins
    return result


def validate_key(key, rows, wire_pin):
    require_fields(key, ("study", "wire_sha256", "protocol_sha256", "rows"), "unexpected private owner key schema")
    require(key["study"] == KEY_STUDY and key["wire_sha256"] == wire_pin
            and key["protocol_sha256"] == PROTOCOL_PIN and len(key["rows"]) == QUERIES,
            "owner key does not bind the exact wire and prospect")
    families = {}
    for expected, row in zip(rows, key["rows"], strict=True):
        require_fields(row, ("id", "family", "rule_index", "scenario_index", "gold"),
                       "unexpected private owner key row fields")
        require(row["id"] == expected and is_digest(row["family"]), "owner key order or family handle differs")
        rule, scenario, gold = (row[name] for name in ("rule_index", "scenario_index", "gold"))
        require(all(type(bit) is int and bit in (0, 1) for bit in (rule, scenario, gold))
                and gold == rule ^ scenario, "invalid factor indices or independently typed XOR label")
        corners = families.setdefault(row["family"], {})
        require((rule, scenario) not in corners, "the owner key repeats a family corner")
        corners[rule, scenario] = expected, gold
    require(len(families) == FAMILIES and all(set(corners) == set(CORNERS) for corners in families.values())
            and not set(families) & set(rows), "owner key must contain 24 distinct opaque complete families")
    return families


def signed_words(pair):
    return tuple(struct.pack("!d", float(value)) for value in pair)


def omission_audit(wire, margins, families):
    result = {}
    for arm in ("scenario_only", "rule_only"):
        matched_pairs = 0
        mismatches = [0, 0]
        for corners in families:
            for visible in (0, 1):
                pair = ((0, visible), (1, visible)) if arm == "scenario_only" else ((visible, 0), (visible, 1))
                left, right = (corners[key][0] for key in pair)
                require(wire[left][arm] == wire[right][arm],
                        "the removed-factor arm leaked through its exact token sequences")
                for mirror, (a, b) in enumerate(zip(signed_words(margins[left][arm]),
                                                    signed_words(margins[right][arm]), strict=True)):
                    mismatches[mirror] += int(a != b)
                matched_pairs += 1
        result[arm] = {"hidden_sign_pairs": matched_pairs, "presentation_pairs": 2 * matched_pairs,
                       "exact_token_repeats": True, "different_score_words_by_order": mismatches,
                       "exact_score_repeats": not any(mismatches)}
    return result


def rates(correct):
    return {"correct": int(correct.sum()), "denominator": int(correct.size),
            "fraction": float(correct.mean())}


def arm_report(data, gold):
    oriented = data * gold
    correct = oriented > 0
    both = correct.all(axis=2)
    strict = both.all(axis=1)
    # First align both raw observed orders to ordinary candidate order.
    aligned = data[:, :, 0] / 2 - data[:, :, 1] / 2
    signed_interaction = (aligned * gold[:, :, 0]).mean(axis=1)
    report = {"pooled": rates(correct), "ordinary": rates(correct[:, :, 0]), "reversed": rates(correct[:, :, 1]),
              "both_orders": rates(both), "strict_families": rates(strict),
              "tied_presentations": int((data == 0).sum()),
              "tied_by_order": (data == 0).sum(axis=(0, 1)).tolist(),
              "signed_four_corner_mean_logits": float(signed_interaction.mean())}
    by_family = {"pooled_accuracy": correct.mean(axis=(1, 2)), "both_order_accuracy": both.mean(axis=1),
                 "strict_family_accuracy": strict.astype(np.float64), "signed_four_corner_mean_logits": signed_interaction}
    return report, by_family


def nuisance(full, nuisance_by_family):
    draws = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(FAMILIES, size=(DRAWS, FAMILIES))
    result = {}
    for name, baseline in full.items():
        delta = nuisance_by_family[name] - baseline
        sampled = delta[draws].mean(axis=1)
        result[name] = {"mean": float(delta.mean()),
                        "paired_pointwise_95_interval": np.quantile(sampled, (.025, .975)).tolist()}
    return result


def grade(wire, raw, key, provenance):
    inputs = validate_wire(wire)
    observed = validate_raw(raw, inputs, wire["pins"], provenance["wire_sha256"], provenance["model_receipt_sha256"])
    owner = validate_key(key, inputs, provenance["wire_sha256"])
    families = [owner[handle] for handle in sorted(owner)]
    omission = omission_audit(inputs, observed, families)
    gold = np.array([[[2 * corners[corner][1] - 1, 1 - 2 * corners[corner][1]]
                      for corner in CORNERS] for corners in families], dtype=np.int8)
    scores, by_family = {}, {}
    for arm in ARMS:
        data = np.array([[observed[corners[corner][0]][arm] for corner in CORNERS] for corners in families],
                        dtype=np.float64)
        scores[arm], by_family[arm] = arm_report(data, gold)
    for arm, control in omission.items():
        score = scores[arm]
        total, correct = (score["pooled"][field] for field in ("denominator", "correct"))
        non_tied = total - score["tied_presentations"]
        control.update({"non_tied_presentations": non_tied, "non_tied_correct": correct,
                        "non_tied_accuracy": correct / non_tied if non_tied else None,
                        "pooled_at_most_one_half_counting_ties_as_failures": 2 * correct <= total,
                        "exact_half_of_non_ties_correct": 2 * correct == non_tied,
                        "zero_strict_families": score["strict_families"]["correct"] == 0})
        control["passed"] = (control["exact_score_repeats"] and control["pooled_at_most_one_half_counting_ties_as_failures"]
                             and control["exact_half_of_non_ties_correct"] and control["zero_strict_families"])
    full = scores["full"]
    competence = {"strict_families_at_least_12": full["strict_families"]["correct"] >= MIN_FAMILIES,
                  "both_order_queries_at_least_82": full["both_orders"]["correct"] >= MIN_QUERIES}
    passed = all(competence.values()) and all(control["passed"] for control in omission.values())
    return {"study": STUDY, **provenance, "source_pins": wire["pins"], "protocol_sha256": PROTOCOL_PIN,
            "gpu": raw["gpu"], "job": raw["job"], "scope": "invented-language reader commissioning only",
            "families": FAMILIES, "queries_per_arm": QUERIES, "presentations_per_arm": 2 * QUERIES,
            "scores": scores, "full_competence": competence, "omission_checks": omission,
            "decision": "canary_pass" if passed else "canary_miss",
            "nuisance_minus_full": nuisance(by_family["full"], by_family["full_nuisance"]),
            "nuisance_bootstrap": {"draws": DRAWS, "seed": BOOTSTRAP_SEED, "rng": "NumPy PCG64",
                                   "unit": "paired whole invented family", "interval": "pointwise percentile 95%"},
            "signed_margin": "mean of (ordinary B-A minus reversed B-A)/2 times ordinary XOR answer sign, by family",
            "zero_margins_treated_as_incorrect": True}


def grade_paths(args):
    require(args.model_receipt_sha256 == MODEL_PIN, "the canary model does not match the pinned frozen Llama")
    authenticate(args.protocol, PROTOCOL_PIN, private=False)
    authenticate(args.model_receipt, MODEL_PIN, private=False)
    wire = authenticate(args.wire, args.wire_sha256)
    raw = authenticate(args.raw, args.raw_sha256)
    owner = authenticate(args.owner_key, args.owner_key_sha256)
    # Verify every byte commitment before opening any private signed outcomes.
    provenance = {"wire_sha256": args.wire_sha256, "raw_sha256": args.raw_sha256,
                  "owner_key_sha256": args.owner_key_sha256, "model_receipt_sha256": MODEL_PIN,
                  "grader_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    return grade(sealed_object(wire), sealed_object(raw), sealed_object(owner), provenance)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("raw", "wire", "owner-key", "protocol", "model-receipt", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("raw", "wire", "owner-key", "model-receipt"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    check_path(args.out.parent, directory=True)
    require(not args.out.exists() and not args.out.is_symlink(), "use a fresh owner-only aggregate output")
    result = grade_paths(args)
    with TemporaryDirectory(prefix=".pending-quartz-owner-", dir=args.out.parent) as directory:
        output = Path(directory) / args.out.name
        output.write_text(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n")
        os.link(output, args.out)


if __name__ == "__main__":
    main()
