"""Verify the FewRel context-control artifact and registered aggregate decisions."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "receipts"
NATIVE = HERE.parent / "fewrel_native_prefix"
REPAIR = NATIVE / "prompt_role_repair"
SMOLLM3 = HERE.parent / "fewrel_smollm3_role_replication"
TWO_VIEW = HERE.parent / "fewrel_native_two_view" / "receipts"
FILES = {
    "README.md", "context_control.py", "execution-lock.json", "protocol.json", "replay.py", "verify_public.py",
    "receipts/aggregate.json", "receipts/cpu-admission-receipt.json", "receipts/input-seal.json",
    "receipts/prior-adaptive-v1-seal.json", "receipts/score-seal.json", "receipts/token-replay-seal.json",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    pins = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(name in FILES and name not in pins, f"Unexpected checksum entry {name}")
        require(digest(HERE / name) == expected, f"Publication checksum differs for {name}")
        pins[name] = expected
    actual = {path.relative_to(HERE).as_posix() for path in HERE.rglob("*") if path.is_file()}
    require(set(pins) == FILES and actual == FILES | {"SHA256SUMS"}, "Unexpected package contents")
    plan = load(HERE / "protocol.json")
    execution = load(HERE / "execution-lock.json")
    require(execution == {"code_sha256": pins["context_control.py"], "protocol_sha256": pins["protocol.json"]},
            "Frozen code or protocol differs")
    dependencies = {
        "native_code": NATIVE / "native.py", "native_protocol": NATIVE / "protocol.json",
        "role_renderer": REPAIR / "repair.py", "role_glossary": REPAIR / "contexts.json",
        "model_reader": SMOLLM3 / "replicate.py", "model_protocol": SMOLLM3 / "reader-protocol.json",
        "model_lock": SMOLLM3 / "model-lock.json", "model_assets": SMOLLM3 / "verified-assets.json",
    }
    require(plan["software_sha256"] == {name: digest(path) for name, path in dependencies.items()},
            "Registered software dependency differs")
    prior = {
        "native": NATIVE / "input-lock.json", "wording-v1": TWO_VIEW / "prior-explicit-v1-seal.json",
        "wording-v2": REPAIR / "input-seal.json", "adaptive-v1": ARCHIVE / "prior-adaptive-v1-seal.json",
        "adaptive-v2": TWO_VIEW / "input-seal.json", "adaptive-timing-v1": TWO_VIEW / "timing-input-seal.json",
    }
    require(plan["prior_selection_seals_sha256"] == {name: digest(path) for name, path in prior.items()},
            "Previous selection commitment differs")
    require(load(prior["adaptive-v1"])["stages"] == load(prior["adaptive-v2"])["stages"],
            "Earlier adaptive panels differ")
    require(load(prior["wording-v1"])["case_sha256"] == load(prior["wording-v2"])["case_sha256"],
            "Earlier wording panels differ")

    inputs = load(ARCHIVE / "input-seal.json")
    token = load(ARCHIVE / "token-replay-seal.json")
    scores = load(ARCHIVE / "score-seal.json")
    result = load(ARCHIVE / "aggregate.json")
    admission = load(ARCHIVE / "cpu-admission-receipt.json")
    admitted = admission["attempts"][-1]
    require(admission["protocol_sha256"] == pins["protocol.json"]
            and admitted["code_sha256"] == pins["context_control.py"]
            and admitted["execution_lock_sha256"] == inputs["execution_lock_sha256"] == pins["execution-lock.json"]
            and admitted["input_seal_sha256"] == admitted["independent_cpu_input_seal_sha256"]
            == token["input_seal_sha256"] == pins["receipts/input-seal.json"]
            and admitted["byte_identical_blind_panel_and_token_commitments"]
            and admitted["status"] == "passed"
            and admitted["models_scored_in_admission"] == 0
            and not admitted["natural_target_fields_parsed_in_admission"], "CPU admission binding differs")
    require(inputs["source_manifest_sha256"] == plan["source_manifest_sha256"]
            and not inputs["model_inference"] and not inputs["graded_gold_loaded"],
            "Blind selection receipt differs")
    require(inputs["prompt_streams"] == token["prompt_streams"] == result["prompt_streams"]
            and token["runtime"]["verified_assets_sha256"] == plan["software_sha256"]["model_assets"]
            and token["runtime"]["model_revision"] == load(SMOLLM3 / "model-lock.json")["commit"],
            "Tokenizer or frozen model commitment differs")
    require(scores["token_replay_seal_sha256"] == pins["receipts/token-replay-seal.json"]
            and result["score_seal_sha256"] == pins["receipts/score-seal.json"]
            and not scores["gold_loaded"], "Score seal differs")

    n = plan["pairs_per_family"]
    families = plan["families"]
    arms = plan["arms"]
    pairs = n * len(families)
    require(inputs["selected_pairs"] == dict.fromkeys(families, n)
            and set(result["family_metrics"]) == set(families)
            and set(inputs["prompt_streams"]) == set(arms), "Panel geometry differs")
    counts = {}
    for arm in arms:
        streams = inputs["prompt_streams"][arm]
        require(streams["b4_batches"] == 2 * pairs and streams["views"] == 8 * pairs,
                "Prompt view count differs")
        hits = [result["family_metrics"][family][arm] for family in families]
        require(all(cell["sources"] == 2 * n for cell in hits), "Family source count differs")
        counts[arm] = sum(round(cell["pooled_complete_pair_em"] * n) for cell in hits)
        require(isclose(result["macro_pooled_pair_em"][arm], counts[arm] / pairs), "Macro accuracy differs")
    require(pairs == 72 and counts == {"literal": 37, "anonymized": 24, "identity_only": 43},
            "Reported hit counts differ")

    primary = result["literal_minus_identity_only"]
    secondary = result["anonymized_minus_literal"]
    for contrast, first, second, bounds in (
        (primary, "literal", "identity_only", (-16, 4)),
        (secondary, "anonymized", "literal", (-22, -4)),
    ):
        require(isclose(contrast["difference"], (counts[first] - counts[second]) / pairs)
                and all(isclose(value, bound / pairs) for value, bound in
                        zip(contrast["conditional_95pct"], bounds, strict=True)),
                "Reported paired difference or interval differs")
    healthy = counts["literal"] / pairs >= 0.40
    decisions = {
        "literal_capability_floor_met": healthy,
        "registered_context_use_gate": healthy and primary["difference"] >= 0.10
        and primary["conditional_95pct"][0] > 0,
        "registered_anonymized_retention_gate": healthy and secondary["conditional_95pct"][0] >= -0.10,
        "registered_marked_name_dependence_gate": healthy and secondary["difference"] <= -0.10
        and secondary["conditional_95pct"][1] < 0,
    }
    require(all(result[label] is decision for label, decision in decisions.items()),
            "Registered decision differs")
    return counts


if __name__ == "__main__":
    hits = verify()
    print(f"Verified frozen code, public commitments and 72 paired outcomes. Complete-pair hits {hits}.")
