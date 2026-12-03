"""Replay frozen ConditionalQA development choices into a separate numeric calibration role."""
from argparse import ArgumentParser
from hashlib import sha256
import hmac
from importlib import import_module
import inspect
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
E572 = "c1931b64099a48917592f8afa0d21efbc07c64895060609f8faf94b8aad0f388"
E566 = "49d90b6ca4173e614304070d6cc0e8d7c6315075ca1f13399f596e47d2e8aca8"
E570 = "7362c59bfd2971bea30dbba6cd28832036fdf238612556f60ac29f5a2726e88d"
ROLE = "official-development"
DEV_REPLAY_POINT = "                choices[component] = rank, (strong, nonadjacent, different_section)\n"
DEV_OBSERVER = "                observe(component, a, b, shape_bits, assets[url]['contents'], rank)\n"
GRAPH_REPLAY_POINT = "    reserved_components = {graph.root(v) for v in dev_urls | collision_urls}\n"
GRAPH_OBSERVER = "    observe(graph, dev_urls, retained, reserved_components)\n"
STAGE_FILES = {"materialize_dev_e582.py", "README.md"}
HEX = re.compile(r"[a-f0-9]{64}\Z")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verified_file(path, digest, cap):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and 0 < path.stat().st_size <= cap and HEX.fullmatch(digest) is not None, "canonical-stage-member")
    data = path.read_bytes()
    require(len(data) <= cap and sha256(data).hexdigest() == digest, "exact-stage-bytes")
    return data


def manifest(root, filename, pin, expected=None):
    raw = verified_file(root / filename, pin, 16384)
    seen = set()
    for line in raw.decode("ascii").splitlines():
        digest, leaf = line.split("  ", 1)
        require(Path(leaf).name == leaf and leaf not in seen, "unshadowed-read-only-stage-member")
        verified_file(root / leaf, digest, 2097152)
        seen.add(leaf)
    require(expected is None or seen == expected, "exact-source-stage-roster")
    return seen


def inherited(stage):
    seen = manifest(stage, "E572_STAGE.sha256", E572)
    require({"blind_tokens_e572.py", "materialize_e572.py"}.issubset(seen), "tokenizer-and-materializer-source")
    sys.path.insert(0, str(stage))
    worker = import_module("blind_tokens_e572")
    materializer = import_module("materialize_e572")
    require(Path(worker.__file__).resolve().parent == Path(materializer.__file__).resolve().parent == stage,
            "pinned-import-origins")
    return materializer, worker


def trace(function, point, call, observe):
    source = inspect.getsource(function)
    require(source.count(point) == 1 and call not in source, "exact-instrumentation-site")
    amended = source.replace(point, point + call)
    require(amended.replace(call, "") == source, "reversible-passive-observation")
    scope = {**function.__globals__, "observe": observe}
    exec(compile(amended, "<sealed-passive-source-observer>", "exec", dont_inherit=True), scope)
    return scope[function.__name__]


def source_choices(mat, historical, source, data, dev_safe, held_safe):
    dev_args = (data["development_questions"], data["shared_document_carrier"])
    picks = {}

    def retain(component, a, b, shape, contents, rank):
        picks[component] = mat.Winner(component, (a, b), tuple(shape), tuple(contents), rank)

    require(source.qualify(*dev_args) == dev_safe, "exact-e566-aggregate-replay")
    tracked_dev = trace(source.qualify, DEV_REPLAY_POINT, DEV_OBSERVER, retain)
    require(tracked_dev(*dev_args) == dev_safe and len(picks) == 49 and sum(p.shape[0] for p in picks.values()) == 45
            and sum(p.shape[1] for p in picks.values()) == 38 and sum(p.shape[2] for p in picks.values()) == 17,
            "all-original-e566-dev-winners-rejoined")

    final = []

    def observe_graph(graph, dev_urls, held_urls, reserved):
        final.append(({url: graph.root(url) for url in dev_urls}, {graph.root(url) for url in held_urls}, set(reserved)))

    held_args = (source, *(data[k] for k in mat.PIN_ORDER))
    tracked_union = trace(historical.qualify, GRAPH_REPLAY_POINT, GRAPH_OBSERVER, observe_graph)
    require(tracked_union(*held_args) == held_safe and len(final) == 1, "exact-e570-combined-source-graph-replay")
    dev_map, held_components, reserved = final[0]
    all_selected = [dev_map[p.endpoints[0].url] for p in picks.values()]
    require(len(dev_map) == 59 and held_components.isdisjoint(reserved)
            and len(all_selected) == len(set(all_selected)) and set(all_selected).isdisjoint(held_components),
            "no-selected-development-collisions-or-held-links")
    return list(picks.values())


def owner_tools(mat, blind, source):
    def bind(secret, release, pins, domain, value):
        data = blind.wire([mat.STUDY, ROLE, release, list(pins), domain, value])
        return hmac.digest(secret, data, "sha256").hex()

    mat.ROLE = ROLE
    return SimpleNamespace(pair_priority=source.pair_tie, opaque_handle=bind)


def token_worker(argv):
    p = ArgumentParser()
    for name in ("e572", "output", "tokenizer"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "pipe-sha256"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--pipe-bytes", type=int, required=True)
    args = p.parse_args(argv)
    manifest(HERE, "E582_STAGE.sha256", args.stage_sha256, STAGE_FILES)
    _, blind = inherited(args.e572)
    blind.ROLE = ROLE
    args.source_safe_sha256 = E566
    args.requests = 98
    print(blind.produce(args, sys.stdin.buffer))


def publish(args, blind, mat, tokens, keys, census):
    root = args.output
    require(root.is_absolute() and root.parent.resolve(strict=True) == root.parent, "fresh-canonical-owner-path")
    blind.private_folder(root.parent)
    root.mkdir(mode=0o700)
    isolated = root / "blind-reader"
    isolated.mkdir(mode=0o700)
    raw = blind.wire(tokens)
    input_pin = blind.digest(raw)
    require(len(raw) <= blind.PIPE_CAP, "bounded-role-isolated-input")
    cmd = [sys.executable, "-B", str(HERE / "materialize_dev_e582.py"), "token-worker",
           "--stage-sha256", args.stage_sha256, "--e572", str(args.e572), "--output", str(isolated),
           "--tokenizer", str(args.tokenizer), "--pipe-bytes", str(len(raw)), "--pipe-sha256", input_pin]
    proc = subprocess.run(cmd, input=raw, capture_output=True, check=False, timeout=180,
                          env={**os.environ, "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1",
                               "TRANSFORMERS_OFFLINE": "1"})
    require(proc.returncode == 0 and re.fullmatch(rb"[a-f0-9]{64}\n", proc.stdout), "position-only-blind-token-stage")
    pin = proc.stdout.decode("ascii").strip()
    for path in isolated.iterdir():
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600,
                "private-numeric-output-modes")
    note = blind.decode(verified_file(isolated / "token-receipt.safe.json", pin, 16384))
    require({p.name for p in isolated.iterdir()} == blind.BLIND_FILES and note["role"] == ROLE
            and note["source_safe_sha256"] == E566 and note["blind_input_sha256"] == input_pin
            and note["questions"] == 98 and note["candidate_instances"] == census["candidate_occurrences"]
            and note["tokenizer_sha256"] == blind.TOKENIZER_SHA and note["encoder_revision"] == blind.ENCODER_REVISION
            and note["long_input_policy_sha256"] == blind.LONG_POLICY and note["no_truncation"] is True
            and note["all_lexical_and_e5_occurrence_offsets_match"] is True
            and note["gold_or_model_scores_opened"] is False
            and note["native_raw_files_or_gold_key_opened_by_blind_process"] is False
            and note["no_encoding_or_ranking_ran"] is True, "exact-matching-blind-development-seal")
    for filename, key in (("tokens.private.npz", "tokens_sha256"), ("request-index.private.npz", "request_index_sha256"),
                          ("lexical-terms.private.npz", "lexical_terms_sha256")):
        verified_file(isolated / filename, note[key], blind.PIPE_CAP)
    grade = root / "owner-grading"
    grade.mkdir(mode=0o700)
    gold = {"study": mat.GOLD_STUDY, "role": ROLE, "release_id": args.release_id, "source_safe_sha256": E566,
            "token_receipt_sha256": pin, "tokens_sha256": note["tokens_sha256"],
            "request_index_sha256": note["request_index_sha256"], "pairs": keys}
    gold_hash = blind.write_new(grade / "gold.private.json", blind.wire(gold))
    safe = {"study": mat.STUDY, "role": ROLE, "release_id": args.release_id, "stage_sha256": args.stage_sha256,
            "source_safe_sha256": E566, "e570_exact_selection_rejoined": True, "e566_exact_selection_rejoined": True,
            "e570_combined_graph_safe_sha256": E570, "selected_dev_shared_component_pairs": 0,
            "selected_cross_role_components": 0, "owner_grading_key_write_after_blind_token_seal": True,
            "census": census, "blind_receipt_sha256": pin, "owner_gold_key_sha256": gold_hash,
            **{key: note[key] for key in ("tokens_sha256", "request_index_sha256", "lexical_terms_sha256")},
            "numeric_arrays_are_owner_restricted_content": True, "raw_request_text_written_to_disk_by_stage": False,
            "hpg_or_external_transfer_authorized": False, "publisher_official_test_question_member_opened": False,
            "new_model_fit_or_scoring_authorized": False, "author_scenario_parent_field_unverified": True,
            "known_sharc_shared_govuk_ancestry_exact_crosswalk_unresolved": True,
            "prior_kam_or_model_training_complete_source_independence_unverified": True,
            "status": "owner_materialization_complete"}
    print(blind.write_new(root / "handoff.safe.json", blind.wire(safe)))


def owner_main(argv):
    p = ArgumentParser(description=__doc__)
    for name in ("e572", "e570", "e566", "held-safe", "dev-safe", "train", "development", "documents", "tokenizer",
                 "release-key", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "release-id", "release-key-sha256"):
        p.add_argument("--" + name, required=True)
    args = p.parse_args(argv)
    manifest(HERE, "E582_STAGE.sha256", args.stage_sha256, STAGE_FILES)
    mat, blind = inherited(args.e572)
    registered = mat.verify_stage(E572)
    old = mat.historical_source(args.e570)
    dev = old.inherited_e566(args.e566)
    dev_bytes = verified_file(args.dev_safe, E566, 16384)
    old.verify_prior(dev, dev_bytes)
    held_receipt = verified_file(args.held_safe, E570, 32768)
    held_expected, pins = mat.prior_result(old, dev, held_receipt, registered)
    paths = dict(zip(mat.PIN_ORDER, (args.train, args.development, args.documents)))
    data = {key: dev.sealed_bytes(path, pins[key]) for key, path in paths.items()}
    hashes = tuple(blind.digest(data[key]) for key in mat.PIN_ORDER)
    require(hashes == tuple(registered["source_object_sha256"][key] for key in mat.PIN_ORDER), "exact-both-role-source-assets")
    wanted = source_choices(mat, old, dev, data, dev.decode(dev_bytes)["result"], held_expected)
    secret = mat.release_key(args.release_key, args.release_key_sha256)
    products = mat.products(owner_tools(mat, blind, dev), dev, wanted, data["development_questions"],
                            secret, args.release_id, hashes)
    require(products[2]["strict_pairs"] == 49 and products[2]["strong_pairs"] == 45 and products[2]["requests"] == 98,
            "calibration-complete-frozen-denominator")
    publish(args, blind, mat, *products)


def main(argv):
    try:
        if argv[:1] == ["token-worker"]:
            token_worker(argv[1:])
        else:
            owner_main(argv)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, subprocess.TimeoutExpired):
        raise SystemExit("e582-exact-source-or-custody-stop") from None


if __name__ == "__main__":
    main(sys.argv[1:])
