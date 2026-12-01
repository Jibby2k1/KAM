"""Registered FewRel prompt intervention with a CPU blind seal and separate grading."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
from statistics import mean
import unicodedata

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent
FEWREL_ROOT = MODEL_ROOT.parent
SPEC = HERE / "protocol.json"
EXECUTION_LOCK = HERE / "execution-lock.json"
ARMS = ("literal", "anonymized", "identity_only")
JOIN_FIELDS = ("pair_id", "source_id", "id")
READER_FIELDS = {"id", "asked_role", "candidate_spans", "relation_label", "relation_gloss", "tokens"}
JOIN_PATTERNS = {field: re.compile(rb'(?:\{|,)"' + field.encode() + rb'":"([0-9a-f]{64})"(?=,|\})')
                 for field in JOIN_FIELDS}
MODULE = importlib.util.spec_from_file_location("frozen_smollm3", MODEL_ROOT / "replicate.py")
replicate = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(replicate)
native, repair = replicate.native, replicate.repair


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ordered_bytes(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode()


def verify_software():
    plan = native.load(SPEC)
    dependencies = {"native_code": repair.CORE, "native_protocol": native.PATH,
                    "role_renderer": replicate.REPAIR, "role_glossary": repair.SOURCE,
                    "model_reader": Path(replicate.__file__), "model_protocol": replicate.PROTOCOL,
                    "model_lock": replicate.MODEL_LOCK, "model_assets": MODEL_ROOT / "verified-assets.json"}
    pins = {name: native.digest(path) for name, path in dependencies.items()}
    require(pins == plan["software_sha256"], "Frozen source or model provenance differs")
    require(native.load(EXECUTION_LOCK) ==
            {"code_sha256": native.digest(Path(__file__)), "protocol_sha256": native.digest(SPEC)},
            "Execution lock differs")
    return plan


def source_paths(splits, plan):
    _, manifest = native.input_lock(splits)
    require(native.digest(splits / "split-manifest.json") == plan["source_manifest_sha256"],
            "Unexpected source split manifest")
    out = {}
    for family in plan["families"]:
        paths = [splits / "primary" / f"{kind}-{family}.jsonl" for kind in ("labels", "reader-literal")]
        for path in paths:
            pin = manifest["artifact_commitments"][path.relative_to(splits).as_posix()]
            require(native.digest(path) == pin["sha256"], "Source file digest differs")
        out[family] = paths
    return out


def pair_identifiers(panel, field):
    return {pair[field] for rows in panel.values() for pair in rows}


def previous_pairs(plan):
    reader = FEWREL_ROOT / "native_prefix_reader"
    adaptive = MODEL_ROOT / "two_view_policy"
    directories = {"native": (reader / "native-v1", "input-lock.json"),
                   "wording-v1": (reader / "prompt_role_repair" / "fresh-v1", "input-seal.json"),
                   "wording-v2": (reader / "prompt_role_repair" / "fresh-v2", "input-seal.json"),
                   "adaptive-v1": (adaptive / "frozen-v1", "input-seal.json"),
                   "adaptive-v2": (adaptive / "frozen-v2", "input-seal.json"),
                   "adaptive-timing-v1": (adaptive / "timing-v1", "input-seal.json")}
    sets = {}

    def selected(path, pin, field):
        require(native.digest(path) == pin, "Prior blind panel digest differs")
        return pair_identifiers(native.load(path), field)

    for name, (folder, seal_name) in directories.items():
        seal = folder / seal_name
        require(native.digest(seal) == plan["prior_selection_seals_sha256"][name], "Prior selection seal differs")
        receipt = native.load(seal)
        if name == "native":
            sets[name] = selected(folder / "blind-case-pairs.json", receipt["sha256"], "pair")
        elif name.startswith("wording"):
            sets[name] = selected(folder / "blind-natural.json", receipt["case_sha256"], "pair_id")
        elif name == "adaptive-timing-v1":
            sets[name] = selected(folder / "blind.json", receipt["blind_sha256"], "pair")
        else:
            calibration = selected(folder / "blind-calibration.json", receipt["stages"]["calibration"]["sha256"], "pair")
            test = selected(folder / "blind-test.json", receipt["stages"]["test"]["sha256"], "pair")
            require(calibration.isdisjoint(test), "Earlier adaptive splits overlap")
            sets[name] = calibration | test
    return set.union(*sets.values()), {name: len(ids) for name, ids in sets.items()}


def join_index(file):
    """Project only the authorized identifiers from the canonical JSONL bytes."""
    with file.open("rb") as stream:
        for line in stream:
            matches = [pattern.findall(line) for pattern in JOIN_PATTERNS.values()]
            require(all(len(values) == 1 for values in matches), "Opaque join projection differs")
            yield tuple(values[0].decode("ascii") for values in matches)


def normalize(token):
    return unicodedata.normalize("NFKC", token).casefold().strip()


def quartet_geometry(group):
    require(len(group) == 4 and all(set(row) == READER_FIELDS for row in group), "Bad blind role quartet")
    require(all(row["tokens"] == group[0]["tokens"] for row in group), "A source's context varies within quartet")
    expected = {(role, earlier_first) for role in ("subject", "object") for earlier_first in (False, True)}
    require({(row["asked_role"], row["candidate_spans"][0] < row["candidate_spans"][1]) for row in group}
            == expected, "Quartet missing role/layout")
    spans = sorted(group[0]["candidate_spans"])
    require(len(spans) == 2 and all(sorted(row["candidate_spans"]) == spans for row in group),
            "A source's candidates vary")
    return spans


def erase_candidate_identity(row, arm):
    if arm == "literal":
        return row
    require(arm in ARMS, "Unknown arm")
    tokens, reformatted, shifted, previous = row["tokens"], [], {}, 0
    for start, stop in sorted(row["candidate_spans"]):
        require(previous <= start < stop <= len(tokens), "Invalid mention spans")
        fill = tokens[start:stop] if arm == "identity_only" else ["entity"]
        if arm == "anonymized":
            reformatted.extend(tokens[previous:start])
        shifted[(start, stop)] = [len(reformatted), len(reformatted) + len(fill)]
        reformatted.extend(fill)
        previous = stop
    if arm == "anonymized":
        reformatted.extend(tokens[previous:])
    return row | {"tokens": reformatted, "candidate_spans": [shifted[tuple(span)] for span in row["candidate_spans"]]}


def rendered(row, arm):
    changed = erase_candidate_identity(row, arm)
    prompt, alignment = repair.edit_prompt(changed, "role_phrase")
    before, delimiter, after = prompt.partition("\nSentence: ")
    relation_header = f"\nRelation: {row['relation_label']}. {row['relation_gloss']}\n"
    _, endmark, after = after.rpartition(relation_header)
    require(bool(delimiter and endmark), "Unexpected prompt layout")
    require("Which marked mention is the subject of this relation?" not in after and
            "Which marked mention is the object of this relation?" not in after, "Explicit role wording missing")
    return changed, prompt, alignment, (before, endmark + after)


def check_surface_leak(row, spans):
    tokens = row["tokens"]
    for a, b in spans:
        name = [normalize(t) for t in tokens[a:b]]
        for start in range(len(tokens) - len(name) + 1):
            # Ignore intervals touching either masked candidate span.
            if any(start < y and x < start + len(name) for x, y in spans):
                continue
            require([normalize(t) for t in tokens[start:start+len(name)]] != name,
                    "Exact normalized marked name repeats outside the masks")


def tokenizer_from_pins(model):
    import importlib.metadata
    from transformers import AutoTokenizer

    receipt = model.parent / "verified-assets.json"
    require(native.digest(receipt) == native.digest(MODEL_ROOT / "verified-assets.json"),
            "Tokenizer asset receipt differs")
    assets = native.load(receipt)["assets"]
    for name in ("config.json", "tokenizer_config.json", "special_tokens_map.json",
                 "tokenizer.json", "chat_template.jinja"):
        require(native.digest(model / name) == assets[name]["sha256"], "A CPU tokenizer asset differs")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    require(bool(tokenizer.chat_template), "Pinned chat template unavailable")
    return tokenizer, {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers", "jinja2")}


def prompt_streams(panel, tokenizer, reader=None):
    ids_for_arm = [tokenizer.encode(label, add_special_tokens=False) for label in ("A", "B")]
    require(all(len(item) == 1 for item in ids_for_arm) and ids_for_arm[0] != ids_for_arm[1],
            "A/B tokenizer label eligibility fails")
    digests = {arm: {kind: sha256() for kind in ("user", "chat", "tokens")} for arm in ARMS}
    lengths = {arm: [] for arm in ARMS}
    batch_maxima = {arm: [] for arm in ARMS}
    tokenized = {}
    for family, pairs in panel.items():
        tokenized[family] = []
        for pair in pairs:
            record = []
            for group in pair["groups"]:
                spans = quartet_geometry(group)
                check_surface_leak(group[0], spans)
                cells = {arm: [] for arm in ARMS}
                for row in group:
                    reference = rendered(row, "literal")
                    for arm in ARMS:
                        changed, prompt, alignment, skeleton = reference if arm == "literal" else rendered(row, arm)
                        require(alignment == reference[2] and skeleton == reference[3],
                                "Role, relation, layout, or other fixed prompt text changed")
                        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False, return_dict=False)
                        ids = tokenizer.encode(chat, add_special_tokens=False)
                        for label, key in zip(("A", "B"), ids_for_arm, strict=True):
                            require(tokenizer.encode(chat + label, add_special_tokens=False) == ids + key,
                                    "Prompt-specific A/B append eligibility failed")
                        if reader is not None:
                            exact_ids, exact_alignment = reader.view(changed, "role_phrase")
                            require(exact_ids == ids and exact_alignment == alignment, "Frozen reader token replay differs")
                        for kind, payload in (("user", prompt), ("chat", chat), ("tokens", ids)):
                            digests[arm][kind].update(ordered_bytes([row["id"], alignment, payload]))
                        lengths[arm].append(len(ids))
                        cells[arm].append((row["id"], alignment, ids))
                for arm in ARMS:
                    batch_maxima[arm].append(max(len(ids) for _, _, ids in cells[arm]))
                record.append(cells)
            tokenized[family].append(record)

    def span(data):
        return {"minimum": min(data), "maximum": max(data), "mean": mean(data)}

    summary = {arm: {"views": len(lengths[arm]), "b4_batches": len(batch_maxima[arm]),
                     "prompt_token_lengths": span(lengths[arm]), "batch_max_token_lengths": span(batch_maxima[arm]),
                     **{f"{kind}_stream_sha256": digest.hexdigest() for kind, digest in digests[arm].items()}}
               for arm in ARMS}
    return tokenized, summary


def selection(args, plan):
    paths = source_paths(args.source, plan)
    excluded, exclude_counts = previous_pairs(plan)
    panel, available = {}, {}
    for family, (labels, reader) in paths.items():
        by_pair = {}
        for pair, src, row in join_index(labels):
            if pair not in excluded:
                by_pair.setdefault(pair, {}).setdefault(src, []).append(row)
        available[family] = len(by_pair)
        selected = sorted(by_pair, key=lambda p: (sha256(f"{plan['selection_salt']}|{p}".encode()).digest(), p))
        selected = selected[:plan["pairs_per_family"]]
        require(len(selected) == plan["pairs_per_family"] and excluded.isdisjoint(selected), "Insufficient fresh pairs")
        wanted = {row for pair in selected for group in by_pair[pair].values() for row in group}
        cases = {row["id"]: row for row in native.rows(reader) if row["id"] in wanted}
        require(len(cases) == len(selected) * 8 == len(wanted), "Reader join failed")
        panel[family] = []
        for pair in selected:
            groups = [[cases[key] for key in ids] for _, ids in sorted(by_pair[pair].items())]
            require(len(groups) == 2, "Expected two opposing source records")
            panel[family].append({"pair": pair, "groups": groups})
    tokenizer, versions = tokenizer_from_pins(args.model)
    _, prompts = prompt_streams(panel, tokenizer)
    args.work.mkdir(mode=0o700)
    blind = args.work / "blind.json"
    native.write(blind, panel)
    checks = {"execution_lock_sha256": native.digest(EXECUTION_LOCK),
              "source_manifest_sha256": plan["source_manifest_sha256"],
              "prior_selection_counts": exclude_counts, "distinct_excluded_pairs": len(excluded),
              "available_disjoint_pairs": available, "selected_pairs": {f: len(p) for f, p in panel.items()},
              "blind_sha256": native.digest(blind), "prompt_streams": prompts, "cpu_tokenizer_versions": versions,
              "graded_gold_loaded": False, "model_inference": False}
    native.write(args.work / "input-seal.json", checks)
    print(json.dumps(checks, sort_keys=True))


def check_input(work):
    seal = native.load(work / "input-seal.json")
    blind = work / "blind.json"
    require(seal["execution_lock_sha256"] == native.digest(EXECUTION_LOCK) and
            seal["blind_sha256"] == native.digest(blind), "Blind input seal differs")
    return native.load(blind), seal


def score(args):
    panel, seal = check_input(args.work)
    require(not (args.work / "private-scores.json").exists() and not (args.work / "score-seal.json").exists(),
            "Choose a pristine score stage")
    scorer = replicate.Larger(args.model)
    canary = native.load(MODEL_ROOT / "new-canary.json")
    require(canary["compound_gate_passes"] and scorer.runtime == canary["runtime"],
            "Frozen capability gate or runtime differs")
    prepared, observed = prompt_streams(panel, scorer.tokenizer, reader=scorer)
    require(observed == seal["prompt_streams"], "CPU and frozen-reader prompt streams differ")
    token_seal = args.work / "token-replay-seal.json"
    native.write(token_seal, {"input_seal_sha256": native.digest(args.work / "input-seal.json"),
                             "prompt_streams": observed, "runtime": scorer.runtime})
    raw = {}
    for family, pairs in prepared.items():
        raw[family] = []
        for pair in pairs:
            records = []
            for group in pair:
                offset = len(raw[family]) % len(ARMS)
                arms = {}
                for arm in ARMS[offset:] + ARMS[:offset]:
                    ready = group[arm]
                    logits = scorer.score([ids for _, _, ids in ready], "full-batch")
                    require(logits.shape == (4, 2) and np.isfinite(logits).all(), "Invalid frozen-reader scores")
                    arms[arm] = {"rows": [{"id": row, "aligned_sign": align, "a_minus_b": float(a - b)}
                                          for (row, align, _), (a, b) in zip(ready, logits, strict=True)]}
                records.append(arms)
            raw[family].append(records)
        print("Complete family", family, len(pairs), flush=True)
    private = args.work / "private-scores.json"
    native.write(private, raw)
    native.write(args.work / "score-seal.json", {"private_scores_sha256": native.digest(private),
                 "token_replay_seal_sha256": native.digest(token_seal), "gold_loaded": False})


def grade(args, plan):
    panel, seal = check_input(args.work)
    raw = args.work / "private-scores.json"
    score_seal = native.load(args.work / "score-seal.json")
    token_seal = args.work / "token-replay-seal.json"
    require(score_seal["private_scores_sha256"] == native.digest(raw) and
            score_seal["token_replay_seal_sha256"] == native.digest(token_seal) and not score_seal["gold_loaded"],
            "Private score commitment differs before opening labels")
    require(native.load(token_seal)["input_seal_sha256"] == native.digest(args.work / "input-seal.json") and
            native.load(token_seal)["prompt_streams"] == seal["prompt_streams"], "Score token binding differs")
    paths = source_paths(args.source, plan)
    predictions = native.load(raw)
    require(list(predictions) == list(panel), "Unexpected family set or order")
    metrics, correct = {}, {arm: [] for arm in ARMS}
    for family, pairs in panel.items():
        wanted = {view["id"] for pair in pairs for group in pair["groups"] for view in group}
        labels = {row["id"]: row for row in native.rows(paths[family][0]) if row["id"] in wanted}
        require(set(labels) == wanted, "Wanted labels missing")
        targets = []
        arm_scores = {arm: [] for arm in ARMS}
        for pair, outcomes in zip(pairs, predictions[family], strict=True):
            pair_targets = []
            for group, scores in zip(pair["groups"], outcomes, strict=True):
                expected = [row["id"] for row in group]
                truth, = {int(labels[key]["head_first"]) * 2 - 1 for key in expected}
                require(all(labels[key]["pair_id"] == pair["pair"] for key in expected), "Pair label binding differs")
                pair_targets.append(truth)
                for arm in ARMS:
                    result = scores[arm]
                    require([row["id"] for row in result["rows"]] == expected and
                            all(row["aligned_sign"] * truth == 1 - 2 * labels[row["id"]]["gold_slot"]
                                for row in result["rows"]), "Score-to-gold orientation differs")
                    arm_scores[arm].append(result)
            require(sorted(pair_targets) == [-1, 1], "Source directions are not an opposite pair")
            targets.extend(pair_targets)
        metrics[family] = {}
        for arm in ARMS:
            row = repair.cells(arm_scores[arm], targets)
            correct[arm].append(row.pop("pooled_flags"))
            metrics[family][arm] = row
    n, families = plan["pairs_per_family"], len(plan["families"])
    rng = np.random.default_rng(37812619)
    samples = rng.integers(0, n, size=(8192, families, n))

    def contrast(first, second):
        difference = np.asarray(correct[first], dtype=int) - np.asarray(correct[second], dtype=int)
        boot = np.take_along_axis(difference[None, :, :], samples, axis=-1).mean((1, 2))
        return {"difference": float(difference.mean()), "conditional_95pct": np.quantile(boot, [0.025, 0.975]).tolist()}

    primary, secondary = contrast("literal", "identity_only"), contrast("anonymized", "literal")
    literal = float(np.mean(correct["literal"]))
    healthy = literal >= .40
    aggregate = {"score_seal_sha256": native.digest(args.work / "score-seal.json"), "family_metrics": metrics,
                 "prompt_streams": seal["prompt_streams"], "literal_capability_floor_met": healthy,
                 "macro_pooled_pair_em": {arm: float(np.mean(values)) for arm, values in correct.items()},
                 "literal_minus_identity_only": primary, "anonymized_minus_literal": secondary,
                 "registered_context_use_gate": healthy and primary["difference"] >= .10 and
                    primary["conditional_95pct"][0] > 0,
                 "registered_anonymized_retention_gate": healthy and secondary["conditional_95pct"][0] >= -.10,
                 "registered_marked_name_dependence_gate": healthy and secondary["difference"] <= -.10 and
                    secondary["conditional_95pct"][1] < 0}
    native.write(args.output, aggregate)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for phase, fields in {"select": ("source", "model", "work"), "score": ("model", "work"),
                          "grade": ("source", "work", "output")}.items():
        child = phases.add_parser(phase)
        for field in fields:
            child.add_argument(f"--{field}", required=True, type=Path)
    args = parser.parse_args()
    plan = verify_software()
    if args.phase == "select":
        selection(args, plan)
    elif args.phase == "score":
        score(args)
    else:
        grade(args, plan)


if __name__ == "__main__":
    main()
