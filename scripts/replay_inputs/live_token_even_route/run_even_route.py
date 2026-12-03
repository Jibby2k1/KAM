"""Aggregate the native final HotpotQA shortlist under matched SiLU edits."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
import os
from pathlib import Path

from even_intervention import EvenIntervention
from route_observation import ObserveNativeRead, final_route_statistics
from run_even_development import AGES, ARCHIVE_SHA256, ARM, LAYER, MODES, SEEDS, admitted_weights, stable_words


SCHEMA = "kam-live-token-even-route-v1"
COHORTS = ("all", "linked", "unlinked")


def groups_for(data):
    pairs = defaultdict(list)
    for row in data:
        pairs[row["id"]].append(row)
    for rows in pairs.values():
        if (len(rows) != 2 or {row["expected"] for row in rows} != {0, 1}
                or rows[0]["cohort"] != rows[1]["cohort"] or rows[0]["cohort"] not in COHORTS[1:]):
            raise ValueError("the frozen HotpotQA source must have both complete presentation orders")
    if len(pairs) != 192:
        raise ValueError("the frozen panel must preserve all 192 paired questions")
    return pairs


def reference_document(path, seed, manifest_hash):
    if path.stat().st_mode & 0o077:
        raise ValueError("the prior even intervention reference must be owner-only")
    reference = json.loads(path.read_text())
    if (reference.get("study") != "kam-live-token-even-development-v1" or reference.get("seed") != seed
            or reference.get("arm") != ARM or reference.get("layer") != LAYER
            or reference.get("input_manifest_sha256") != manifest_hash or not reference.get("stock_words_exact")):
        raise ValueError("the prior intervention tape differs from this seed, panel or site")
    return reference


def guaranteed_ratios(totals):
    result = {name: int(value) if (name.endswith(("_rows", "_keys", "_slots", "_coordinates"))
                                   or name in ("rows", "opposite_edits_rows_disagree", "opposite_edits_selected_slot_disagreement"))
              else value for name, value in totals.items()}
    result["stock_gap_mean"] = totals["stock_gap_sum"] / totals["contestable_rows"]
    for mode in ("odd", "amplify"):
        lengths = {"changed_fraction": ("changed_rows", "contestable_rows"),
                   "replaced_slot_fraction": ("replaced_slots", "selected_slots"),
                   "gap_stable_fraction": ("gap_stable_rows", "contestable_rows"),
                   "directional_gap_stable_fraction": ("directional_gap_stable_rows", "contestable_rows")}
        for label, (numerator, denominator) in lengths.items():
            result[f"{mode}_{label}"] = totals[f"{mode}_{numerator}"] / totals[denominator]
        result[f"{mode}_score_rms"] = math.sqrt(totals[f"{mode}_raw_delta_sq"] / totals["valid_keys"])
        result[f"{mode}_centered_score_rms"] = math.sqrt(totals[f"{mode}_centered_delta_sq"] / totals["valid_keys"])
        result[f"{mode}_query_rms"] = math.sqrt(totals[f"{mode}_query_delta_sq"] / totals["query_coordinates"])
        result[f"{mode}_mean_score_oscillation"] = totals[f"{mode}_oscillation_sum"] / totals["rows"]
    for coordinate, left, right, inner in (
        ("query", "odd_query_delta_sq", "amplify_query_delta_sq", "query_odd_amplify_inner"),
        ("centered_score", "odd_centered_delta_sq", "amplify_centered_delta_sq", "centered_odd_amplify_inner"),
    ):
        denom = math.sqrt(totals[left] * totals[right])
        result[f"{coordinate}_amplify_cosine_to_even"] = -totals[inner] / denom if denom else None
    return result


class Aggregate:
    def __init__(self):
        self.by_cohort = {name: defaultdict(Counter) for name in COHORTS}
        self.margins = {name: {mode: {} for mode in MODES} for name in COHORTS}

    def record(self, row, stats, margins):
        import torch

        keys = tuple(stats)
        by_head = torch.stack([stats[key].double().squeeze(0) for key in keys]).T.tolist()
        if not all(math.isfinite(value) for head in by_head for value in head):
            raise ValueError("nonfinite score, shortlist or query aggregate")
        question, slot = row["id"], row["expected"]
        for cohort in ("all", row["cohort"]):
            group = self.by_cohort[cohort]
            for index, values in enumerate(by_head):
                group[str(index)].update(dict(zip(keys, values, strict=True)))
                group["all"].update(dict(zip(keys, values, strict=True)))
            for mode, margin in margins.items():
                oriented = self.margins[cohort][mode].setdefault(question, {})
                if slot in oriented:
                    raise ValueError("same presentation scored twice")
                oriented[slot] = (2 * slot - 1) * margin

    def summary(self, pairs):
        result = {}
        for cohort, group in self.by_cohort.items():
            source_questions = sum(cohort in ("all", rows[0]["cohort"]) for rows in pairs.values())
            reader = {}
            for mode, margins in self.margins[cohort].items():
                if len(margins) != source_questions or any(set(row) != {0, 1} for row in margins.values()):
                    raise ValueError("incomplete paired margin aggregate")
                reader[mode] = {
                    "oriented_margin_mean": math.fsum(x for pair in margins.values() for x in pair.values()) / (2 * source_questions),
                    "strict_both_order_count": sum(min(row.values()) > 0 for row in margins.values()),
                }
            ratio = {head: guaranteed_ratios(totals) for head, totals in group.items()}
            result[cohort] = {"questions": source_questions, "presentations": 2 * source_questions,
                              "heads": ratio, "reader": reader}
        return result


def score_age(model, tokenizer, stack, adapter, data, prior, phase_reference=None):
    import torch

    from eval_kam_pretrained import next_logits, pad

    letters = [tokenizer.encode(value, add_special_tokens=False) for value in ("A", "B")]
    if any(len(letter) != 1 for letter in letters) or letters[0] == letters[1] or model.lm_head.bias is not None:
        raise ValueError("the frozen answer alphabet or token projection changed")
    projection = model.lm_head.weight.index_select(0, torch.tensor([value[0] for value in letters], device="cuda"))
    observer = ObserveNativeRead(adapter)
    interventions = {mode: EvenIntervention(adapter, mode, audit=False) for mode in MODES}
    groups = groups_for(data)
    total = Aggregate()
    refs = {mode: iter(phase_reference["modes"][mode]["scores"]["retrieval"]) for mode in MODES} if phase_reference else {}
    for row, archived in zip(data, prior["retrieval"], strict=True):
        inputs, mask = pad([row["ids"]], tokenizer.pad_token_id)
        modes, margins = {}, {}
        for mode, experiment in interventions.items():
            with observer.installed(), experiment.installed():
                logits, _ = next_logits(model, stack, inputs, mask, projection=projection)
            if observer.calls != 1 or experiment.calls != 1:
                raise ValueError("the selected adapter did not execute each native route and query edit exactly once")
            modes[mode] = observer.last
            a, b = logits[0].tolist()
            margins[mode] = b - a
            observed = {"id": row["id"], "expected": row["expected"], "cohort": row["cohort"],
                        "margin": margins[mode], "correct": b != a and int(b > a) == row["expected"]}
            if mode == "stock" and stable_words(observed) != stable_words(archived):
                raise ValueError("native route observer changed the archived stock score words")
            if refs and stable_words(observed) != stable_words(next(refs[mode])):
                raise ValueError("native route observer changed a registered intervention's score words")
        total.record(row, final_route_statistics(**modes), margins)
    if any(next(iterator, None) is not None for iterator in refs.values()):
        raise ValueError("the prior phase reference contains additional presentations")
    return total.summary(groups)


def run(args):
    import torch

    from kam_adapter_preservation import digest, layers_for, load_registered_model, model_identity
    from kam_live_token_factorial import GPU, LiveTokenStack, fingerprint
    from prepare_kam_live_transfer import PROTOCOL

    if args.stage.stat().st_mode & 0o777 != 0o700:
        raise ValueError("the route diagnostic staging directory must be owner-only")
    destination = args.stage / f"even-route-{args.seed}.safe.json"
    if destination.exists() or destination.is_symlink():
        raise ValueError("this seed already has an aggregate receipt")
    if digest(args.archive) != ARCHIVE_SHA256:
        raise ValueError("the archived fit and score record differs from its commitment")
    with gzip.open(args.archive, "rt") as handle:
        archive = json.load(handle)
    if torch.cuda.get_device_name() != GPU:
        raise ValueError("the comparison requires the original HPG RTX PRO 6000")

    source = archive[f"eval-{args.seed}-{ARM}"]
    manifest_path, data_path = args.work / "input-manifest.json", args.work / "inputs.json"
    manifest_hash = digest(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    model_id, revision, _ = model_identity(args.root)
    if (manifest["protocol"] != PROTOCOL or source["input_manifest_sha256"] != manifest_hash
            or manifest["inputs_sha256"] != digest(data_path)
            or (manifest["model"], manifest["revision"]) != (model_id, revision)):
        raise ValueError("the score and inputs differ from the frozen natural HotpotQA panel")
    phases = reference_document(args.even_reference, args.seed, manifest_hash) if args.even_reference else None
    data = json.loads(data_path.read_text())["retrieval"]
    groups_for(data)

    model, tokenizer = load_registered_model(args.root)
    stack = LiveTokenStack(model, args.seed, ARM)
    adapter = stack.modules[layers_for(model).index(LAYER)]
    results = {}
    try:
        with torch.inference_mode():
            for age in AGES:
                state, prior = admitted_weights(args.work, archive, args.seed, age, "cuda")
                stack.modules.load_state_dict(state, strict=True)
                phase = phases["ages"][str(age)] if phases else None
                if phase and phase["adapter_sha256"] != prior["adapter_sha256"]:
                    raise ValueError("the prior phase reference used a different trained checkpoint")
                initial = fingerprint(stack.modules.state_dict())
                aggregate = score_age(model, tokenizer, stack, adapter, data, prior, phase)
                if fingerprint(stack.modules.state_dict()) != initial:
                    raise ValueError("the route diagnostic altered checkpoint parameters")
                results[str(age)] = {"adapter_sha256": prior["adapter_sha256"], "results": aggregate}
                print(f"aggregated frozen HotpotQA native routes at checkpoint {age}", flush=True)
    finally:
        stack.reset()
        stack.close()

    with destination.open("x") as handle:
        json.dump({
            "study": SCHEMA, "arm": ARM, "model": model_id, "revision": revision, "seed": args.seed,
            "layer": LAYER, "observed_site": "last query only", "edited_rows": "all queries at this adapter",
            "ages": results, "stock_words_exact": True, "same_native_key_and_value_words": True,
            "actual_native_topk_and_routed_words_exact": True,
            "score_gap_bounds": "FP64 outward rounding over the represented native FP32 score words",
            "source_archive_sha256": ARCHIVE_SHA256, "input_manifest_sha256": manifest_hash,
            "prior_even_reference_sha256": digest(args.even_reference) if phases else None,
            "native_precision": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                                 "gpu": GPU, "score_dtype": "float32",
                                 "float32_matmul_precision": torch.get_float32_matmul_precision(),
                                 "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)},
            "job": os.environ.get("SLURM_JOB_ID"),
        }, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "stage", "archive"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--even-reference", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
