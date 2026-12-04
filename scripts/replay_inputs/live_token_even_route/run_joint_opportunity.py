"""Count paired HotpotQA restoration opportunities without forwarding candidate writes."""

import argparse
from collections import Counter
from contextlib import nullcontext
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from even_intervention import EvenIntervention, same_words
from fixed_support_read import MassStatus, RoutedRead, restore_group_mass
from native_write_observation import ObserveNativeWrite, anchored_crossover
from reduce_weight_observation import check_receipt
import run_weight_observation as reference


STUDY = "kam-hotpot-joint-opportunity-v1"
PROTOCOL_SHA256 = "b77f8f24ea0847debb9ce61882ed12d4b0f40aafb6fa4139b345b66e0867c56e"
AGE = 256
ARM = "top4-silu"
COHORTS = ("linked", "unlinked")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def roster(data):
    """Build a join key from archive order without emitting IDs or answer orientation."""
    groups = {}
    for ordinal, row in enumerate(data):
        identifier, cohort, order = (row[name] for name in ("id", "cohort", "expected"))
        if (type(identifier) is not str or not identifier or cohort not in COHORTS
                or type(order) is not int or order not in (0, 1)):
            raise ValueError("invalid identity or mirror in the frozen roster")
        group = groups.setdefault(identifier, {"group": len(groups), "cohort": cohort, "ordinals": [], "orders": set()})
        if group["cohort"] != cohort or order in group["orders"]:
            raise ValueError("a source family lost its fixed cohort or mirrored order")
        group["ordinals"].append(ordinal)
        group["orders"].add(order)
    records = []
    for group in groups.values():
        if group.pop("orders") != {0, 1}:
            raise ValueError("a source family does not have both frozen mirrors")
        records.append(group)
    return records


def aggregate_bits(families, bits):
    ordinals = [ordinal for family in families for ordinal in family["ordinals"]]
    if (len(ordinals) != len(set(ordinals)) or set(ordinals) != set(bits)
            or any(type(value) is not bool for value in bits.values())):
        raise ValueError("opportunity bits do not exactly match the frozen paired presentations")
    template = {"questions": 0, "presentations": 0, "eligible_presentations": 0, "eligible_both_mirrors": 0}
    summary = {cohort: template.copy() for cohort in ("all", *COHORTS)}
    records = []
    for row in families:
        flags = [bits[ordinal] for ordinal in row["ordinals"]]
        records.append(row | {"eligible": flags})
        for cohort in ("all", row["cohort"]):
            counts = summary[cohort]
            counts["questions"] += 1
            counts["presentations"] += len(flags)
            counts["eligible_presentations"] += sum(flags)
            counts["eligible_both_mirrors"] += all(flags)
    return records, summary


def positive_groups(weights, inside, outside):
    weights = weights.double()
    return (weights.masked_fill(~inside, 0.).sum(-1) > 0.) & (weights.masked_fill(~outside, 0.).sum(-1) > 0.)


def opportunity_on_anchors(stock, odd, crossed, gold_positions):
    """Compare final-row candidate residuals on the stock full-shape template."""
    p, q = stock.route, odd.route
    if (p.allowed.shape[:2] != (1, reference.HEADS) or not p.allowed.all()
            or not (p.selected.sum(-1) == 4).all() or not (q.selected.sum(-1) == 4).all()):
        raise ValueError("opportunity replay needs four legal keys in every unpadded final-query head")
    if (tuple(gold_positions) != tuple(sorted(set(gold_positions)))
            or any(type(index) is not int or not 0 <= index < p.allowed.shape[-1] for index in gold_positions)):
        raise ValueError("author evidence mask escaped the frozen legal bank")
    gold = torch.zeros_like(p.allowed)
    gold[..., list(gold_positions)] = True
    inside, outside = p.selected & gold, p.selected & ~gold

    # Apply only the odd weights at stable heads. Stock is the template for
    # all earlier rows, for the value bank, and for each moving final head.
    stable = crossed.stable.unsqueeze(-1)
    baseline_weights = torch.where(stable, crossed.odd.weights, crossed.stock.weights)
    baseline_values = stock.value_read(baseline_weights, p.values)
    expected = torch.where(stable, odd.final_value, stock.final_value)
    if not same_words(baseline_values, expected):
        raise ValueError("the local baseline changed native stable-odd or moving-stock head values")
    baseline = RoutedRead(baseline_weights, baseline_values)

    supported = (crossed.stable & inside.any(-1) & outside.any(-1)
                 & positive_groups(crossed.stock.weights, inside, outside)
                 & positive_groups(baseline.weights, inside, outside))
    restoration = restore_group_mass(crossed.stock, baseline, p.selected, gold & supported.unsqueeze(-1),
                                     p.values, value_read=stock.value_read)
    inactive = ~supported
    if (not same_words(restoration.read.weights[inactive], baseline.weights[inactive])
            or not same_words(restoration.read.value[inactive], baseline.value[inactive])):
        raise ValueError("restoration changed weights or reads at an unchanged head")

    # These projections are offline replays from the stock template. They
    # preserve the full native GEMM shape and never call the model forward.
    baseline_projection = stock.project(baseline.value)
    repaired_projection = stock.project(restoration.read.value)
    changed = not same_words(baseline_projection.residual, repaired_projection.residual)
    applied = bool((restoration.status == MassStatus.APPLIED).any())
    if changed and not applied:
        raise ValueError("the projected residual changed without a represented probability edit")
    return bool(supported.any()) and changed


def eligible(stock, odd, gold_positions):
    return opportunity_on_anchors(stock, odd, anchored_crossover(stock, odd).read, gold_positions)


def confidential_capture(observer, intervention, infer, row, old_signed_score):
    with intervention.installed() if intervention else nullcontext():
        plain = infer()
    if intervention and intervention.calls != 1:
        raise ValueError("the registered unobserved odd query did not run once")
    reference.score_reference(plain, row, old_signed_score)
    with observer.installed(), intervention.installed() if intervention else nullcontext():
        observed = infer()
    if (observer.calls != 1 or (intervention and intervention.calls != 1)
            or not same_words(plain, observed)):
        raise ValueError("the observation hook changed confidential native replay words")
    return observer.last


def measure(model, stack, tokenizer, adapter, projection, data, tags, ordinals, prior, phase, *, canary):
    from eval_kam_pretrained import next_logits, pad

    if phase["adapter_sha256"] != prior["adapter_sha256"]:
        raise ValueError("the independently signed odd tape is from a different checkpoint")
    before = reference.closed_scores(prior["retrieval"], data)
    phase_stock = reference.closed_scores(phase["modes"]["stock"]["scores"]["retrieval"], data)
    after = reference.closed_scores(phase["modes"]["odd"]["scores"]["retrieval"], data)
    if reference.stable_words(before) != reference.stable_words(phase_stock):
        raise ValueError("the independent stock tape does not match the archived fit")
    observer = ObserveNativeWrite(adapter)
    intervention = EvenIntervention(adapter, "odd", audit=False)
    bits = {}
    for ordinal in ordinals:
        row = data[ordinal]
        inputs, mask = pad([row["ids"]], tokenizer.pad_token_id)

        def infer():
            return next_logits(model, stack, inputs, mask, projection=projection)[0]

        stock = confidential_capture(observer, None, infer, row, before[ordinal])
        odd = confidential_capture(observer, intervention, infer, row, after[ordinal])
        bit = eligible(stock, odd, tags[ordinal]["gold"])
        if not canary:
            bits[ordinal] = bit
    return bits


def publish(stage, common, records=None, cohorts=None):
    seed = common["seed"]
    if records is None:
        safe = stage / f"joint-opportunity-canary-{seed}.safe.json"
        reference.atomic_report(safe, common | {"phase": "fidelity_canary", "tested_presentations": 2,
                                                "distinct_widths_checked": True})
        return
    private = stage / f"joint-opportunity-{seed}.private.json"
    safe = stage / f"joint-opportunity-{seed}.safe.json"
    tape = common | {"phase": "admission_bits", "records": records}
    reference.atomic_report(private, tape)
    try:
        stamp = sha256(encoded(tape) + b"\n").hexdigest()
        reference.atomic_report(safe, common | {"phase": "aggregate_opportunity", "private_tape_sha256": stamp,
                                                "cohorts": cohorts})
    except BaseException:
        private.unlink()
        raise


def run(args):
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity
    from kam_live_token_factorial import GPU, LiveTokenStack, fingerprint

    reference.owner_dir(args.stage)
    filenames = (f"joint-opportunity-canary-{args.seed}.safe.json",) if args.canary else (
        f"joint-opportunity-{args.seed}.private.json", f"joint-opportunity-{args.seed}.safe.json",
    )
    if any(path.exists() or path.is_symlink() for path in (args.stage / name for name in filenames)):
        raise ValueError("this fit already has an opportunity output")
    if args.protocol_sha256 != PROTOCOL_SHA256:
        raise ValueError("the protocol is outside the authorized opportunity freeze")
    reference.signed_payload(args.protocol, PROTOCOL_SHA256)
    archive = json.loads(gzip.decompress(reference.signed_payload(args.archive, reference.ARCHIVE_SHA256)))
    manifest = json.loads(reference.signed_payload(args.work / "input-manifest.json", reference.FROZEN.input_manifest))
    identity = model_identity(args.root)[:2]
    if (manifest["protocol"] != "kam-live-token-transfer-v1" or manifest["inputs_sha256"] != reference.FROZEN.inputs
            or manifest["tokenizer_sha256"] != reference.FROZEN.tokenizer or (manifest["model"], manifest["revision"]) != identity):
        raise ValueError("the archive input manifest does not match the registered native panel or model")
    data = json.loads(reference.signed_payload(args.work / "inputs.json", reference.FROZEN.inputs))["retrieval"]
    families = roster(data)
    if Counter(family["cohort"] for family in families) != {"linked": 96, "unlinked": 96}:
        raise ValueError("the frozen cohort allocation or paired denominator changed")
    tags, tag_pin = reference.source_masks(args.tags, reference.SOURCE_TAG_SHA256, args.replay_tags,
                                          reference.SOURCE_TAG_SHA256, data)
    if tag_pin != reference.SOURCE_MASK_SHA256:
        raise ValueError("the source mask differs from the independently reproduced exact tag bundles")

    observation = json.loads(reference.signed_payload(args.weight_reference, args.weight_reference_sha256))
    admitted = check_receipt(observation, args.seed, canary=False)[ARM][str(AGE)]
    if (observation["prior_even_reference_sha256"] != args.even_reference_sha256
            or (observation["model"], observation["revision"]) != identity):
        raise ValueError("the stock weight receipt does not bind this model and independent odd reference")
    phases = reference.admitted_reference(args.even_reference, args.even_reference_sha256, args.seed)
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != GPU:
        raise ValueError("the registered original HPG RTX PRO 6000 is required")
    precision = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": GPU,
                 "float32_matmul_precision": torch.get_float32_matmul_precision(),
                 "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)}
    if precision != observation["native_precision"]:
        raise ValueError("the opportunity worker does not match the verified native precision")
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not job.isdigit():
        raise ValueError("a native scheduler job ID is required for the receipt")
    reference.signed_payload(args.root / "model" / "tokenizer.json", reference.FROZEN.tokenizer)
    reference.signed_payload(args.root / "model" / "tokenizer_config.json", reference.FROZEN.tokenizer_config)
    model, tokenizer = load_registered_model(args.root)
    alphabet = [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    if alphabet != [[32], [33]] or model.lm_head.bias is not None:
        raise ValueError("the frozen two-word projection changed")
    projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))
    state, prior = reference.admitted_weights(args.work, archive, identity, args.seed, ARM, AGE)
    if prior["adapter_sha256"] != admitted["adapter_sha256"]:
        raise ValueError("the opportunity checkpoint differs from the verified full geometry replay")

    ordinals = reference.axis_canary(data)[0] if args.canary else range(len(data))
    stack = LiveTokenStack(model, args.seed, ARM)
    try:
        stack.modules.load_state_dict(state, strict=True)
        checkpoint = fingerprint(stack.modules.state_dict())
        adapter = stack.modules[layers_for(model).index(reference.LAYER)]
        bits = measure(model, stack, tokenizer, adapter, projection, data, tags, ordinals, prior, phases[str(AGE)],
                       canary=args.canary)
        if fingerprint(stack.modules.state_dict()) != checkpoint:
            raise ValueError("local opportunity replays altered the frozen checkpoint")
    finally:
        stack.reset()
        stack.close()

    common = {
        "study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "seed": args.seed, "native_job": job,
        "arm": ARM, "age": AGE, "layer": reference.LAYER, "observed_site": "final_query",
        "source_questions": len(families), "source_presentations": len(data),
        "source_archive_sha256": reference.ARCHIVE_SHA256, "input_manifest_sha256": reference.FROZEN.input_manifest,
        "inputs_sha256": reference.FROZEN.inputs, "source_tag_sha256": reference.SOURCE_TAG_SHA256,
        "source_mask_sha256": tag_pin, "prior_even_reference_sha256": args.even_reference_sha256,
        "weight_reference_sha256": args.weight_reference_sha256, "adapter_sha256": prior["adapter_sha256"],
        "family_roster_sha256": sha256(encoded(families)).hexdigest(), "native_precision": precision,
        "stock_and_odd_replay_words_exact": True, "native_local_read_and_residual_anchors_exact": True,
        "stable_odd_moving_stock_head_words_exact": True, "unchanged_head_and_earlier_row_words_exact": True,
        "candidate_forwarded_downstream": False, "new_answer_effects_scored": False, "raw_answer_outputs_exported": False,
    }
    if args.canary:
        publish(args.stage, common)
    else:
        publish(args.stage, common, *aggregate_bits(families, bits))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "stage", "archive", "tags", "replay-tags", "even-reference", "weight-reference", "protocol"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("even-reference-sha256", "weight-reference-sha256", "protocol-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--seed", type=int, choices=reference.SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
