"""Replay the frozen HotpotQA attention read and report only paired aggregates."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import stat
from statistics import fmean
from tempfile import NamedTemporaryFile

import torch

from even_intervention import EvenIntervention, same_words
from fixed_support_read import MassStatus, restore_group_mass
from native_write_observation import ObserveNativeWrite, anchored_crossover
from qualify_evidence_token_masks import (
    FROZEN, MASK_FILE, SAFE_FILE, STUDY as MASK_STUDY, open_regular, owner_dir, token_sha256,
)
from run_even_development import ARCHIVE_SHA256, LAYER, SEEDS, stable_words
from run_even_route import groups_for


STUDY = "kam-hotpot-weight-observation-v1"
PROTOCOL_SHA256 = "213fe04d7a7839011c44627eb84b772c5f3a60578d3e93197ad3b7f1b0a98c9f"
AGES = (64, 128, 192, 256)
ENDPOINTS = (64, 256)
ARMS = ("top4-linear", "top4-silu")
ROLES = ("earlier", "gold")
HEADS = 4

SOURCE_TAG_SHA256 = "522894055a1028137fe90322b6cf310d2d07dd31411edc4e054dd64dd39c9f0f"
SOURCE_MASK_SHA256 = "b61f8e19e06ac87d76df635786b818ad435df9fa6aba326b30102dff358c28cf"


def signed_payload(path, commitment, *, private=False):
    with open_regular(path) as handle:
        info = os.fstat(handle.fileno())
        if private and (stat.S_IMODE(info.st_mode) & 0o077 or info.st_uid != os.geteuid()):
            raise ValueError("private input is not owned and owner-only")
        payload = handle.read()
    if sha256(payload).hexdigest() != commitment:
        raise ValueError("an input failed its SHA256 commitment")
    return payload


def source_masks(bundle, safe_pin, replay_bundle, replay_pin, data, *, pins=FROZEN):
    if (bundle.samefile(replay_bundle) or safe_pin != replay_pin
            or any((bundle / filename).samefile(replay_bundle / filename) for filename in (SAFE_FILE, MASK_FILE))):
        raise ValueError("two distinct source census bundles must have the same safe commitment")
    safe = json.loads(signed_payload(bundle / SAFE_FILE, safe_pin))
    other = json.loads(signed_payload(replay_bundle / SAFE_FILE, replay_pin))
    expected_source = vars(pins) | {"publisher": list(pins.publisher)}
    if (safe != other or safe.get("study") != MASK_STUDY or safe.get("source_sha256") != expected_source
            or safe.get("presentations") != len(data) or safe.get("questions") * 2 != len(data)
            or safe.get("exact_publisher_passages_and_both_token_orders") is not True):
        raise ValueError("source census receipts do not authenticate the original paired inputs")
    commitment = safe["mask_sha256"]
    records = json.loads(signed_payload(bundle / MASK_FILE, commitment, private=True))
    # Authenticate owner-only custody for the independently produced second copy too.
    signed_payload(replay_bundle / MASK_FILE, commitment, private=True)
    if set(records) != {"study", "records"} or records["study"] != MASK_STUDY or len(records["records"]) != len(data):
        raise ValueError("wrong source mask tape shape")
    result = []
    for i, (mask, row) in enumerate(zip(records["records"], data, strict=True)):
        tokens = row["ids"]
        if (set(mask) != {"ordinal", "token_count", "token_sha256", *ROLES}
                or type(mask["ordinal"]) is not int or mask["ordinal"] != i
                or type(mask["token_count"]) is not int or mask["token_count"] != len(tokens)
                or mask["token_sha256"] != token_sha256(tokens)):
            raise ValueError("private source mask does not bind the exact input ordinal and tape")
        for role in ROLES:
            indices = mask[role]
            if (type(indices) is not list or any(type(index) is not int or not 0 <= index < len(tokens) for index in indices)
                    or indices != sorted(set(indices))):
                raise ValueError("invalid sparse publisher token positions")
        if set(mask["earlier"]) & set(mask["gold"]):
            raise ValueError("the two publisher evidence masks intersect")
        result.append({role: tuple(mask[role]) for role in ROLES})
    return result, commitment


def admitted_weights(work, archive, model, seed, arm, age):
    tag = f"{seed}-{arm}"
    scored, train = (archive[f"{prefix}-{tag}"] for prefix in ("eval", "train"))
    prior = scored["checkpoints"][str(age)]
    history, = [entry for entry in train["history"] if entry["step"] == age]
    commitment = prior["adapter_sha256"]
    if (history["adapter_sha256"] != commitment
            or (scored["model"], scored["revision"], scored["seed"], scored["arm"]) != (*model, seed, arm)
            or scored["input_manifest_sha256"] != FROZEN.input_manifest):
        raise ValueError("evaluated checkpoint differs from the registered fit and source input")
    contents = signed_payload(work / f"adapter-{tag}-{age}.pt", commitment)
    checkpoint = torch.load(BytesIO(contents), map_location="cuda", weights_only=True)
    identity = json.dumps(checkpoint["identity"], sort_keys=True, allow_nan=False)
    if (identity != json.dumps(train["identity"], sort_keys=True, allow_nan=False)
            or checkpoint["step"] != age
            or (train["identity"]["model"], train["identity"]["revision"],
                train["identity"]["seed"], train["identity"]["arm"]) != (*model, seed, arm)):
        raise ValueError("frozen checkpoint metadata does not match the original fit")
    return checkpoint["adapter"], prior


def closed_scores(reference, data):
    for row, expected in zip(data, reference, strict=True):
        margin = expected["margin"]
        if (any(row[key] != expected[key] for key in ("id", "cohort", "expected"))
                or type(margin) is not float or not math.isfinite(margin)
                or expected["correct"] is not (margin != 0 and int(margin > 0) == row["expected"])):
            raise ValueError("archived score tape does not have the exact fixed input roster")
    return reference


def score_reference(logits, row, reference):
    if logits.shape != (1, 2) or not torch.isfinite(logits).all():
        raise ValueError("nonfinite or wrong-shape native answer scores")
    a, b = logits[0].tolist()
    margin = b - a
    result = {key: row[key] for key in ("id", "cohort", "expected")}
    result.update(margin=margin, correct=margin != 0 and int(margin > 0) == row["expected"])
    if reference is not None and stable_words(result) != stable_words(reference):
        raise ValueError("a native margin differs from the original signed score reference")


def norm(tensor):
    return torch.linalg.vector_norm(tensor.double(), dim=-1)


def changed_projection(old, new, prefix):
    return {f"{prefix}_{level}_delta_norm": norm(getattr(new, level).double() - getattr(old, level).double())
            for level in ("out_input", "up", "issued", "residual")}


def require_telescope(stock, edited, edit_on_stock, stock_on_edit):
    start, stop, fixed, membership = (item.double() for item in (stock, edited, edit_on_stock, stock_on_edit))
    total = stop - start
    if not all(torch.allclose(total, (middle - start) + (stop - middle), rtol=1e-12, atol=1e-15)
               for middle in (fixed, membership)):
        raise ValueError("the fixed-support and membership displacements did not telescope")


def support_tie(route):
    low = route.scores.masked_fill(~route.selected, torch.inf).amin(-1)
    high = route.scores.masked_fill(~(route.allowed & ~route.selected), -torch.inf).amax(-1)
    return (route.allowed.sum(-1) > route.selected.sum(-1)) & (low == high)


def mass_on(weights, group):
    return weights.double().masked_fill(~group, 0.).sum(-1)


def python_metrics(metrics, width):
    if any(tensor.shape != (1, width) for tensor in metrics.values()):
        raise ValueError("an observation did not retain the exact final receiver/head shape")
    matrix = torch.stack([tensor[0].double() for tensor in metrics.values()], dim=-1)
    if not torch.isfinite(matrix).all():
        raise ValueError("nonfinite local observation")
    return [dict(zip(metrics, values, strict=True)) for values in matrix.tolist()]


def observe_pair(stock, edited, masks):
    native = anchored_crossover(stock, edited)
    crossed = native.read
    p, q = stock.route, edited.route
    if (p.allowed.shape[:2] != (1, HEADS) or not p.allowed.all()
            or not (p.selected.sum(-1) == 4).all() or not (q.selected.sum(-1) == 4).all()):
        raise ValueError("native replay needs a complete unpadded final-query bank and four legal selected words")
    require_telescope(*(lane.value for lane in (crossed.stock, crossed.odd, crossed.odd_on_stock, crossed.stock_on_odd)))
    for level in ("out_input", "up", "issued", "residual"):
        full_stock, full_edit, fixed, membership = (getattr(lane, level) for lane in (
            native.stock, native.odd, native.odd_on_stock, native.stock_on_odd,
        ))
        require_telescope(full_stock, full_edit, fixed, membership)
        if crossed.stable.all() and (not same_words(full_stock, membership) or not same_words(full_edit, fixed)):
            raise ValueError("wholly stable support changed an issued write under a membership-only swap")
    head_stats = {
        "stable": crossed.stable, "stock_boundary_tied": support_tie(p), "edited_boundary_tied": support_tie(q),
        "stock_read_norm": norm(crossed.stock.value), "edited_read_norm": norm(crossed.odd.value),
        "read_delta_norm": norm(crossed.total), "weight_on_stock_read_delta_norm": norm(crossed.weight_on_stock),
        "membership_under_edited_read_delta_norm": norm(crossed.membership_under_odd),
        "membership_under_stock_read_delta_norm": norm(crossed.membership_under_stock),
        "weight_on_edited_read_delta_norm": norm(crossed.weight_on_odd),
    }
    row_stats = {
        "stable": crossed.stable.all(-1), "stock_issued_norm": norm(native.stock.issued),
        "edited_issued_norm": norm(native.odd.issued),
        **changed_projection(native.stock, native.odd, "total"),
        **changed_projection(native.stock, native.odd_on_stock, "weight_on_stock"),
        **changed_projection(native.odd_on_stock, native.odd, "membership_under_edited"),
        **changed_projection(native.stock, native.stock_on_odd, "membership_under_stock"),
        **changed_projection(native.stock_on_odd, native.odd, "weight_on_edited"),
    }
    for role in ROLES:
        group = torch.zeros_like(p.allowed)
        group[..., list(masks[role])] = True
        if (group & ~p.allowed).any():
            raise ValueError("source tag is unavailable under the native legal mask")
        reference = crossed.stock_on_odd
        restoration = restore_group_mass(reference, crossed.odd, q.selected, group, q.values,
                                         value_read=edited.value_read)
        repaired = edited.project(restoration.read.value)
        delta = mass_on(crossed.odd.weights, group) - mass_on(crossed.stock.weights, group)
        fixed_delta = mass_on(crossed.odd.weights, group) - mass_on(reference.weights, group)
        details = {
            "source_available": group.any(-1), "stock_available": (p.selected & group).any(-1),
            "edited_available": (q.selected & group).any(-1),
            "stock_mixed": (p.selected & group).any(-1) & (p.selected & ~group).any(-1),
            "edited_mixed": (q.selected & group).any(-1) & (q.selected & ~group).any(-1),
            "stock_mass": mass_on(crossed.stock.weights, group), "edited_mass": mass_on(crossed.odd.weights, group),
            "mass_shift": delta, "absolute_mass_shift": delta.abs(), "fixed_support_mass_shift": fixed_delta,
            "absolute_fixed_support_mass_shift": fixed_delta.abs(),
            "restoration_ideal_mass_delta": restoration.ideal_group_mass_delta,
            "restoration_issued_mass_delta": restoration.issued_group_mass - restoration.edited_group_mass,
            "restoration_ideal_read_delta_norm": norm(restoration.ideal_read_delta),
            "restoration_issued_read_delta_norm": norm(restoration.represented_read_delta),
            "restoration_read_roundoff_norm": norm(restoration.read_roundoff),
            **{"restoration_" + status.name.lower(): restoration.status == status for status in MassStatus},
        }
        head_stats.update({role + "_" + name: value for name, value in details.items()})
        local = changed_projection(native.odd, repaired, role + "_restoration")
        row_stats.update(local)
        for level in ("up", "issued", "residual"):
            name = f"{role}_restoration_{level}"
            row_stats[name + "_changed"] = local[name + "_delta_norm"] > 0
    return python_metrics(head_stats, HEADS), python_metrics(
        {key: value.unsqueeze(-1) for key, value in row_stats.items()}, 1,
    )[0]


def event_metric(name):
    return (name == "stable" or name.endswith(("_tied", "_available", "_mixed", "_changed"))
            or any(name.endswith("_restoration_" + status.name.lower()) for status in MassStatus))


def summarize_views(pairs, stable_only):
    # Conditional cells use only qualifying orders, then equally weight families.
    reported = [[row for row in values if not stable_only or row["stable"]] for values in pairs]
    n = sum(len(pair) for pair in reported)
    present = [pair for pair in reported if pair]
    if not present:
        return {"questions": 0, "presentations": 0, "counts": {}, "question_mean": {}}
    metrics = tuple(present[0][0])
    counts, means = {}, {}
    for name in metrics:
        mean = fmean(fmean(view[name] for view in pair) for pair in present)
        means[name] = mean
        if event_metric(name):
            counts[name] = sum(int(view[name]) for pair in present for view in pair)
    return {"questions": len(present), "presentations": n,
            "questions_with_both_orders": sum(len(pair) == 2 for pair in present),
            "counts": counts, "question_mean": means}


class Aggregate:
    def __init__(self):
        self.groups = defaultdict(dict)

    def observe(self, row, observation):
        group = self.groups[row["cohort"]].setdefault(row["id"], {})
        if row["expected"] in group:
            raise ValueError("a paired source option order was counted twice")
        group[row["expected"]] = observation

    def summary(self, expected_questions):
        pools = {cohort: list(self.groups[cohort].values()) for cohort in ("linked", "unlinked")}
        pools["all"] = pools["linked"] + pools["unlinked"]
        if (len(pools["all"]) != expected_questions
                or any(set(pair) != {0, 1} for pair in pools["all"])):
            raise ValueError("native weight observation did not preserve all complete source pairs")
        result = {}
        for cohort, pairs in pools.items():
            heads = [[[pair[slot][0][head] for slot in (0, 1)] for pair in pairs] for head in range(HEADS)]
            rows = [[pair[slot][1] for slot in (0, 1)] for pair in pairs]
            result[cohort] = {
                "questions": len(pairs), "presentations": 2 * len(pairs),
                "heads": {str(head): {"full": summarize_views(views, False), "stable": summarize_views(views, True)}
                          for head, views in enumerate(heads)},
                "issued_write_and_residual": {"full": summarize_views(rows, False), "all_heads_stable": summarize_views(rows, True)},
            }
        return result


def admitted_reference(path, pin, seed):
    reference = json.loads(signed_payload(path, pin, private=True))
    if (reference.get("study") != "kam-live-token-even-development-v1" or reference.get("seed") != seed
            or reference.get("arm") != "top4-silu" or reference.get("layer") != LAYER
            or reference.get("input_manifest_sha256") != FROZEN.input_manifest
            or reference.get("stock_words_exact") is not True
            or set(reference["ages"]) != set(map(str, ENDPOINTS))):
        raise ValueError("the independent even-removal tape does not match this fit, site or frozen source")
    return reference["ages"]


def score_age(model, stack, tokenizer, adapter, projection, data, masks, ordinals, prior, phase, arm, *, canary):
    from eval_kam_pretrained import next_logits, pad

    old_stock = closed_scores(prior["retrieval"], data)
    old_odd = None
    if phase is not None:
        if phase["adapter_sha256"] != prior["adapter_sha256"]:
            raise ValueError("the older observation used a different checkpoint")
        phase_stock = closed_scores(phase["modes"]["stock"]["scores"]["retrieval"], data)
        if stable_words(old_stock) != stable_words(phase_stock):
            raise ValueError("the independently archived stock phase differs from the original score tape")
        old_odd = closed_scores(phase["modes"]["odd"]["scores"]["retrieval"], data)

    observer = ObserveNativeWrite(adapter)
    odd = EvenIntervention(adapter, "odd", audit=False) if arm == "top4-silu" else None
    aggregate = Aggregate()
    for ordinal in ordinals:
        row = data[ordinal]
        inputs, legal = pad([row["ids"]], tokenizer.pad_token_id)

        def observe(intervention, source_score):
            with intervention.installed() if intervention else nullcontext():
                plain, _ = next_logits(model, stack, inputs, legal, projection=projection)
            if intervention and intervention.calls != 1:
                raise ValueError("exact unobserved odd query did not run once")
            score_reference(plain, row, source_score)
            with observer.installed(), intervention.installed() if intervention else nullcontext():
                observed, _ = next_logits(model, stack, inputs, legal, projection=projection)
            if (observer.calls != 1 or (intervention and intervention.calls != 1)
                    or not same_words(plain, observed)):
                raise ValueError("local observation perturbed model words or did not execute exactly once")
            return observer.last

        stock = observe(None, old_stock[ordinal])
        edited = observe(odd, old_odd[ordinal] if old_odd else None) if odd else stock
        result = observe_pair(stock, edited, masks[ordinal])
        if not canary:
            aggregate.observe(row, result)
    return aggregate.summary(len(data) // 2) if not canary else None


def axis_canary(data):
    lengths = [len(row["ids"]) for row in data]
    shortest = min(range(len(data)), key=lengths.__getitem__)
    longest = max(range(len(data)), key=lengths.__getitem__)
    if lengths[shortest] == lengths[longest]:
        raise ValueError("the technical canary needs two distinct native token widths")
    return (shortest, longest), (lengths[shortest], lengths[longest])


def atomic_report(destination, receipt):
    with NamedTemporaryFile(prefix=".weight-observation-", dir=destination.parent) as handle:
        handle.write(json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        handle.flush()
        os.link(handle.name, destination)


def run(args):
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity
    from kam_live_token_factorial import GPU, LiveTokenStack, fingerprint

    owner_dir(args.stage)
    suffix = "-canary" if args.canary else ""
    destination = args.stage / f"weight-observation{suffix}-{args.seed}.safe.json"
    if destination.exists() or destination.is_symlink():
        raise ValueError("this fit already has an aggregate observation receipt")
    if args.tags_sha256 != SOURCE_TAG_SHA256 or args.replay_tags_sha256 != SOURCE_TAG_SHA256:
        raise ValueError("both source tag bundles must be the prospectively authorized exact replay")
    signed_payload(Path(__file__).with_name("WEIGHT_OBSERVATION_PROTOCOL.md"), PROTOCOL_SHA256)
    archive = json.loads(gzip.decompress(signed_payload(args.archive, ARCHIVE_SHA256)))
    manifest = json.loads(signed_payload(args.work / "input-manifest.json", FROZEN.input_manifest))
    identity = model_identity(args.root)[:2]
    if (manifest["protocol"] != "kam-live-token-transfer-v1" or manifest["inputs_sha256"] != FROZEN.inputs
            or manifest["tokenizer_sha256"] != FROZEN.tokenizer or (manifest["model"], manifest["revision"]) != identity):
        raise ValueError("model and archive input manifest differ from the frozen native panel")
    data = json.loads(signed_payload(args.work / "inputs.json", FROZEN.inputs))["retrieval"]
    groups = groups_for(data)
    if Counter(pair[0]["cohort"] for pair in groups.values()) != {"linked": 96, "unlinked": 96}:
        raise ValueError("the exact paired cohort allocation changed")
    masks, mask_sha = source_masks(args.tags, args.tags_sha256, args.replay_tags, args.replay_tags_sha256, data)
    if mask_sha != SOURCE_MASK_SHA256:
        raise ValueError("the blinded source mask differs from the two successful source admissions")
    references = admitted_reference(args.even_reference, args.even_reference_sha256, args.seed)
    if torch.cuda.get_device_name() != GPU:
        raise ValueError("observation requires the original HPG RTX PRO 6000")
    signed_payload(args.root / "model" / "tokenizer.json", FROZEN.tokenizer)
    signed_payload(args.root / "model" / "tokenizer_config.json", FROZEN.tokenizer_config)
    model, tokenizer = load_registered_model(args.root)
    alphabet = [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    if alphabet != [[32], [33]] or model.lm_head.bias is not None:
        raise ValueError("the native Llama two-letter projection changed")
    projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))
    ages = ENDPOINTS if args.canary else AGES
    ordinals, widths = axis_canary(data) if args.canary else (range(len(data)), None)
    arms = {}
    for arm in ARMS:
        stack = LiveTokenStack(model, args.seed, arm)
        adapter = stack.modules[layers_for(model).index(LAYER)]
        arms[arm] = {}
        try:
            for age in ages:
                state, prior = admitted_weights(args.work, archive, identity, args.seed, arm, age)
                stack.modules.load_state_dict(state, strict=True)
                initial = fingerprint(stack.modules.state_dict())
                phase = references.get(str(age)) if arm == "top4-silu" else None
                results = score_age(model, stack, tokenizer, adapter, projection, data, masks, ordinals, prior, phase,
                                    arm, canary=args.canary)
                if fingerprint(stack.modules.state_dict()) != initial:
                    raise ValueError("local observations altered the frozen checkpoint")
                arm_receipt = {"adapter_sha256": prior["adapter_sha256"], "independent_odd_reference": phase is not None}
                if results is not None:
                    arm_receipt["cohorts"] = results
                arms[arm][str(age)] = arm_receipt
        finally:
            stack.reset()
            stack.close()

    receipt = {
        "study": STUDY, "phase": "fidelity_canary" if args.canary else "aggregate_observation",
        "seed": args.seed, "model": identity[0], "revision": identity[1], "layer": LAYER, "arms": arms,
        "endpoint_ages": ENDPOINTS, "source_questions": len(groups), "source_presentations": len(data),
        "observed_presentations_per_arm_age": len(ordinals),
        "source_archive_sha256": ARCHIVE_SHA256, "protocol_sha256": PROTOCOL_SHA256,
        "input_manifest_sha256": FROZEN.input_manifest, "source_tag_sha256": args.tags_sha256,
        "source_mask_sha256": mask_sha, "prior_even_reference_sha256": args.even_reference_sha256,
        "stock_archive_margin_words_exact": True, "stock_and_odd_observed_answer_words_exact": True,
        "native_probability_read_projection_residual_anchors_exact": True,
        "same_native_key_and_value_words": True, "stable_support_crosses_exact": True,
        "odd_comparison": {"top4-linear": "exact same stock tape", "top4-silu": "native all-query even removal"},
        "mass_restoration": "restore stock-score mass on the edited support, at the final query only",
        "pair_weighting": "average eligible mirrored orders per question then equally weight questions",
        "native_precision": {"torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": GPU,
                             "float32_matmul_precision": torch.get_float32_matmul_precision(),
                             "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)},
        "job": os.environ.get("SLURM_JOB_ID"),
    }
    if widths:
        receipt["canary_widths"] = widths
    atomic_report(destination, receipt)



def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "stage", "archive", "tags", "replay-tags", "even-reference"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("tags-sha256", "replay-tags-sha256"):
        parser.add_argument("--" + key, default=SOURCE_TAG_SHA256)
    parser.add_argument("--even-reference-sha256", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
