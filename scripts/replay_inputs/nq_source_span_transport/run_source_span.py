"""Run frozen native Natural Questions source-bank transport with exact embedding control."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import torch

import native_contract as native
import review_stock as old
from run_upstream_stock import HIDDEN, SITE_INDEX, admit_wire, answer_likelihood
from span_exchange import CUTS, HOSTS, SETS, SourcePositions, SpanExchange, require, same_words


PROTOCOL = "56ed4673639fee17599b5f32fd38ee341977f3e6c6c88a9f8bdf53cfa66d39ae"
ORIGINAL_REVIEW = "272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a"
ORIGINAL_WIRE = "76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d"
RANGE_STUDY = "kam-nq-source-span-transport-development-ranges-v1"
RANGE_RECEIPT = "kam-nq-source-span-transport-development-range-receipt-v1"
STUDY = "kam-nq-source-span-transport-worker-v1"
TAPE = "kam-nq-source-span-transport-scores-v1"
ARM, AGE = "top4-silu", 256
ARTICLES = 52
WIDTH_BANDS = {"2k-4k": 26, "4k-8k": 26}
ORDER = tuple((cut, host, group) for cut in CUTS for host in HOSTS for group in SETS)


@dataclass(frozen=True)
class Case:
    row: dict
    positions: SourcePositions

    @property
    def width(self):
        return self.row["prompt_width"] + len(self.row["target"]) - 1


def exact_keys(value, keys):
    return type(value) is dict and set(value) == set(keys)


def matches(value, expected):
    return type(value) is dict and all(key in value and old.same_tree(value[key], item) for key, item in expected.items())


def interval(raw, before):
    require(type(raw) is list and len(raw) == 2 and all(type(word) is int for word in raw)
            and 0 <= raw[0] < raw[1] <= before, "an owner range has an invalid pre-question interval")
    return range(*raw)


def decode_ranges(payload, rows, ancestry):
    require(exact_keys(payload, (*ancestry, "study", "rows"))
            and matches(payload, {**ancestry, "study": RANGE_STUDY})
            and type(payload["rows"]) is list and len(payload["rows"]) == len(rows),
            "owner range capsule ancestry or article count differs")
    cases, pair_count, witness_count = [], 0, 0
    for entry, row in zip(payload["rows"], rows, strict=True):
        require(exact_keys(entry, ("id", "prompt_width", "receiver", "edit_ranges"))
                and matches(entry, {key: row[key] for key in ("id", "prompt_width", "receiver")})
                and type(entry["edit_ranges"]) is list and bool(entry["edit_ranges"]),
                "range capsule differs from the admitted wire order or geometry")
        witness, control, occupied = [], [], set()
        intact = row["views"]["intact"]
        reconstructed = {host: intact.copy() for host in HOSTS}
        for triple in entry["edit_ranges"]:
            require(exact_keys(triple, ("removed", "sham", "donor")), "the source splice triple differs")
            removed, sham, donor = (interval(triple[key], row["receiver"]) for key in ("removed", "sham", "donor"))
            require(len(removed) == len(sham) == len(donor)
                    and min(removed.start, sham.start, donor.start) >= len(native.HEADER),
                    "the original source splice changed width or touched the chat prefix")
            for indices in (removed, sham, donor):
                require(not occupied.intersection(indices), "original source or donor intervals overlap")
                occupied.update(indices)
            inserted = intact[donor.start:donor.stop]
            for name, indices in (("removed", removed), ("sham", sham)):
                require(intact[indices.start:indices.stop] != inserted, "an archived edit has no token change")
                reconstructed[name][indices.start:indices.stop] = inserted
            witness.extend(removed)
            control.extend(sham)
        positions = SourcePositions(tuple(sorted(witness)), tuple(sorted(control)), row["receiver"])
        require(all(row["views"][host] == reconstructed[host] for host in HOSTS),
                "native host tokens differ from their owner-recorded source/donor replay")
        cases.append(Case(row, positions))
        pair_count += len(entry["edit_ranges"])
        witness_count += len(positions.witness)
    return cases, pair_count, witness_count


def width_band(width):
    return "2k-4k" if width <= 4096 else "4k-8k"


def admit_ranges(capsule, receipt, wire, range_sha):
    rows = admit_wire(wire, old.PROTOCOL_SHA256)
    require(len(rows) == ARTICLES, "the fixed source-span article roster differs")
    ancestry = {
        "protocol_sha256": PROTOCOL, "wire_sha256": ORIGINAL_WIRE,
        "archive_manifest_sha256": wire["pins"]["manifest_sha256"],
        "archive_fixture_sha256": wire["pins"]["fixture_sha256"],
    }
    require(all(old.pin(value) for value in ancestry.values()), "invalid sealed source range ancestry")
    cases, pair_count, witness_count = decode_ranges(capsule, rows, ancestry)
    bands = dict(Counter(width_band(row["prompt_width"]) for row in rows))
    expected = {
        "study": RANGE_RECEIPT, **ancestry, "range_capsule_sha256": range_sha,
        "articles": ARTICLES, "articles_by_width": WIDTH_BANDS, "span_pairs_total": pair_count,
        "witness_tokens_total": witness_count, "mean_witness_tokens": witness_count / ARTICLES,
        "development_only": True, "native_forward_run": False,
    }
    require(bands == WIDTH_BANDS and exact_keys(receipt, expected) and matches(receipt, expected),
            "source round-trip or fixed range audit totals differ")
    return cases


def prior_stock(stage, prior, lineage, authority, cases, seed, job):
    fits = prior["fit_receipts"]
    require(exact_keys(fits, tuple(map(str, native.SEEDS))), "the original review lacks its three fixed fits")
    jobs = set()
    for archived_seed in native.SEEDS:
        fit = fits[str(archived_seed)]
        require(exact_keys(fit, ("job_id", "canary_job_id", "execution_sha256", "canary_sha256",
                                "native_rows_sha256", "checkpoints_sha256"))
                and all(old.job_id(fit[key]) for key in ("job_id", "canary_job_id")),
                "the original stock fit commitment differs")
        expected = {arm: {str(age): authority["fits"][str(archived_seed)][arm]["checkpoints"][str(age)]
                          for age in old.gate.AGES} for arm in old.gate.ARMS}
        require(old.same_tree(fit["checkpoints_sha256"], expected)
                and all(old.pin(fit[key]) for key in ("execution_sha256", "canary_sha256", "native_rows_sha256")),
                "the old stock checkpoint or reference pin differs")
        for phase, hash_key, job_key, count in (("stock", "execution_sha256", "job_id", len(cases)),
                                               ("canary", "canary_sha256", "canary_job_id", 2)):
            folder = stage / f"{phase}-{archived_seed}"
            native.owner_dir(folder)
            receipt = native.read_json(folder / "execution.safe.json", fit[hash_key], private=True)
            old.check_receipt(receipt, lineage, seed=archived_seed, phase=phase, articles=count, checkpoints=expected)
            require(receipt["job_id"] == fit[job_key] and receipt["job_id"] not in jobs and receipt["job_id"] != job,
                    "the original stock or canary scheduler identity differs")
            jobs.add(receipt["job_id"])
            if phase == "stock":
                require(matches(receipt, {"canary_sha256": fit["canary_sha256"],
                                          "native_row_capture_sha256": fit["native_rows_sha256"]}),
                        "the archived stock tape differs from its verified execution")
    target = fits[str(seed)]
    raw = native.signed(stage / f"stock-{seed}" / "native-rows.private.pt", target["native_rows_sha256"], private=True)
    decoded = old.decode_fit(torch.load(BytesIO(raw), map_location="cpu", weights_only=True), [case.row for case in cases])
    summaries = [{host: dict(zip(old.METRICS, decoded[ARM, AGE, index][host].scores, strict=True))
                  for host in HOSTS} for index in range(len(cases))]
    return summaries, target


def read_stage(args, job):
    require(old.job_id(job), "source-span replay needs a registered scheduler job")
    for directory in (args.stage, args.output_root, args.wire.parent, args.stock_review.parent,
                      args.range_capsule.parent, args.range_receipt.parent):
        native.owner_dir(directory)
    native.signed(args.protocol, PROTOCOL, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    wire = native.read_json(args.wire, ORIGINAL_WIRE, private=True)
    capsule = native.read_json(args.range_capsule, args.range_capsule_sha256, private=True)
    receipt = native.read_json(args.range_receipt, args.range_receipt_sha256, private=True)
    cases = admit_ranges(capsule, receipt, wire, args.range_capsule_sha256)
    stock_lineage = {"protocol_sha256": old.PROTOCOL_SHA256, "source_manifest_sha256": args.source_manifest_sha256,
                     "wire_sha256": ORIGINAL_WIRE, "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
                     "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256}
    prior = native.read_json(args.stock_review, ORIGINAL_REVIEW, private=True)
    require(matches(prior, {**stock_lineage, "study": old.STUDY, "source_articles": ARTICLES,
                            "edit_continuations_run": False, "development_only": True})
            and prior["native_stock_score"]["passed"] is True, "original NQ development stock gate did not pass")
    authority = native.fit_authority(args.fit_authority)
    stock, fit = prior_stock(args.stage, prior, stock_lineage, authority, cases, args.seed, job)
    identity = {
        **stock_lineage, "study": STUDY, "phase": args.phase, "job_id": job, "seed": args.seed,
        "arm": ARM, "age": AGE, "protocol_sha256": PROTOCOL, "stock_protocol_sha256": old.PROTOCOL_SHA256,
        "stock_review_sha256": ORIGINAL_REVIEW, "stock_execution_sha256": fit["execution_sha256"],
        "stock_native_rows_sha256": fit["native_rows_sha256"],
        "stock_canaries_sha256": {name: ref["canary_sha256"] for name, ref in prior["fit_receipts"].items()},
        "range_capsule_sha256": args.range_capsule_sha256, "range_receipt_sha256": args.range_receipt_sha256,
        "archive_manifest_sha256": capsule["archive_manifest_sha256"],
        "archive_fixture_sha256": capsule["archive_fixture_sha256"],
        "checkpoint_sha256": fit["checkpoints_sha256"][ARM][str(AGE)], "native_precision": native.REFERENCE_PRECISION,
        "source_articles": ARTICLES, "canary_sha256": args.canary_sha256,
    }
    if args.phase == "span":
        location = args.output_root / f"span-canary-{args.seed}"
        native.owner_dir(location)
        canary = native.read_json(location / "execution.safe.json", args.canary_sha256, private=True)
        expected = {key: value for key, value in identity.items() if key not in ("job_id", "phase", "canary_sha256")}
        require(old.job_id(canary.get("job_id")) and canary["job_id"] != job
                and old.same_tree(canary, seal_receipt({**expected, "phase": "canary", "canary_sha256": None,
                                                        "job_id": canary["job_id"]}, extremes(cases), len(cases), None)),
                "scored run lacks the independent exact native min/max canary")
    return cases, stock, identity, authority


def extremes(cases):
    widths = [case.width for case in cases]
    minimum, maximum = min(widths), max(widths)
    require(minimum < maximum, "shortest and longest native canary shape must differ")
    return widths.index(minimum), widths.index(maximum)


def native_case(model, stack, mixed, case, ordinal, prior, *, canary, device="cuda", hidden=HIDDEN):
    row, width = case.row, case.width
    exchange = SpanExchange(model.model.embed_tokens, stack.modules[SITE_INDEX], case.positions, hidden)

    def score(host, target=None):
        return answer_likelihood(model, stack, row["views"][host], row["target"] if target is None else target,
                                 mixed, device=device)

    def passive(host, *, target=None, keep=True):
        turns = width if target is None else row["prompt_width"] + len(target) - 1
        with exchange.installed(turns, keep_embedding=keep):
            value = score(host, target)
        return value, exchange.banks

    def splice(cut, host, group, recipient, donor):
        with exchange.installed(width, cut=cut, group=group, host=recipient, donor=donor):
            value = score(host)
        return value, exchange.audit

    stocks, banks = {}, {}
    for host in HOSTS:
        stocks[host], banks[host] = passive(host)
        require(old.same_tree(stocks[host].summaries(), prior[host]),
                "native passive score differs from the sealed original stock")
        if canary:
            plain = score(host)
            require(same_words(plain.words, stocks[host].words), "unhooked and passive native score words differ")
            for cut in CUTS:
                self_swap, geometry = splice(cut, host, "union", banks[host][cut], banks[host][cut])
                require(same_words(plain.words, self_swap.words)
                        and geometry["frobenius"] == 0. and geometry["changed_rows"] == 0,
                        "self source-bank splice altered native score or bank words")
            future = row["target"]
            if len(future) == 1:
                future = future + [future[0]]
            alternative = [(1 if token == 0 else 0) for token in future[:-1]] + future[-1:]
            _, future_a = passive(host, target=future, keep=False)
            _, future_b = passive(host, target=alternative, keep=False)
            require(all(future_a[cut].layout == future_b[cut].layout
                        and same_words(future_a[cut].rows, future_b[cut].rows) for cut in CUTS),
                    "same-width future answer perturbation altered a source bank")
    results = {cut: {host: {} for host in HOSTS} for cut in CUTS}
    offset = ordinal % len(ORDER)
    for cut, host, group in ORDER[offset:] + ORDER[:offset]:
        opposite = HOSTS[1 - HOSTS.index(host)]
        value, geometry = splice(cut, host, group, banks[host][cut], banks[opposite][cut])
        if cut == "embedding" and group == "union":
            require(same_words(stocks[opposite].words, value.words),
                    "embedding union did not exactly reconstruct the opposite full answer likelihood words")
        results[cut][host][group] = {"score": value.summaries(), "geometry": geometry}
    return {"id": row["id"], "stock": {host: stocks[host].summaries() for host in HOSTS}, "cuts": results}


def seal_receipt(identity, selected, total, score_tape_sha256):
    canary = identity["phase"] == "canary"
    require((score_tape_sha256 is None) == canary and
            ((canary and len(selected) == 2) or (not canary and list(selected) == list(range(total)))),
            "sealed output is inconsistent with phase")
    return {
        **identity, "cases_evaluated": len(selected), "prediction_mode": "fixed_teacher_forced_gold",
        "active_cut_count_per_forward": 1, "archive_stock_summaries_exact": True,
        "embedding_union_full_words_exact": True, "embedding_union_likelihood_checks": len(HOSTS) * len(selected),
        "source_replacement_words_exact": True, "unrelated_rows_and_layout_exact": True,
        "passive_and_self_words_exact_on_canary": True, "future_answer_source_words_exact_on_canary": True,
        "physical_eligibility_filter_used": False, "tokens_or_activations_exported": False,
        "score_tape_sha256": score_tape_sha256,
    }


def publish(destination, identity, selected, total, records):
    require(not os.path.lexists(destination), "source-span results already exist for this fit")
    scratch = Path(mkdtemp(prefix=".nq-source-span-", dir=destination.parent))
    try:
        digest = None
        if records is not None:
            require(len(records) == len(selected), "score tape lost an admitted article")
            tape = scratch / "span-scores.private.json"
            metadata = {key: identity[key] for key in ("seed", "arm", "age", "protocol_sha256", "wire_sha256",
                        "stock_review_sha256", "range_capsule_sha256", "range_receipt_sha256")}
            native.write_once(tape, {**metadata, "study": TAPE, "rows": records})
            with tape.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        native.write_once(scratch / "execution.safe.json", seal_receipt(identity, selected, total, digest))
        os.rename(scratch, destination)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    with (destination / "execution.safe.json").open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), destination.name)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cases, stock, identity, authority = read_stage(args, os.environ.get("SLURM_JOB_ID", ""))
    canary = args.phase == "canary"
    destination = args.output_root / f"{'span-canary' if canary else 'span'}-{args.seed}"
    require(not os.path.lexists(destination), "source-span results already exist for this fit")
    from run_native_forward import approved_imports, native_precision, read_reference_fits

    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "the exact archived RTX PRO 6000 precision is required")
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import admit_weights, verify_registered_model

    fits = read_reference_fits(args.work, authority, args.seed)
    train_identity = fits.fits[ARM]["identity"]
    require(verify_registered_model(args.root, [fit["identity"] for fit in fits.fits.values()]) == (
        native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]), "native model identity differs")
    banks, pins = admit_weights(args.work, fits, args.seed)
    require(pins[ARM][str(AGE)] == identity["checkpoint_sha256"], "native checkpoint differs from original stock")
    model, _ = load_registered_model(args.root)
    require(tuple(layers_for(model)) == native.LAYERS and native.LAYERS[SITE_INDEX] == 15 and not model.training,
            "native adapter placement or model mode differs")
    stack = LiveTokenStack(model, args.seed, ARM)
    stack.modules.eval()
    try:
        require(fingerprint(stack.modules.state_dict()) == train_identity["initial_sha256"], "initial adapter atlas differs")
        weights, state_pin = banks[ARM, AGE]
        stack.modules.load_state_dict(weights, strict=True)
        require(fingerprint(stack.modules.state_dict()) == state_pin, "native checkpoint words differ")
        selected = extremes(cases) if canary else range(len(cases))
        records = [native_case(model, stack, mixed_precision, cases[index], index, stock[index], canary=canary)
                   for index in selected]
    finally:
        stack.close()
    require(native_precision() == native.REFERENCE_PRECISION, "native precision changed mid-run")
    publish(destination, identity, selected, len(cases), None if canary else records)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("stage", "output-root", "root", "work", "protocol", "wire", "stock-review", "fit-authority",
                 "range-capsule", "range-receipt"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-manifest-sha256", "range-capsule-sha256", "range-receipt-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--seed", type=int, choices=native.SEEDS, required=True)
    cli.add_argument("--phase", choices=("canary", "span"), required=True)
    cli.add_argument("--canary-sha256")
    args = cli.parse_args()
    require((args.canary_sha256 is None) == (args.phase == "canary"), "scored replay needs its separately sealed native canary")
    run(args)


if __name__ == "__main__":
    main()
