"""Reduce authenticated owner-only HotpotQA score tapes to paired development results."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

import numpy as np

from qualify_evidence_token_masks import FROZEN, encode, token_sha256


STUDY = "kam-hotpot-native-forward-geometry-development-result-v1"
WORKER = "kam-hotpot-native-forward-geometry-development-v1"
SPAN_STUDY = "kam-hotpot-forward-development-exact-spans-v1"
SPAN_CODE_SHA256 = "65a58138dba5b9066813350de18449f683ec7e2468c5a4391e35e647f97568e2"
PROTOCOL_SHA256 = "eff0aa484869c6f59974498b69b7c6fba3530508f8dc6d703ac401f07ca02eaf"
ARCHIVE_SHA256 = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
CANARY_SHA256 = "70f2b83ba7b9fafb0e770b9ab26c6bad58a76883804bc875c4436c707bf1d49a"
CANARY_JOB = "54115323"
AGES, LAYERS, SEEDS = (64, 128, 192, 256), (7, 15, 23, 31), (731201, 731211, 731221)
ARMS, STRATA = ("top4-linear", "top4-silu"), ("linked", "unlinked")
HEADS, TOP_K, MIN_TOKENS = 4, 4, 4
DRAW_COUNT, DRAW_SEED = 20_000, 901233
HEX = re.compile(r"[0-9a-f]{64}\Z")
JOB = re.compile(r"[1-9][0-9]*\Z")
GEOMETRY = ("gold_vs_foil_auc", "gold_vs_remaining_legal_auc", "gold_shortlist_hit_fraction",
            "gold_vs_foil_tie_fraction", "gold_vs_remaining_legal_tie_fraction")
BEHAVIOR = ("strict_both_order_accuracy", "gold_margin_logits")
SPAN_ROLES = ("gold", "foil")


class VerificationError(ValueError):
    """A static diagnostic safe for owner-facing logs."""


def require(test, detail):
    if not test:
        raise VerificationError(detail)


def safe_equal(want, got):
    return encode(want) == encode(got)


def owner_directory(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "an owner-only ordinary directory is required")


def signed(path, stamp, *, private=False):
    require(type(stamp) is str and HEX.fullmatch(stamp), "invalid independent input digest")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        require(stat.S_ISREG(info.st_mode), "an input must be an ordinary sealed file")
        if private:
            require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "a private input lost owner custody")
        data = file.read()
    require(sha256(data).hexdigest() == stamp, "input bytes do not match their independent commitment")
    return data


def roster(data, *, per_cohort=96):
    require(type(data) is list and len(data) == 4 * per_cohort, "wrong presentation population")
    pairs, cohorts = {}, {}
    for ordinal, row in enumerate(data):
        require(set(row) == {"id", "cohort", "expected", "ids"}, "unexpected archived input fields")
        identity, cohort, orientation, ids = (row[key] for key in ("id", "cohort", "expected", "ids"))
        require(type(identity) is str and identity and cohort in STRATA and type(orientation) is int and orientation in (0, 1)
                and type(ids) is list and TOP_K <= len(ids) < 32768
                and all(type(token) is int and token >= 0 for token in ids), "invalid frozen choice presentation")
        where = pairs.setdefault(identity, {})
        require(orientation not in where and cohorts.setdefault(identity, cohort) == cohort, "invalid order or stratum pairing")
        where[orientation] = ordinal
    require(all(set(row) == {0, 1} for row in pairs.values()) and Counter(cohorts.values()) == dict.fromkeys(STRATA, per_cohort),
            "original linked/unlinked paired family roster changed")
    return np.array([[pair[0], pair[1]] for pair in pairs.values()], dtype=np.int64), np.array(list(cohorts.values()))


def admit_masks(data, pairs, strata, document, summary):
    require(set(document) == {"study", "records"} and document["study"] == SPAN_STUDY
            and type(document["records"]) is list and len(document["records"]) == len(data), "wrong private span document")
    local = []
    for ordinal, (source, row) in enumerate(zip(data, document["records"], strict=True)):
        ids = source["ids"]
        require(set(row) == {"ordinal", "token_count", "token_sha256", *SPAN_ROLES}
                and type(row["ordinal"]) is int and row["ordinal"] == ordinal
                and type(row["token_count"]) is int and row["token_count"] == len(ids)
                and row["token_sha256"] == token_sha256(ids), "private span row failed ordinal or token identity")
        gold, foil = (row[role] for role in SPAN_ROLES)
        for indices in (gold, foil):
            require(type(indices) is list and all(type(index) is int and 0 <= index < len(ids) - 1 for index in indices)
                    and indices == sorted(set(indices)) and (not indices or len(indices) >= MIN_TOKENS), "invalid clean token span")
        require(bool(gold) == bool(foil) and set(gold).isdisjoint(foil), "a presentation lost one span or spans overlap")
        local.append((np.asarray(gold, dtype=np.int64), np.asarray(foil, dtype=np.int64)))
    admitted = np.array([bool(local[a][0].size) for a, _ in pairs])
    for (a, b), keep in zip(pairs, admitted, strict=True):
        require(keep == bool(local[b][0].size), "span admission changed between mirrors")
        for left, right in zip(local[a], local[b], strict=True):
            require([data[a]["ids"][i] for i in left] == [data[b]["ids"][i] for i in right], "masked mirror token words differ")
    scopes = {"all": np.ones(len(strata), dtype=bool), **{cohort: strata == cohort for cohort in STRATA}}
    require(set(summary) == set(scopes), "incomplete source span summary")
    for key, scope in scopes.items():
        note = summary[key]
        require(note["questions"] == np.count_nonzero(scope) and note["accepted_both_orders"] == np.count_nonzero(admitted & scope),
                "private masks disagree with public span coverage")
        chosen = pairs[admitted & scope].reshape(-1)
        for role_index, role in enumerate(SPAN_ROLES):
            require(note["by_role"][role].get("accepted_tokens_both_orders", 0) == sum(local[i][role_index].size for i in chosen),
                    "private span lengths disagree with the public coverage")
    return local, admitted


def read_span_replicas(bundle, replica, safe_pin, data, pairs, strata):
    for path in (bundle, replica):
        owner_directory(path)
    require(not bundle.samefile(replica), "independent span runs must use different owner roots")
    safe_name, private_name = "development-spans.safe.json", "development-spans.private.json"
    for name in (safe_name, private_name):
        require(not (bundle / name).samefile(replica / name), "the independent span runs must produce distinct files")
    first = signed(bundle / safe_name, safe_pin)
    require(first == signed(replica / safe_name, safe_pin), "independent span safe words differ")
    safe = json.loads(first)
    src = asdict(FROZEN) | {"publisher": list(FROZEN.publisher)}
    expected = {"study": SPAN_STUDY, "protocol_sha256": PROTOCOL_SHA256, "source_sha256": src,
                "span_code_sha256": SPAN_CODE_SHA256, "questions": len(pairs), "presentations": len(data),
                "min_clean_tokens_per_span_per_order": MIN_TOKENS, "exact_all_archived_prompt_words": True,
                "admitted_mirror_span_payloads_exact": True, "reused_development_only": True,
                "held_input_opened": False, "model_scored": False}
    require(all(safe_equal(safe.get(key), value) for key, value in expected.items()), "wrong exact development-span source or method")
    private = signed(bundle / private_name, safe["mask_sha256"], private=True)
    require(private == signed(replica / private_name, safe["mask_sha256"], private=True), "independent span mask words differ")
    return admit_masks(data, pairs, strata, json.loads(private), safe["by_cohort"]), safe["mask_sha256"]


def archived_checkpoint(archive, data, seed, arm, age):
    name = f"{seed}-{arm}"
    train, run = archive[f"train-{name}"], archive[f"eval-{name}"]
    identity = train["identity"], run
    require(all(row["seed"] == seed and row["arm"] == arm for row in identity)
            and run["input_manifest_sha256"] == FROZEN.input_manifest, "wrong archive fit or input source")
    history, = [item for item in train["history"] if item["step"] == age]
    checkpoint = run["checkpoints"][str(age)]
    stamp = checkpoint["adapter_sha256"]
    require(stamp == history["adapter_sha256"] and HEX.fullmatch(stamp), "archive checkpoint history disagrees")
    margins = []
    for source, old in zip(data, checkpoint["retrieval"], strict=True):
        value = old["margin"]
        require(all(source[key] == old[key] for key in ("id", "cohort", "expected"))
                and type(value) is float and np.isfinite(value)
                and old["correct"] is (value != 0 and int(value > 0) == source["expected"]), "archive outcome alignment differs")
        margins.append(value)
    return stamp, np.asarray(margins, dtype=np.float64)


def admit_report(worker, seed, job, widths, precision, manifest_pin, data, archive):
    fixed = {"study": WORKER, "job": job, "seed": seed, "matched_arms": list(ARMS), "ages": list(AGES),
             "layers": list(LAYERS), "head_count": HEADS, "questions": len(data) // 2, "presentations": len(data),
             "widths": [min(widths), max(widths)], "source_archive_sha256": ARCHIVE_SHA256, "inputs_sha256": FROZEN.inputs,
             "input_manifest_sha256": FROZEN.input_manifest, "canary_sha256": CANARY_SHA256,
             "source_manifest_sha256": manifest_pin, "development_protocol_sha256": PROTOCOL_SHA256,
             "native_precision": precision, "checkpoint_state_words_exact": True, "archive_margin_words_exact": True,
             "every_checkpoint_width_extremes_raw_option_words_exact": True,
             "held_input_opened": False, "owner_span_masks_opened": False, "raw_score_rows_exported": False}
    require(JOB.fullmatch(job) and set(worker) == set(fixed) | {"tapes"}
            and all(safe_equal(worker.get(key), value) for key, value in fixed.items()), "worker receipt failed frozen job or source admission")
    tapes = worker["tapes"]
    require(set(tapes) == set(ARMS) and all(set(ages) == set(map(str, AGES)) for ages in tapes.values()),
            "worker did not verify all archived matched states")
    admitted = {}
    for arm in ARMS:
        for age in AGES:
            row = tapes[arm][str(age)]
            stamp, margins = archived_checkpoint(archive, data, seed, arm, age)
            require(set(row) == {"adapter_sha256", "tape_sha256"} and row["adapter_sha256"] == stamp
                    and HEX.fullmatch(row["tape_sha256"]), "worker checkpoint or private array commitment differs")
            admitted[arm, age] = row["tape_sha256"], margins
    return admitted


def read_tape(path, stamp):
    # Reuse the exact authenticated file descriptor for array parsing.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "the native score tape lost owner custody")
        require(file_digest(handle, "sha256").hexdigest() == stamp, "native score tape differs from its sealed hash")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as arrays:
            require(set(arrays.files) == {"offsets", "scores", "top", "logits"} and len(arrays.files) == 4, "wrong native array keys")
            return {key: arrays[key] for key in arrays.files}


def validate_arrays(arrays, widths, prior):
    n = len(widths)
    offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    axes = {"offsets": ((n + 1,), np.int32), "scores": ((offsets[-1], len(LAYERS), HEADS), np.float32),
            "top": ((n, len(LAYERS), HEADS, TOP_K), np.int16), "logits": ((n, 2), np.float32)}
    require(set(arrays) == set(axes) and all(arrays[key].shape == shape and arrays[key].dtype == dtype
                                           for key, (shape, dtype) in axes.items()), "wrong native B1 array shape or dtype")
    require(np.array_equal(arrays["offsets"], offsets) and np.isfinite(arrays["scores"]).all()
            and np.isfinite(arrays["logits"]).all(), "packed legal widths or finite score words differ")
    raw = arrays["logits"].astype(np.float64)
    margins = raw[:, 1] - raw[:, 0]
    require(np.array_equal(margins.view(np.uint64), prior.view(np.uint64)), "full native margin words differ from the archived reader")
    return offsets, margins


def pair_rank(gold, other):
    """Return integer win and tie counts over represented words before normalization."""
    other = np.sort(other)
    wins = np.searchsorted(other, gold, side="left")
    ties = np.searchsorted(other, gold, side="right") - wins
    return int(wins.sum()), int(ties.sum()), len(gold) * len(other)


def geometry_view(score, top, mask):
    keys = score.shape[0]
    require(np.all(top >= 0) and np.all(top < keys) and np.all(np.diff(np.sort(top, axis=-1), axis=-1) > 0),
            "actual native top-four indices escaped the legal distinct key set")
    chosen = np.take_along_axis(score.transpose(1, 2, 0), top, axis=-1)
    maxima = np.partition(score, keys - TOP_K, axis=0)[-TOP_K:]
    require(np.array_equal(np.sort(chosen, axis=-1), np.sort(maxima.transpose(1, 2, 0), axis=-1)),
            "native shortlist does not reproduce the highest four represented scores")
    gold, foil = mask
    if not gold.size:
        return np.full(len(GEOMETRY), np.nan)
    remaining = np.ones(keys, dtype=bool)
    remaining[gold] = False
    flat = score.reshape(keys, -1)
    gold_vs_foil, gold_vs_remaining = (np.sum([pair_rank(g, f) for g, f in zip(flat[gold].T, flat[other].T, strict=True)], axis=0)
                                     for other in (foil, remaining))
    auc, ties = [], []
    for w, t, total in (gold_vs_foil, gold_vs_remaining):
        require(total > 0, "empty token rank comparison")
        auc.append((w + .5 * t) / total)
        ties.append(t / total)
    return np.array([*auc, np.isin(top, gold).any(axis=-1).mean(), *ties], dtype=np.float64)


def family_values(arrays, widths, prior, data, pairs, masks):
    offsets, raw_margins = validate_arrays(arrays, widths, prior)
    by_view = np.stack([geometry_view(arrays["scores"][a:b], top, mask) for a, b, top, mask in
                        zip(offsets[:-1], offsets[1:], arrays["top"], masks, strict=True)])
    signed = raw_margins * np.array([2 * row["expected"] - 1 for row in data])
    behavior = np.stack(((signed[pairs] > 0).all(axis=-1), signed[pairs].mean(axis=-1)), axis=-1)
    return {"geometry": by_view[pairs].mean(axis=1), "behavior": behavior}


def effect_arrays(values):
    early_linear, late_linear = (values[:, 0, AGES.index(age)] for age in (64, 256))
    early_silu, late_silu = (values[:, 1, AGES.index(age)] for age in (64, 256))
    return {"age_64_silu_minus_linear": early_silu - early_linear, "age_256_silu_minus_linear": late_silu - late_linear,
            "endpoint_interaction": (late_silu - early_silu) - (late_linear - early_linear)}


def draw_indices(strata, selected, seed, n_draws):
    rng = np.random.Generator(np.random.PCG64(seed))
    cells = {}
    for cohort in STRATA:
        members = np.flatnonzero(selected & (strata == cohort))
        cells[cohort] = rng.choice(members, size=(n_draws, len(members))) if len(members) else np.empty((n_draws, 0), dtype=int)
    return {"all": np.concatenate([cells[cohort] for cohort in STRATA], axis=1), **cells}


def stats(values, strata, selected, metrics, *, n_draws=DRAW_COUNT, seed=DRAW_SEED):
    require(values.shape == (len(SEEDS), len(ARMS), len(AGES), len(strata), len(metrics)), "wrong family metrics axis")
    require(np.isfinite(values[..., selected, :]).all(), "a retained family lacks a finite metric in a fixed fit")
    effects = effect_arrays(values)
    draws = draw_indices(strata, selected, seed, n_draws)
    scope = {"all": selected, **{cohort: selected & (strata == cohort) for cohort in STRATA}}
    result = {}
    for cohort, keep in scope.items():
        n = int(keep.sum())
        if n == 0:
            result[cohort] = {"families": 0, "trajectories": None, "contrasts": None}
            continue
        trajectories, contrasts = {}, {}
        for label, summary in ((str(fit), values[i]) for i, fit in enumerate(SEEDS)):
            trajectories[label] = {arm: {str(age): dict(zip(metrics, summary[a, t, keep].mean(axis=0).tolist(), strict=True))
                                         for t, age in enumerate(AGES)} for a, arm in enumerate(ARMS)}
        trajectories["paired_fits_mean"] = {arm: {str(age): dict(zip(metrics, values[:, a, t][:, keep].mean(axis=(0, 1)).tolist(), strict=True))
                                                     for t, age in enumerate(AGES)} for a, arm in enumerate(ARMS)}
        for contrast, individual in effects.items():
            stacked = np.concatenate((individual, individual.mean(axis=0, keepdims=True)), axis=0)
            means = stacked[:, keep].mean(axis=1)
            repeated = np.concatenate([stacked[:, batch].mean(axis=2) for batch in np.array_split(draws[cohort], 40)
                                       if len(batch)], axis=1)
            ci = np.quantile(repeated, (.025, .975), axis=1).transpose(1, 2, 0)
            contrasts[contrast] = {label: {name: {"mean": float(means[i, j]), "paired_family_95_interval": ci[i, j].tolist()}
                                           for j, name in enumerate(metrics)}
                                   for i, label in enumerate([*map(str, SEEDS), "paired_fits_mean"])}
        result[cohort] = {"families": n, "trajectories": trajectories, "contrasts": contrasts}
    return result


def reduce(args):
    signed(Path(__file__).with_name("DEVELOPMENT_PROTOCOL.md"), PROTOCOL_SHA256)
    manifest, manifest_pin = args.source_manifest
    signed(Path(manifest), manifest_pin)
    canary = json.loads(signed(args.canary, CANARY_SHA256))
    require(canary["job"] == CANARY_JOB and canary["inputs_sha256"] == FROZEN.inputs and
            canary["raw_option_words_exact_off_on"] is True, "wrong frozen native canary")
    data = json.loads(signed(args.inputs, FROZEN.inputs))["retrieval"]
    pairs, strata = roster(data)
    widths = [len(row["ids"]) for row in data]
    require(canary["canary_width_extremes"] == [min(widths), max(widths)], "native canary widths differ from frozen source")
    bundle, safe_pin = args.span_bundle
    (masks, admitted), mask_pin = read_span_replicas(Path(bundle), args.span_replay, safe_pin, data, pairs, strata)
    archive = json.loads(gzip.decompress(signed(args.archive, ARCHIVE_SHA256)))
    references, jobs, admitted_tapes = {}, {CANARY_JOB}, {}
    for text_seed, folder, stamp, job in args.fit:
        seed, path = int(text_seed), Path(folder)
        require(seed in SEEDS and seed not in references and job not in jobs and path.name == f"forward-geometry-dev-{seed}",
                "distinct original fit receipts and independent Slurm jobs are required")
        owner_directory(path)
        receipt = json.loads(signed(path / "receipt.safe.json", stamp))
        admitted_tapes[seed] = path, admit_report(receipt, seed, job, widths, canary["native_precision"], manifest_pin, data, archive)
        references[seed] = {"job": job, "sha256": stamp}
        jobs.add(job)
    require(set(references) == set(SEEDS), "all three paired full fits are required")
    values = {name: np.empty((len(SEEDS), len(ARMS), len(AGES), len(pairs), len(metrics)), dtype=np.float64)
              for name, metrics in (("geometry", GEOMETRY), ("behavior", BEHAVIOR))}
    for i, seed in enumerate(SEEDS):
        path, tapes = admitted_tapes[seed]
        for a, arm in enumerate(ARMS):
            for j, age in enumerate(AGES):
                stamp, prior = tapes[arm, age]
                arrays = read_tape(path / f"{arm}-{age}.private.npz", stamp)
                for kind, result in family_values(arrays, widths, prior, data, pairs, masks).items():
                    values[kind][i, a, j] = result
    require(np.array_equal(np.all(np.isfinite(values["geometry"]), axis=(0, 1, 2, 4)), admitted), "geometry inclusion changed across frozen fits")
    return {"study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "archive_sha256": ARCHIVE_SHA256,
            "inputs_sha256": FROZEN.inputs, "source_manifest_sha256": manifest_pin, "span_safe_sha256": safe_pin,
            "span_mask_sha256": mask_pin, "independent_span_replicas_exact": True, "native_canary_sha256": CANARY_SHA256,
            "native_precision": canary["native_precision"], "fits": references, "ages": AGES, "arms": ARMS,
            "layer_indices": LAYERS, "head_count": HEADS, "registered_families": len(pairs), "admitted_span_families": int(admitted.sum()),
            "bootstrap": {"draws": DRAW_COUNT, "pcg64_seed": DRAW_SEED, "unit": "whole family, fixed linked and unlinked counts",
                          "interval": "paired pointwise 95% percentile", "fixed_fits": list(SEEDS)},
            "metric_definitions": {"all_other_legal": "all legal final-query positions except the selected gold span",
                                   "shortlist_hit": "any gold span position among four selected keys, averaged over heads and layers",
                                   "gold_margin": "correct-option score minus the other score, averaged over both orders",
                                   "endpoint_interaction": "(SiLU at 256 minus SiLU at 64) minus (linear at 256 minus linear at 64)"},
            "geometry": stats(values["geometry"], strata, admitted, GEOMETRY),
            "behavior_on_span_families": stats(values["behavior"], strata, admitted, BEHAVIOR),
            "behavior_on_all_families": stats(values["behavior"], strata, np.ones(len(pairs), dtype=bool), BEHAVIOR),
            "scope": "reused archived development inputs", "held_input_opened": False, "case_records_exported": False}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("inputs", "archive", "canary", "span-replay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, label in (("span-bundle", "DIR"), ("source-manifest", "FILE")):
        parser.add_argument("--" + name, nargs=2, metavar=(label, "SHA256"), required=True)
    parser.add_argument("--fit", nargs=4, metavar=("SEED", "DIR", "RECEIPT_SHA", "JOB"), action="append", required=True)
    args = parser.parse_args()
    try:
        result = reduce(args)
        with NamedTemporaryFile(dir=args.out.parent) as temp:
            temp.write(encode(result) + b"\n")
            temp.flush()
            os.link(temp.name, args.out)
    except VerificationError as error:
        parser.exit(1, f"Owner development geometry reduction stopped: {error}\n")
    except Exception as error:
        parser.exit(1, f"Owner development geometry reduction stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
