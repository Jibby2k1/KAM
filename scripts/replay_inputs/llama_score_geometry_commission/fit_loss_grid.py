"""Fit one coefficient per score arm, then assess the sealed choices once."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

ARMS = ("affine", "key_energy_residual", "explicit_untied_energy")
GRID = np.array([-.25, -.125, -.0625, 0., .0625, .125, .25])
STOCK = 3
SEEDS = (781811, 781813, 781829)
PRACTICAL = .01
TAPE_SCHEMA = "kam-score-fit-native-v2"
FIELDS = ("loss", "correction", "prediction_kl", "changed", "score_rms",
          "score_abs_max", "ref_error", "positions", "source_ids")
ROLES = ("fit", "development", "held")


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_pin(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def selection_load(path, pin):
    before = path.read_bytes()
    if sha256(before).hexdigest() != pin:
        raise ValueError("coefficient selection commitment mismatch")
    lock = json.loads(before)
    if (lock["schema"] != TAPE_SCHEMA or lock["seeds"] != list(SEEDS)
            or lock["arms"] != list(ARMS) or lock["grid"] != GRID.tolist()):
        raise ValueError("coefficient selection protocol mismatch")
    selected_mask(lock)
    return lock


def selected_mask(lock):
    select = np.ones((len(ARMS), len(GRID)), dtype=bool)
    if lock is not None:
        choices = np.asarray(lock["choices"])
        if (choices.shape != (len(SEEDS), len(ARMS)) or choices.dtype.kind not in "iu"
                or np.min(choices) < 0 or np.max(choices) >= len(GRID)):
            raise ValueError("invalid sealed coefficients")
        select.fill(False)
        select[:, STOCK] = True
        select[np.arange(len(ARMS))[None, :], choices] = True
    return select


def tape_read(path, pin=None):
    if pin is not None and fingerprint(path) != pin:
        raise ValueError("sealed outcome input commitment mismatch")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(FIELDS) | {"meta", "measured"}:
            raise ValueError("unexpected private tape schema")
        meta = json.loads(str(data["meta"].item()))
        mask = data["measured"]
        fields = {key: data[key] for key in FIELDS}
    if (meta["schema"] != TAPE_SCHEMA or meta["role"] not in ROLES or not is_pin(meta["source_pin"])
            or set(meta["config"]) != {"model", "revision", "layer", "cap"}
            or not np.isfinite(meta["config"]["cap"]) or meta["config"]["cap"] <= 0):
        raise ValueError("invalid private tape metadata")
    a, b, total = (meta[key] for key in ("start", "stop", "total"))
    cells = (len(ARMS), len(GRID))
    if (any(type(x) is not int for x in (a, b, total)) or not 0 <= a < b <= total
            or mask.shape != cells or mask.dtype.kind != "b" or not mask[:, STOCK].all()):
        raise ValueError("bad private tape coverage")
    if meta["role"] == "held":
        if not is_pin(meta["selection_pin"]):
            raise ValueError("held tape requires a pre-existing selection commitment")
    elif meta["selection_pin"] is not None or not mask.all():
        raise ValueError("fitting roles must have the complete grid")

    n = b-a
    ids, count = fields["source_ids"], fields["positions"]
    if (ids.shape != (n,) or ids.dtype.kind != "U" or any(not x for x in ids)
            or len(set(ids)) != n or count.shape != (n,) or count.dtype.kind not in "iu"
            or np.min(count) < 2 or np.max(count) > 64 or np.any(count % 2)):
        raise ValueError("invalid native row IDs or token counts")
    for key in ("loss", "correction", "prediction_kl", "changed"):
        array = fields[key]
        if array.shape != (n, *cells) or array.dtype.kind != "f":
            raise ValueError("invalid native metrics shape")
        if not np.isfinite(array[:, mask]).all() or not np.isnan(array[:, ~mask]).all():
            raise ValueError("invalid measured or unmeasured cells")
    rms, height, errors = (fields[key] for key in ("score_rms", "score_abs_max", "ref_error"))
    for array, shape in ((rms, (n, len(GRID))), (height, (n, len(GRID))), (errors, (n, 3))):
        if array.shape != shape or not np.isfinite(array).all() or np.min(array) < 0:
            raise ValueError("invalid native protocol diagnostics")
    if (np.any(rms > np.abs(GRID) + 1e-10) or np.any(rms[:, GRID != 0] <= 0.)
            or np.max(height) > meta["config"]["cap"] + 1e-10
            or np.max(errors[:, 0]) >= .05 or np.max(errors[:, 1]) >= 1e-10
            or np.max(errors[:, 2]) > 0):
        raise ValueError("score cap, tied parity or write reconstruction failed")
    loss, correction, kl, changed = (fields[key] for key in ("loss", "correction", "prediction_kl", "changed"))
    if (np.min(kl[:, mask]) < -1e-10 or np.min(changed[:, mask]) < 0
            or np.max(changed[:, mask]) > 1):
        raise ValueError("invalid forward KL or terminal edit fraction")
    if any(np.max(np.abs(x[:, :, STOCK])) > 1e-10 for x in (correction, kl, changed)):
        raise ValueError("invalid zero arm")
    if not np.allclose((loss[:, :, STOCK, None] - loss)[:, mask],
                       (correction-kl)[:, mask], rtol=0, atol=2e-8):
        raise ValueError("predictive loss identity failed")
    if np.max(np.abs(loss[:, :, STOCK] - loss[:, :1, STOCK])) > 2e-8:
        raise ValueError("stock differs between the matched arms")
    return meta, mask, fields


def tape_write(path, meta, measured, fields):
    with path.open("xb") as out:
        np.savez_compressed(out, meta=json.dumps(meta, sort_keys=True), measured=measured, **fields)


def design_rows(paths, pins, roles):
    tables = [tape_read(path, pin) for path, pin in zip(paths, pins, strict=True)]
    all_ids = set()
    config = tables[0][0]["config"]
    for (meta, _, fields), role in zip(tables, roles, strict=True):
        ids = fields["source_ids"]
        if (meta["role"] != role or meta["start"] != 0 or meta["stop"] != meta["total"]
                or meta["total"] < 2 or meta["config"] != config):
            raise ValueError("role requires a complete tape and matched design")
        if all_ids.intersection(ids):
            raise ValueError("fit, development and held group IDs overlap")
        all_ids.update(ids)
    return tables


def fit(fit_loss, development_loss):
    selections = []
    for seed in SEEDS:
        ids = np.random.default_rng(seed).integers(len(fit_loss), size=len(fit_loss))
        objective = fit_loss[ids].mean(axis=0)
        chosen = np.array([min(range(len(GRID)), key=lambda g: (row[g], abs(GRID[g]), g))
                           for row in objective])
        status = development_loss[:, np.arange(len(ARMS)), chosen].mean(axis=0)
        selections.append((chosen, status))
    return selections


def evaluate(held, selections):
    loss, correction, cost = [held[k] for k in ("loss", "correction", "prediction_kl")]
    rng = np.random.default_rng(781901)
    sample = rng.integers(len(loss), size=(20_000, len(loss)))
    training_sample = rng.integers(len(selections), size=(len(sample), len(selections)))
    arm_index = np.arange(len(ARMS))

    def selected(array):
        return np.stack([array[:, arm_index, choice] for choice, _ in selections])

    tests = {}
    cells = selected(loss)
    for label, baseline in (("affine", cells[:, :, 0]), ("stock", loss[None, :, 0, STOCK]),
                            ("explicit_untied_energy", cells[:, :, 2])):
        paired = baseline - cells[:, :, 1]
        doc = paired.mean(axis=0)
        crossed = paired[training_sample[:, :, None], sample[:, None, :]].mean(axis=(1, 2))
        tests[label] = {
            "mean": float(doc.mean()),
            "paired_interval": np.quantile(doc[sample].mean(axis=1), [.0125, .9875]).tolist(),
            "crossed_resample_interval": np.quantile(crossed, [.0125, .9875]).tolist(),
            "each_training_seed": paired.mean(axis=1).tolist(),
        }
    selected_rms = np.stack([held["score_rms"][:, choice] for choice, _ in selections])
    return {"seeds": list(SEEDS), "seed_unit": "resampled paired fit documents",
            "interval_kind": "97.5% paired document bootstrap, conditional on selected fits",
            "crossed_interval_note": "descriptive resampling of the three fits and held documents",
            "arms": list(ARMS), "held_groups": len(loss), "held_target_positions": int(held["positions"].sum()),
            "grid": GRID.tolist(), "fits": [GRID[x].tolist() for x, _ in selections],
            "development_nll": [x.tolist() for _, x in selections],
            "stock_nll": float(loss[:, 0, STOCK].mean()), "held_nll": cells.mean(axis=(0, 1)).tolist(),
            "target_correction": selected(correction).mean(axis=(0, 1)).tolist(),
            "prediction_kl": selected(cost).mean(axis=(0, 1)).tolist(),
            "physically_changed_terminal_fraction": selected(held["changed"]).mean(axis=(0, 1)).tolist(),
            "mean_issued_score_rms": selected_rms.mean(axis=(0, 1)).tolist(),
            "largest_reference_errors": dict(zip(("write", "radial_probability", "radial_terminal"),
                                                 held["ref_error"].max(axis=0).tolist(), strict=True)),
            "key_energy_comparisons": tests, "practical_nats_per_token": PRACTICAL,
            "passes_both": all(tests[x]["paired_interval"][0] > PRACTICAL and
                               all(seed > 0 for seed in tests[x]["each_training_seed"])
                               for x in ("affine", "stock"))}


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="phase", required=True)
    for phase in ("fit", "assess"):
        stage = commands.add_parser(phase)
        stage.add_argument("--fit", required=True, type=Path)
        stage.add_argument("--development", required=True, type=Path)
        stage.add_argument("--pin", required=True, nargs=2)
        stage.add_argument("--held-source-pin", required=True)
        stage.add_argument("--out", required=True, type=Path)
    checker = commands.choices["assess"]
    checker.add_argument("--held", required=True, type=Path)
    checker.add_argument("--held-pin", required=True)
    checker.add_argument("--selection", required=True, type=Path)
    checker.add_argument("--selection-pin", required=True)
    args = cli.parse_args()
    os.umask(0o077)
    if not is_pin(args.held_source_pin):
        raise ValueError("held source must be committed before fitting")
    fit_role, dev = design_rows((args.fit, args.development), args.pin, ROLES[:2])
    selections = fit(fit_role[2]["loss"], dev[2]["loss"])
    lock = {"schema": TAPE_SCHEMA, "arms": list(ARMS), "grid": GRID.tolist(),
            "fit_and_development_pins": args.pin, "held_source_pin": args.held_source_pin,
            "config": fit_role[0]["config"], "seeds": list(SEEDS),
            "choices": [choice.tolist() for choice, _ in selections],
            "development_nll": [loss.tolist() for _, loss in selections]}
    if args.phase == "fit":
        result = lock
    else:
        if selection_load(args.selection, args.selection_pin) != lock:
            raise ValueError("fitted choices were not sealed before held assessment")
        _, _, held = design_rows((args.fit, args.development, args.held),
                                 (*args.pin, args.held_pin), ROLES)
        if (held[0]["source_pin"] != args.held_source_pin
                or held[0]["selection_pin"] != args.selection_pin
                or not np.array_equal(held[1], selected_mask(lock))):
            raise ValueError("held scoring did not use the sealed role and coefficient choices")
        result = evaluate(held[2], selections)
        result["selection_pin"] = args.selection_pin
    with args.out.open("x") as out:
        json.dump(result, out, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
