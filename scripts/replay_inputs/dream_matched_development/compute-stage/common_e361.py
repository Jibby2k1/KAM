"""Frozen numeric wire, phase and provenance contract for DREAM development."""
from importlib import import_module
from itertools import product
from math import isfinite
import os
from pathlib import Path
import re
import stat
import sys

from project_e361 import (BLOB, BYTE_COUNT, COMMIT, DIALOGUES, LAYOUTS, LOCK_SHA, PLANS, PROSPECT_SHA,
                          QUESTIONS, SERVING, STUDY, Stop, attest, digest, encode, read_json, require)


SOURCE_PIN = "76ad8d5344fa8ea994af67678f6625700f0254790e5d2ea928026bc1173f048f"
COMPUTE_PIN = "d2cca2f06c674c712046f946d4a4ce6e80ce85d19d813c3ce03aa1d3e5cf22f7"
EARLY_E359 = "f20be2b9e837bfde374c8a609d8c55aed0555bfe3a7112739ca2ce3d71426a29"
FINAL_E359 = "00424c19a99ead064e27d3bc1c54d6274c4f7a6f2ced5c4502bc942e173c4233"
E350_MANIFEST = "69910dce121a6de9df904643cb5195c6f62a417aadbc00fa5182861259664caa"
E346_MANIFEST = "63630fddd23451fc0627464ad5bb3f5ab89bd7ce626cdc6bfbb72b0ade0567d3"
E334_MANIFEST = "bd2d0ab7022e6f76a0ff66078c67fd6ec04e0f138cb508dad26076d959988c8a"
REGISTRY_PIN = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
SEEDS = (731201, 731211, 731221)
CHECKPOINTS = ("0-untouched-pretrained", *(f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS for arm in ("kam", "dot")))
LETTER_MODES = tuple("letter-" + "".join(map(str, order)) for order in LAYOUTS)
PHASES = {"ordinary": PLANS, "letters": LETTER_MODES}
BATCH, WIDTHS = 8, (64, 128, 256, 512, 1024, 2048, 4096)
VOCAB, MAX_WIRE = 128256, 96 * 1024 * 1024
PROJECTION_MAX, APPLICATION_MAX, MEMORY_MAX = 900, 1120, 80 * 1024**3
CHECKS = ("repeat_exact", "permutation_exact", "causal_future_exact", "visible_effect_positive",
          "valid_padding_positions_exact", "projection_decisions_exact", "finite_target_values")
BINDING = {"study", "protocol_sha256", "computational_protocol_sha256", "source_receipt_sha256",
           "reader_receipt_sha256", "phase", "slot", "model_key"}
TERMINAL = BINDING | {"status", "responses", "admission_sha256", "predictions_sha256", "gold_accessed"}
ADMISSION = BINDING | {"passed", "native_wire_opened_before_admission", "memory", "setup_s", "projected_s", "cells"}
PREDICTIONS = BINDING | {"status", "admission_sha256", "rows", "source_wire_sha256", "letter_token_ids",
                         "base_checkpoint_registry_sha256", "adapter_sha256", "model_fingerprints_sha256",
                         "memory", "application_s", "width_timing"}
ROW = {"ordinal", "mode", "solution"}
RUN_FILES = {"admission.json", "predictions.json", "terminal.json"}
HEX = re.compile(r"[a-f0-9]{64}\Z")


def hash_string(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def exact_fields(data, fields):
    return type(data) is dict and set(data) == set(fields)


def finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def positive(value):
    return finite(value) and value > 0


def good_memory(data):
    return (exact_fields(data, {"peak_allocated_bytes", "peak_reserved_bytes"}) and
            all(type(x) is int for x in data.values()) and
            0 < data["peak_allocated_bytes"] <= data["peak_reserved_bytes"] <= MEMORY_MAX)


def private_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o077 == 0,
            "unsealed-owner-directory")


def private_bytes(path, maximum, pin=None):
    require(pin is None or hash_string(pin), "external-input-pin-invalid")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
        info = os.fstat(file.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and
                info.st_mode & 0o077 == 0 and 0 < info.st_size <= maximum, "unsealed-owner-file")
        raw = file.read(info.st_size + 1)
    require(len(raw) == info.st_size and (pin is None or pin == digest(raw)), "private-file-hash-or-size-changed")
    return raw


def read_doc(path, maximum, pin=None):
    raw = private_bytes(path, maximum, pin)
    record = read_json(raw)
    require(encode(record) == raw, "noncanonical-owner-json")
    return record, digest(raw)


def check_stage():
    attest()
    here = Path(__file__).resolve().parent
    require(digest((here / "COMPUTATIONAL_E361.md").read_bytes()) == COMPUTE_PIN and
            digest((here / "E359_EARLY.md").read_bytes()) == EARLY_E359 and
            digest((here / "E359_FINAL.md").read_bytes()) == FINAL_E359, "pinned-computational-or-E359-design-changed")


def pinned_manifest(directory, filename, pinned_hash):
    directory = directory.resolve()
    raw = (directory / filename).read_bytes()
    require(digest(raw) == pinned_hash, "pinned-parent-manifest-changed")
    names = set()
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split(maxsplit=1)
        path = directory / name
        require(name not in names and hash_string(pin) and path.resolve().is_relative_to(directory) and
                not path.is_symlink() and path.is_file() and digest(path.read_bytes()) == pin,
                "pinned-parent-source-file-changed")
        names.add(name)
    return directory


def import_pinned(directory, name):
    sys.path.insert(0, str(directory))
    module = import_module(name)
    require(Path(module.__file__).resolve() == directory / f"{name}.py", "pinned-reference-module-shadowed")
    return module


def inherit(args):
    e350 = pinned_manifest(args.e350, "E350_READER.sha256", E350_MANIFEST)
    e346 = pinned_manifest(args.e346, "E346_READER.sha256", E346_MANIFEST)
    e334 = pinned_manifest(args.e334, "E334_READER.sha256", E334_MANIFEST)
    stock = import_pinned(e346, "read_e346")
    e350_reader = import_pinned(e350, "read_e350")
    base = import_pinned(e334, "common_e334")
    require(stock.source_root(e334) == e334 and e350_reader.capability(e346) == e346 and
            base.CHECKPOINT_REGISTRY_PIN == REGISTRY_PIN and tuple(stock.CHECKS) == CHECKS and
            stock.PROJECTION_MAX == PROJECTION_MAX and stock.APP_MAX == APPLICATION_MAX,
            "inherited-E350-reader-geometry-or-runtime-disagrees")
    return e350_reader, stock, base


def source_receipt(directory):
    data, _ = read_doc(directory / "source.safe.json", 16384, SOURCE_PIN)
    require(data["study"] == STUDY and data["serving_prospect"] == SERVING and
            data["protocol_sha256"] == PROSPECT_SHA and data["source_lock_sha256"] == LOCK_SHA and
            data["status"] == "official_dev_blind_source_qualified" and data["author_commit"] == COMMIT and
            data["git_blob_sha1"] == BLOB and data["source_bytes"] == BYTE_COUNT and
            data["group_counts"]["questions"] == QUESTIONS and data["group_counts"]["dialogues"] == DIALOGUES and
            data["native_key_derived_or_written"] is False and data["training_test_or_annotation_body_opened"] is False and
            data["native_rows_or_text_exported"] is False and
            all(hash_string(data[key]) for key in ("source_sha256", "blind_prompt_sha256",
                 "owner_grouping_sha256", "owner_parity_roles_sha256")), "blinded-source-custody-failed")
    return data


def phases(pick):
    require(type(pick) is str and pick in PHASES, "unregistered-numeric-phase")
    return PHASES[pick]


def coordinates(phase, n=QUESTIONS):
    return [(ordinal, mode, slot) for ordinal in range(n) for mode in phases(phase)
            for slot in (range(3) if mode in PLANS else (-1,))]


def bucket(length):
    require(type(length) is int and 0 < length < 4096, "complete-prompt-tokenization-outside-context")
    return next(w for w in WIDTHS if w >= length)


def lanes(wire, phase):
    grouped = {key: [] for key in product(phases(phase), WIDTHS)}
    for row in wire:
        grouped[(row["mode"], bucket(len(row["tokens"])))].append(row)
    for items in grouped.values():
        items.sort(key=lambda row: (len(row["tokens"]), row["ordinal"], row["solution"]))
    return grouped


def census(wire, phase):
    inventory = []
    for (mode, width), items in lanes(wire, phase).items():
        count = len(items)
        batches = (count + BATCH - 1) // BATCH
        span = max((len(row["tokens"]) - row["prefix"] for row in items), default=0) if mode in PLANS else 0
        inventory.append({"mode": mode, "width": width, "rows": count, "batches": batches,
                          "fillers": BATCH * batches - count, "maximum_solution_span": span})
    return inventory


def batches(wire, phase):
    for (mode, width), rows in lanes(wire, phase).items():
        for start in range(0, len(rows), BATCH):
            real = rows[start:start+BATCH]
            yield mode, width, real, real + [real[0]] * (BATCH - len(real))


def binding(phase, receipt_pin, slot):
    require(phase in PHASES and hash_string(receipt_pin) and type(slot) is int and 0 <= slot < 7,
            "invalid-frozen-reader-assignment")
    return {"study": STUDY, "protocol_sha256": PROSPECT_SHA, "computational_protocol_sha256": COMPUTE_PIN,
            "source_receipt_sha256": SOURCE_PIN, "reader_receipt_sha256": receipt_pin, "phase": phase,
            "slot": slot, "model_key": CHECKPOINTS[slot]}


def validate_receipt(data, phase, tokenizer_files, n=QUESTIONS):
    required = {"study", "protocol_sha256", "computational_protocol_sha256", "source_receipt_sha256", "phase",
                "native_rows", "scoring_rows", "physical_geometry", "blind_wire_sha256",
                "tokenizer_files", "letter_token_ids", "render_sha256"}
    require(exact_fields(data, required) and data["study"] == STUDY and data["protocol_sha256"] == PROSPECT_SHA and
            data["computational_protocol_sha256"] == COMPUTE_PIN and data["source_receipt_sha256"] == SOURCE_PIN and
            data["phase"] == phase and type(data["native_rows"]) is type(data["scoring_rows"]) is int and
            data["native_rows"] == n and data["scoring_rows"] == 6*n and data["tokenizer_files"] == tokenizer_files and
            all(hash_string(data[k]) for k in ("blind_wire_sha256", "render_sha256")), "numeric-receipt-scope-changed")
    table = data["physical_geometry"]
    keys = list(product(phases(phase), WIDTHS))
    require(type(table) is list and len(table) == len(keys), "numeric-geometry-lane-roster-changed")
    for (mode, width), row in zip(keys, table, strict=True):
        numeric = {"width", "rows", "batches", "fillers", "maximum_solution_span"}
        require(exact_fields(row, numeric | {"mode"}) and (row["mode"], row["width"]) == (mode, width) and
                all(type(row[k]) is int and row[k] >= 0 for k in numeric) and
                row["batches"] == (row["rows"] + BATCH-1) // BATCH and row["fillers"] == BATCH*row["batches"]-row["rows"]
                and ((row["maximum_solution_span"] > 0) == (mode in PLANS and row["rows"] > 0))
                and row["maximum_solution_span"] < width, "numeric-lane-geometry-changed")
    for mode in phases(phase):
        require(sum(row["rows"] for row in table if row["mode"] == mode) == (3 if mode in PLANS else 1)*n,
                "incomplete-mode-denominator")
    letters = data["letter_token_ids"]
    require(type(letters) is list and len(letters) == len(set(letters)) == 3 and
            all(type(i) is int and 0 <= i < VOCAB for i in letters), "unstable-three-letter-token-identities")
    return data


def validate_wire(wire, receipt, phase, tok=None, n=QUESTIONS):
    expected = coordinates(phase, n)
    require(type(wire) is list and len(wire) == len(expected), "numeric-wire-incomplete")
    specials, limit = (set(tok.all_special_ids), len(tok)) if tok is not None else (set(), VOCAB)
    require(not specials.intersection(receipt["letter_token_ids"]), "letter-token-is-special")
    for row, coordinate in zip(wire, expected, strict=True):
        require(exact_fields(row, ROW | {"tokens", "prefix", "chars"}) and
                (row["ordinal"], row["mode"], row["solution"]) == coordinate and
                type(row["ordinal"]) is type(row["solution"]) is int and type(row["tokens"]) is list and
                0 < len(row["tokens"]) < 4096 and all(type(x) is int and 0 <= x < limit and x not in specials
                                                     for x in row["tokens"]), "numeric-row-shape-or-coordinate-changed")
        if row["mode"] in PLANS:
            require(type(row["prefix"]) is type(row["chars"]) is int and
                    0 < row["prefix"] < len(row["tokens"]) and 0 < row["chars"] <= 8192,
                    "invalid-original-candidate-extent")
        else:
            require(row["chars"] is row["prefix"] is None, "letter-view-has-continuation-metadata")
    require(census(wire, phase) == receipt["physical_geometry"], "numeric-physical-geometry-does-not-replay")
    return wire
