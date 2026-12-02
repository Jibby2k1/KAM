"""Common frozen QuaRTz prompt/reader contract. Uses only safe provenance and blind rows."""
from collections import Counter
import hashlib
import importlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
import sys

HERE = Path(__file__).resolve().parent
STUDY = "kam-e334-quartz-perfect-knowledge-v1"
PROTOCOL_PIN = "0157bc4bfb9c1082ff923a19e378fffd827be627ae1d639e6ec1e001647f65c4"
FIXTURE_PIN = "f17580e5a4c0cf38d827770540ad7fededc08299b8f9c320535b8a5c98c0ca61"
E314_PIN = "e9d28d2465e7b536d996164bc5908e48a8ce7fcb60c09f9ff1bb2cffb75fd2fe"
CHECKPOINT_REGISTRY_PIN = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
SOURCE_AUTHORITY = {
    "revision": "28c1dbb56caf81799296cb17892fa73402e23464",
    "stage_manifest_sha256": "8f3462ccc6a5ae2b3b784f0c5c22cccc5017e18e156d1c5dc4130b1e68950027",
    "acquisition_receipt_sha256": "65ee229f5685a2604486f7cd92baae7d0dcbd790fd23f687dceba313af7f214f",
    "materialization_receipt_sha256": "d984fe814b59f2196af6caceeb06bf81c9119491dae8b799e4edb0d3ce4b02a7",
    "source_audit_sha256": "6265712615fda8e1bb3dfc386016275f04606f3a899d27143d823e8e0395262c",
    "source_objects": [
        {"role": "train", "sha256": "edeb1fa716d945ee198c9f5ce5ab6cad4d847e714ff7463834dee422c8450035"},
        {"role": "validation", "sha256": "91afc8bbdb1b6b67f35f05ea4b4dbc1ba718ec2469be665a386c46b4648a1fb4"},
    ],
    "validation_reader_sha256": "674ceb81a64e388d6d77d1c426e14c4fc7db608212de0420c1468f13fd3ddd23",
    "native_author_order_sha256": "3fc3fc8887edf712e6a4d3d843f8922ea28a3f3ca1501c48e0ed35489a789943",
    "independent_source_order_review_sha256": "bce0e22570050ca8c04231c3fd4e53166ce581ef85056953d81450a320dea1a4",
}
TOKENIZER_FILES = {
    "config.json": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
    "special_tokens_map.json": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
    "tokenizer.json": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config.json": "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
}
ROWS, BATCH, CONTEXT = 384, 8, 4096
CONDITIONS = ("full", "question-only", "rule-only", "options-only")
LAYOUTS = ("native", "mirror")
WIDTHS = (64, 128, 256, 512, 1024, 2048, 4096)
CANDIDATES = (" A", " B")
MAX_GPU_BYTES = 80 * 1024**3
MAX_APPLICATION, MAX_PROJECTION = 1120.0, 900.0
PROJECTION_SLACK, CLOSEOUT = 1.30, 60.0
CHECKS = ("same_shape_repeat_exact", "row_permutation_exact", "future_isolation_exact",
          "visible_mutation_positive", "padding_positions_exact", "head_decisions_and_ties_exact", "finite_bf16")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def need(condition, code):
    if not condition:
        raise ValueError(code)


def ishash(pin):
    return type(pin) is str and HEX.fullmatch(pin) is not None


def keys(row, names):
    return type(row) is dict and row.keys() == set(names)


def canonical(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def private_read(path, maximum, pin):
    need(ishash(pin), "missing_external_commitment")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as f:
        info = os.fstat(f.fileno())
        need(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
             and (info.st_mode & 0o077) == 0 and 0 < info.st_size <= maximum, "owner_input_scope_or_cap_differs")
        raw = f.read(info.st_size)
    need(len(raw) == info.st_size and sha(raw) == pin, "external_commitment_differs")
    return raw


def write_owner(path, obj):
    raw = canonical(obj)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return sha(raw)


def decode(raw):
    def object_pairs(pairs):
        out = {}
        for key, val in pairs:
            need(key not in out, "nonunique_json_key")
            out[key] = val
        return out

    def reject_floats(_):
        raise ValueError("nonfinite_json_constant")

    return json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=object_pairs,
                      parse_constant=reject_floats)


def positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def memory_ok(report):
    return (keys(report, ("peak_allocated_bytes", "peak_reserved_bytes"))
            and all(type(value) is int and 0 < value <= MAX_GPU_BYTES for value in report.values())
            and report["peak_allocated_bytes"] <= report["peak_reserved_bytes"])


def authenticate_protocol():
    need(file_sha(HERE / "PROSPECTIVE_E334.md") == PROTOCOL_PIN
         and file_sha(HERE / "GENERATED_FIXTURE_PLAN.md") == FIXTURE_PIN, "frozen_E334_protocol_changed")


def verify_parent(path):
    parent = path.resolve()
    manifest = parent / "E314_STAGE.sha256"
    need(file_sha(manifest) == E314_PIN, "frozen_E314_manifest_changed")
    for line in manifest.read_text().splitlines():
        pin, name = line.split(maxsplit=1)
        child = (parent / name).resolve()
        need(child.is_relative_to(parent) and file_sha(child) == pin, "frozen_E314_source_changed")
    need(file_sha(parent / "engine" / "checkpoints.json") == CHECKPOINT_REGISTRY_PIN,
         "frozen_checkpoint_registry_changed")
    return parent


def verify_tokenizer(root, pins=TOKENIZER_FILES):
    need(pins == TOKENIZER_FILES
         and all(file_sha(root / name) == pin for name, pin in pins.items()),
         "frozen_tokenizer_inventory_changed")


def load_parent(path):
    parent = verify_parent(path)
    sys.path[:0] = [str(parent), str(parent / "engine")]
    names = ("common_e314", "runner_e314", "eval_kam_adapter_preservation", "kam_pretrained_adapters")
    common, runner, loader, adapters = (importlib.import_module(name) for name in names)
    need(all(Path(m.__file__).resolve().parent == folder for m, folder in
             ((common, parent), (runner, parent), (loader, parent / "engine"), (adapters, parent / "engine"))),
         "frozen_engine_import_shadowed")
    return common, runner, loader, adapters


def assigned(cfg):
    model = cfg["model"]
    need(model["id"] == "meta-llama/Meta-Llama-3-8B-Instruct"
         and model["revision"] == "uf-hpg-2024-04-19"
         and model["seeds"] == [731201, 731211, 731221] and model["recipe"] == "lower_lr_kl05"
         and model["kl"] == .5 and model["lr"] == .00008, "E334_frozen_model_registry_changed")
    return [(0, "untouched", "pretrained")] + [
        (seed, model["recipe"], arm) for seed in model["seeds"] for arm in ("kam", "dot")
    ]


def coordinates(count=ROWS):
    return [(ordinal, cond, layout) for ordinal in range(count)
            for cond in CONDITIONS for layout in LAYOUTS]


def lengths_index(wire):
    return {(row["ordinal"], row["condition"], row["layout"]): len(row["tokens"]) for row in wire}


def bucket(count):
    need(type(count) is int and 0 < count < CONTEXT, "prompt_plus_candidate_out_of_range")
    return next(width for width in WIDTHS if count <= width)


def width_census(lengths):
    counts = Counter((cond, layout, bucket(length))
                     for (_, cond, layout), length in lengths.items())
    return [{
        "condition": cond, "layout": layout,
        "bins": [{
            "width": width,
            "real_rows": counts[cond, layout, width],
            "batches": (counts[cond, layout, width] + BATCH - 1) // BATCH,
            "fillers": -counts[cond, layout, width] % BATCH,
        } for width in WIDTHS],
    } for cond in CONDITIONS for layout in LAYOUTS]


def verify_width_census(census, count=ROWS):
    pairs = [(cond, layout) for cond in CONDITIONS for layout in LAYOUTS]
    need(type(census) is list and len(census) == len(pairs), "reader_census_view_count_changed")
    for item, (cond, layout) in zip(census, pairs):
        need(keys(item, ("condition", "layout", "bins")) and (item["condition"], item["layout"]) == (cond, layout)
             and type(item["bins"]) is list and len(item["bins"]) == len(WIDTHS), "reader_census_view_schema_changed")
        real_count = 0
        for info, width in zip(item["bins"], WIDTHS):
            need(keys(info, ("width", "real_rows", "batches", "fillers"))
                 and all(type(value) is int for value in info.values()) and info["width"] == width,
                 "reader_census_bin_schema_changed")
            real = info["real_rows"]
            need(0 <= real <= count and info["batches"] == (real + BATCH - 1) // BATCH
                 and info["fillers"] == -real % BATCH, "reader_census_bin_arithmetic_changed")
            real_count += real
        need(real_count == count, "reader_census_view_denominator_changed")


def describe_batches(census):
    totals = Counter()
    for view in census:
        for item in view["bins"]:
            totals[item["width"]] += item["batches"]
    return {width: totals[width] for width in WIDTHS if totals[width]}


def approved_source(source):
    need(keys(source, SOURCE_AUTHORITY)
         and all(source[field] == expected for field, expected in SOURCE_AUTHORITY.items())
         and ishash(source["native_author_order_sha256"]) and ishash(source["independent_source_order_review_sha256"]),
         "reviewed_E338_custody_differs")


def validate_receipt(row, count=ROWS):
    expected = ("study", "protocol_sha256", "source", "rows", "views", "conditions", "layouts",
                "candidate_token_ids", "tokenizer_files", "reviewed_rendering_sha256", "blind_wire_sha256",
                "width_census")
    need(keys(row, expected) and row["study"] == STUDY and row["protocol_sha256"] == PROTOCOL_PIN
         and type(row["rows"]) is int and row["rows"] == count
         and type(row["views"]) is int and row["views"] == count * 8
         and row["conditions"] == list(CONDITIONS) and row["layouts"] == list(LAYOUTS)
         and row["tokenizer_files"] == TOKENIZER_FILES
         and ishash(row["reviewed_rendering_sha256"]) and ishash(row["blind_wire_sha256"]),
         "reader_receipt_inventory_differs")
    approved_source(row["source"])
    candidate_ids = row["candidate_token_ids"]
    need(type(candidate_ids) is list and len(candidate_ids) == 2 and
         all(type(i) is int and i >= 0 for i in candidate_ids) and candidate_ids[0] != candidate_ids[1],
         "reader_candidate_registry_differs")
    verify_width_census(row["width_census"], count)
    return row


def assert_tokens(tokens, vocab, special):
    need(type(tokens) is list and 0 < len(tokens) < CONTEXT and
         all(type(i) is int and 0 <= i < vocab and i not in special for i in tokens),
         "noncanonical_or_special_reader_tokens")


def validate_wire(wire, receipt, vocab, special, count=ROWS):
    order = coordinates(count)
    need(type(wire) is list and len(wire) == len(order), "reader_wire_denominator_differs")
    for row, coord in zip(wire, order):
        need(keys(row, ("ordinal", "condition", "layout", "tokens"))
             and type(row["ordinal"]) is int and (row["ordinal"], row["condition"], row["layout"]) == coord,
             "reader_wire_order_or_schema_differs")
        assert_tokens(row["tokens"], vocab, special)
    need(width_census(lengths_index(wire)) == receipt["width_census"], "reader_wire_census_differs")
    return wire


def iter_batches(wire):
    bins = {}
    for row in wire:
        key = (row["condition"], row["layout"], bucket(len(row["tokens"])))
        bins.setdefault(key, []).append(row)
    for width in WIDTHS:
        for cond in CONDITIONS:
            for layout in LAYOUTS:
                rows = sorted(bins.get((cond, layout, width), ()),
                              key=lambda row: (len(row["tokens"]), row["ordinal"]))
                for i in range(0, len(rows), BATCH):
                    real = rows[i:i + BATCH]
                    physical = real + [real[0]] * (BATCH - len(real))
                    yield width, real, physical


def pack_cpu(rows, width, pad_id):
    need(width in WIDTHS and len(rows) == BATCH, "physical_batch_shape_differs")
    inputs, masks = [], []
    for row in rows:
        need(type(row) is list and 0 < len(row) <= width and len(row) < CONTEXT,
             "physical_prompt_width_differs")
        offset = width - len(row)
        inputs.append([pad_id] * offset + row)
        masks.append([False] * offset + [True] * len(row))
    return inputs, masks


def projected_seconds(setup_s, per_width):
    return setup_s + PROJECTION_SLACK * sum((part["expected_batches"] + 1) * max(part["seconds"])
                                            for part in per_width) + CLOSEOUT


def binding(slot, key, receipt_pin):
    return {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "reader_receipt_sha256": receipt_pin,
            "model_key": key, "slot": slot}
