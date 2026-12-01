"""Fit on train/dev and make separately sealed blind CPU predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL = "47d4dd1ee12c8c81181f958e5be7f82f154ac072121b98a9b342dfd38838ddce"
CELL_BITS = {"affine_q_affine_k": (False, False), "affine_q_silu_k": (False, True),
             "silu_q_affine_k": (True, False), "silu_q_silu_k": (True, True)}
KEY = re.compile(r"E[0-9A-F]{12}")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def checked(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError("immutable study input SHA-256 mismatch")
    return raw


def config():
    return json.loads(checked(Path(__file__).with_name("protocol.json"), PROTOCOL))


def study_prereg(reg):
    obj = json.loads(reg.read_bytes())
    if obj["protocol_sha256"] != PROTOCOL:
        raise ValueError("preregistration protocol changed")
    for name in ("pilot.py", "evaluate.py"):
        checked(Path(__file__).with_name(name), obj["source_sha256"][name])
    return sha(reg.read_bytes())


def source_manifest(root, settings):
    return json.loads(checked(root / "manifest.json", settings["source"]["generated_fixture_manifest_sha256"]))


def rows_from_source(root, manifest, name):
    item = manifest["files"][name]
    raw = checked(root / name, item["sha256"])
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != item["rows"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("fixed source row structure changed")
    return rows


def visible_features(row):
    if set(row) != {"id", "context", "question", "choices"}:
        raise ValueError("reader includes unexpected producer fields")
    question = row["question"]
    visible_keys = KEY.findall(question)
    actor = bool(re.search(r"\bperformed\b", question.lower()))
    other = bool(re.search(r"\bdirected toward\b", question.lower()))
    if len(visible_keys) != 1 or actor == other:
        raise ValueError("expected one printed question key and one role form")
    target = visible_keys[0]
    choices = [name.lower() for name in row["choices"]]
    if len(choices) != 2 or len(set(choices)) != 2 or not all(re.fullmatch(r"[a-z]+", word) for word in choices):
        raise ValueError("expected two distinct printed choice names")
    q, k, valid, mark = [], [], [], []
    headers = set()
    for record in row["context"].splitlines():
        heading, body = record.split(" | ", 1)
        header = re.fullmatch(r"Entry (E[0-9A-F]{12})", heading)
        if header is None or header[1] in headers:
            raise ValueError("expected unique visible record keys")
        key = header[1]
        headers.add(key)
        tokens = re.findall(r"[a-z]+", body.lower())
        mask = all(tokens.count(name) == 1 for name in choices)
        order = (1 if tokens.index(choices[0]) < tokens.index(choices[1]) else -1) if mask else 0
        markers = (int("was" in tokens), int("by" in tokens))
        q.append([1 if actor else -1, 1 if key == target else -1])
        k.append([[order, *markers], [-order, *markers]])
        valid.append(mask)
        mark.append(key == target and mask)
    if sum(mark) != 1 or len(q) > 9:
        raise ValueError("invalid visible record routing or created context size")
    return q, k, valid, mark


def materialize(rows):
    n = len(rows)
    q = np.zeros((n, 9, 2), dtype=np.float32)
    k = np.zeros((n, 9, 2, 3), dtype=np.float32)
    m = np.zeros((n, 9), dtype=np.bool_)
    s = np.zeros((n, 9), dtype=np.bool_)
    for i, row in enumerate(rows):
        qi, ki, mi, si = visible_features(row)
        length = len(qi)
        q[i, :length], k[i, :length], m[i, :length], s[i, :length] = qi, ki, mi, si
    return tuple(torch.from_numpy(array) for array in (q, k, m, s))


def labels_for(rows, label_rows):
    keyed = {obj["id"]: obj for obj in label_rows}
    if {row["id"] for row in rows} != set(keyed):
        raise ValueError("supervision is not an exact source join")
    return [keyed[row["id"]] for row in rows]


def tensor_gold(labels):
    if any(row["correct_slot"] not in (0, 1) for row in labels):
        raise ValueError("unsupported benchmark slot")
    return torch.tensor([1.0 if row["correct_slot"] == 0 else 0.0 for row in labels], dtype=torch.float32)


def tile_index(labels):
    units = sorted({r["unit_id"] for r in labels})
    ids = {key: i for i, key in enumerate(units)}
    values = np.full((len(units), 2, 2, 2, 2, 2), -1, dtype=np.int64)
    for i, label in enumerate(labels):
        cell = (ids[label["unit_id"]], int(label["length"] == "long"), int(label["noise"] == "same_names_reversed_roles"),
                int(label["voice"] == "by_passive"), int(label["role"] == "other"), int(label["layout"] == "other_first"))
        if values[cell] != -1:
            raise ValueError("duplicate source tile cell")
        values[cell] = i
    if np.min(values) != 0 or len(np.unique(values)) != len(labels):
        raise ValueError("source tile completeness failed")
    return torch.from_numpy(values), units


class Head(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.q_silu, self.k_silu = CELL_BITS[cell]
        self.q1, self.q2 = nn.Linear(2, 16), nn.Linear(16, 8)
        self.k1, self.k2 = nn.Linear(3, 16), nn.Linear(16, 8)

    def forward(self, q_data, k_data, mask):
        q = self.q1(q_data)
        key = self.k1(k_data)
        q = self.q2(F.silu(q) if self.q_silu else q)
        key = self.k2(F.silu(key) if self.k_silu else key)
        per_record = (q * (key[:, :, 0] - key[:, :, 1])).sum(dim=-1) / (8 ** 0.5)
        return (per_record * mask).sum(dim=-1) / mask.sum(dim=-1)


def data_for(data, mode):
    return data[0], data[1], data[2 if mode == "full" else 3]


def order_control(data, mode):
    q, key, mask = data_for(data, mode)
    return (q[:, :, 0] * key[:, :, 0, 0] * mask).sum(dim=-1) / mask.sum(dim=-1)


def state_numpy(state):
    return {key: value.detach().cpu().numpy().copy() for key, value in state.items()}


def state_digest(state):
    return sha(b"".join(key.encode() + state[key].astype("<f4", copy=False).tobytes() for key in sorted(state)))


def exposure(seed, n, steps, batch):
    if n % batch:
        raise ValueError("matched per-epoch exposure requires full minibatches")
    rng = torch.Generator(device="cpu").manual_seed(seed * 1009 + 117)
    remaining = steps
    batches = []
    while remaining:
        series = torch.randperm(n, generator=rng)[:min(n // batch, remaining) * batch].reshape(-1, batch)
        batches.extend(series)
        remaining -= len(series)
    return torch.stack(batches)


@torch.no_grad()
def assess(model, x, y, tile):
    score = model(*x)
    if not bool(torch.isfinite(score).all()):
        raise ArithmeticError("nonfinite checkpoint output")
    correct = (score.abs() > 1e-10) & ((score > 0) == y.bool())
    packed = correct[tile].flatten(3).all(dim=3)
    return float(packed.double().mean()), float(F.binary_cross_entropy_with_logits(score, y))


def fit_one(stage, seed, mode, cell, train, development, labels, tile, matched, config_, matched_initial):
    model = Head(cell)
    model.load_state_dict({key: torch.from_numpy(value) for key, value in matched_initial.items()})
    init = state_digest(state_numpy(model.state_dict()))
    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != config_["architecture"]["parameter_count"]:
        raise ValueError("matched parameter count changed")
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    age_grid = set(config_["training"]["checkpoint_ages"])
    train_x, dev_x = data_for(train, mode), data_for(development, mode)
    train_y, dev_y = labels
    best = None
    history = []
    start = time.monotonic()
    for age in range(config_["training"]["steps"] + 1):
        if age in age_grid:
            strict, loss = assess(model, dev_x, dev_y, tile)
            history.append({"age": age, "development_both_voice_macro": strict, "development_bce": loss})
            order = (-strict, loss, age)
            if best is None or order < best[0]:
                best = (order, state_numpy(model.state_dict()))
        if age == len(matched):
            break
        rows = matched[age]
        opt.zero_grad(set_to_none=True)
        logit = model(*[tensor[rows] for tensor in train_x])
        loss = F.binary_cross_entropy_with_logits(logit, train_y[rows])
        loss.backward()
        opt.step()
    elapsed = time.monotonic() - start
    tag = f"{mode}-{cell}-{seed}"
    out = stage / f"{tag}.npz"
    np.savez(out, **best[1])
    return {"mode": mode, "cell": cell, "seed": seed, "parameter_count": parameter_count, "init_sha256": init,
            "exposure_sha256": sha(matched.numpy().astype("<i8", copy=False).tobytes()),
            "train_steps": len(matched), "train_row_exposures": matched.numel(),
            "selected_age": best[0][2], "selected_checkpoint": out.name,
            "selected_checkpoint_sha256": sha(out.read_bytes()), "development_trace": history,
            "fit_and_dev_wall_seconds": elapsed}


def prepare_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit(src, stage, prereg):
    prepare_cpu()
    spec = config()
    commitment = study_prereg(prereg)
    manifest = source_manifest(src, spec)
    training = rows_from_source(src, manifest, "train-reader.jsonl")
    validation = rows_from_source(src, manifest, "development-reader.jsonl")
    y_train = labels_for(training, rows_from_source(src, manifest, "train-truth.jsonl"))
    y_dev = labels_for(validation, rows_from_source(src, manifest, "development-truth.jsonl"))
    train_features, development = materialize(training), materialize(validation)
    targets = tensor_gold(y_train), tensor_gold(y_dev)
    tile, _ = tile_index(y_dev)
    stage.mkdir(mode=0o700)
    receipts = []
    for seed in spec["training"]["paired_seeds"]:
        torch.manual_seed(seed)
        initial = state_numpy(Head("affine_q_affine_k").state_dict())
        schedule = exposure(seed, len(training), spec["training"]["steps"], spec["training"]["batch_rows"])
        for mode in spec["architecture"]["evidence"]:
            for cell in spec["architecture"]["cells"]:
                row = fit_one(stage, seed, mode, cell, train_features, development, targets, tile, schedule, spec, initial)
                receipts.append(row)
        print("Completed all eight matched cells for seed", seed, flush=True)
    fit_manifest = {"protocol_sha256": PROTOCOL, "preregistration_sha256": commitment,
                    "source_manifest_sha256": spec["source"]["generated_fixture_manifest_sha256"],
                    "fit_rows": receipts, "opened_source_splits": ["train", "development"],
                    "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads()}
    raw = wire(fit_manifest) + b"\n"
    with (stage / "manifest.json").open("xb") as stream:
        stream.write(raw)
    print("Fit selection commitment SHA-256", sha(raw), flush=True)


def inspect_fit(raw, spec, commitment, directory):
    fit_manifest = json.loads(raw)
    if (fit_manifest["protocol_sha256"] != PROTOCOL or fit_manifest["preregistration_sha256"] != commitment
            or fit_manifest["opened_source_splits"] != ["train", "development"] or fit_manifest["threads"] != 1
            or fit_manifest["source_manifest_sha256"] != spec["source"]["generated_fixture_manifest_sha256"]):
        raise ValueError("fit disclosure, source or CPU settings changed")
    expected = {(seed, mode, cell) for seed in spec["training"]["paired_seeds"]
                for mode in spec["architecture"]["evidence"] for cell in spec["architecture"]["cells"]}
    rows = fit_manifest["fit_rows"]
    if len(rows) != len(expected) or {(x["seed"], x["mode"], x["cell"]) for x in rows} != expected:
        raise ValueError("matched fit grid incomplete")
    for seed in spec["training"]["paired_seeds"]:
        items = [r for r in rows if r["seed"] == seed]
        if len({(r["init_sha256"], r["exposure_sha256"]) for r in items}) != 1:
            raise ValueError("matched initialization or row exposure drifted")
    for row in rows:
        best = min(row["development_trace"], key=lambda x: (-x["development_both_voice_macro"], x["development_bce"], x["age"]))
        expected_file = f"{row['mode']}-{row['cell']}-{row['seed']}.npz"
        if (best["age"] != row["selected_age"] or row["selected_checkpoint"] != expected_file
                or [age["age"] for age in row["development_trace"]] != spec["training"]["checkpoint_ages"]
                or row["parameter_count"] != spec["architecture"]["parameter_count"]
                or row["train_steps"] != spec["training"]["steps"]
                or row["train_row_exposures"] != spec["training"]["steps"] * spec["training"]["batch_rows"]):
            raise ValueError("unsafe dev selection, parameter count, or exposure receipt")
        checked(directory / expected_file, row["selected_checkpoint_sha256"])
    return fit_manifest


@torch.no_grad()
def predict(src, stage, fit_dir, fit_commit, prereg):
    prepare_cpu()
    spec = config()
    commitment = study_prereg(prereg)
    selected = inspect_fit(checked(fit_dir / "manifest.json", fit_commit), spec, commitment, fit_dir)
    manifest = source_manifest(src, spec)
    readers = rows_from_source(src, manifest, "transfer-reader.jsonl")
    data = materialize(readers)
    arrays = {"ids": np.array([row["id"] for row in readers], dtype="<U64")}
    for row in selected["fit_rows"]:
        model = Head(row["cell"])
        with np.load(fit_dir / row["selected_checkpoint"], allow_pickle=False) as state:
            model.load_state_dict({key: torch.from_numpy(state[key]) for key in state.files})
        score = model(*data_for(data, row["mode"]))
        arrays[f"{row['mode']}-{row['cell']}-{row['seed']}"] = score.numpy()
    for mode in spec["architecture"]["evidence"]:
        arrays[f"{mode}-order_control"] = order_control(data, mode).numpy()
    if any(not np.isfinite(value).all() for key, value in arrays.items() if key != "ids"):
        raise ArithmeticError("nonfinite blinded transfer scores")
    stage.mkdir(mode=0o700)
    dest = stage / "scores.npz"
    np.savez(dest, **arrays)
    blind = {"protocol_sha256": PROTOCOL, "preregistration_sha256": commitment, "fit_selection_sha256": fit_commit,
             "reader_manifest_sha256": spec["source"]["generated_fixture_manifest_sha256"],
             "predictions_sha256": sha(dest.read_bytes()), "number_of_reader_rows": len(readers), "opened_transfer_truth": False}
    raw = wire(blind) + b"\n"
    with (stage / "manifest.json").open("xb") as out:
        out.write(raw)
    print("Blind transfer commitment SHA-256", sha(raw))


def fixture():
    target = "EAAAAAAAAAAAA"
    base = {"id": "0" * 64, "context": f"Entry {target} | Zola was greeted by Bera.\nEntry EBBBBBBBBBBBB | Bera greeted Zola.",
            "question": f"Which person performed the action in entry {target}?", "choices": ["Zola", "Bera"]}
    q, k, valid, marked = visible_features(base)
    assert q == [[1, 1], [1, -1]] and valid == [True, True] and marked == [True, False]
    assert k == [[[1, 1, 1], [-1, 1, 1]], [[-1, 0, 0], [1, 0, 0]]]
    mirrored = dict(base, choices=list(reversed(base["choices"])))
    both = materialize([base, mirrored])
    for cell in CELL_BITS:
        head = Head(cell)
        for mode in ("full", "marked"):
            with torch.no_grad():
                logits = head(*data_for(both, mode))
                assert torch.equal(logits, -logits.flip(0))
    assert torch.equal(order_control(both, "full"), torch.zeros(2))
    assert torch.equal(order_control(both, "marked"), torch.tensor([1.0, -1.0]))
    assert sum(p.numel() for p in Head("silu_q_silu_k").parameters()) == 384
    assert torch.equal(exposure(13, 32, 12, 8), exposure(13, 32, 12, 8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("fit", "predict", "fixture"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--preregistration", type=Path)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--fit-sha256")
    args = parser.parse_args()
    if args.phase == "fixture":
        fixture()
        print("Generated no-truth features, exact layout equivariance, order ties, and exposure fixture passed")
        return
    if not all((args.source, args.stage, args.preregistration)):
        parser.error("expected source, phase stage and commitment")
    if args.phase == "fit":
        fit(args.source, args.stage, args.preregistration)
    else:
        if not (args.fit and args.fit_sha256):
            parser.error("expected frozen fit selections")
        predict(args.source, args.stage, args.fit, args.fit_sha256, args.preregistration)


if __name__ == "__main__":
    main()
