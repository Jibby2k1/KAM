"""Blindly rate fixed stress readers with the archived CPU checkpoints only."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

from build_stress import LOCK, checked, sha, spec, wire

KEY = re.compile(r"E[0-9A-F]{12}")
MODES = ("full_raw", "full_guarded", "full_key_mask", "marked_key_mask")


def load_pilot(dir_, settings):
    path = dir_ / "pilot.py"
    checked(path, settings["original_lock"]["matched_pilot_code_sha256"])
    python = importlib.util.spec_from_file_location("sealed_voice_pilot", path)
    module = importlib.util.module_from_spec(python)
    sys.modules[python.name] = module
    python.loader.exec_module(module)
    return module


def precheck(path):
    raw = path.read_bytes()
    receipt = json.loads(raw)
    if receipt["protocol_sha256"] != LOCK:
        raise ValueError("frozen stress analysis protocol changed")
    for name, expected in receipt["source_sha256"].items():
        checked(Path(__file__).with_name(name), expected)
    return sha(raw)


def visible(row):
    if set(row) != {"id", "context", "question", "choices"}:
        raise ValueError("reader has an answer or generator field")
    query = row["question"].lower()
    actor = bool(re.search(r"\bperformed\b", query))
    other = bool(re.search(r"\bdirected toward\b", query))
    addresses = KEY.findall(row["question"])
    if len(addresses) != 1 or actor == other:
        raise ValueError("reader question not in frozen lexical schema")
    event, = addresses
    names = [name.lower() for name in row["choices"]]
    if len(names) != 2 or len(set(names)) != 2 or not all(re.fullmatch(r"[a-z]+", word) for word in names):
        raise ValueError("reader choice schema changed")
    q, k, include, mark, keys = [], [], [], [], []
    for line in row["context"].splitlines():
        header, sentence = line.split(" | ", 1)
        match = re.fullmatch(r"Entry (E[0-9A-F]{12})", header)
        if not match:
            raise ValueError("expected native visible entry scaffold")
        key = match[1]
        words = re.findall(r"[a-z]+", sentence.lower())
        valid = all(words.count(choice) == 1 for choice in names)
        order = (1 if words.index(names[0]) < words.index(names[1]) else -1) if valid else 0
        lexical = (int("was" in words), int("by" in words))
        q.append([1 if actor else -1, 1 if key == event else -1])
        k.append([[order, *lexical], [-order, *lexical]])
        include.append(valid)
        mark.append(key == event and valid)
        keys.append(key)
    count = keys.count(event)
    allowed = count == 1 and sum(mark) == 1 and len(keys) == len(set(keys))
    if not q or len(q) > 33 or not any(include):
        raise ValueError("stress reader outside the valid numeric tensor scope")
    return q, k, include, mark, allowed, count


def check_compatibility(original, pilot, settings):
    archive = json.loads(checked(original / "manifest.json", settings["original_lock"]["source_fixture_manifest_sha256"]))
    readings = pilot.rows_from_source(original, archive, "transfer-reader.jsonl")
    for row in readings:
        before, after = pilot.visible_features(row), visible(row)
        if before != after[:4] or not after[4] or after[5] != 1:
            raise ArithmeticError("stress lexical extension changes a previously eligible input")
    return len(readings)


def materialize(rows):
    n = len(rows)
    q = np.zeros((n, 33, 2), dtype=np.float32)
    k = np.zeros((n, 33, 2, 3), dtype=np.float32)
    mask, target = (np.zeros((n, 33), dtype=np.bool_) for _ in range(2))
    ok = np.zeros(n, dtype=bool)
    key_count = np.zeros(n, dtype=np.int8)
    for i, row in enumerate(rows):
        q_i, k_i, m_i, t_i, ok[i], key_count[i] = visible(row)
        length = len(q_i)
        q[i, :length], k[i, :length], mask[i, :length], target[i, :length] = q_i, k_i, m_i, t_i
    # An unaccepted row uses the full mask for harmless finite computation and is then set to abstention.
    target[~ok] = mask[~ok]
    return tuple(torch.from_numpy(x) for x in (q, k, mask, target)), ok, key_count



def product_oracle(data, accepted):
    q, key, include, target = data
    if not torch.equal(key[:, :, 0, 1][include], key[:, :, 0, 2][include]):
        raise ValueError("generated data no longer uses the fixed surface voice family")
    votes = q[:, :, 0] * key[:, :, 0, 0] * (1 - 2 * key[:, :, 0, 1])
    logits = (votes * target).sum(dim=1) / target.sum(dim=1)
    return np.where(accepted, logits.numpy(), 0)


def atomic_inputs():
    from itertools import product

    query, key, normalize = [], [], []
    for match, voice, role in product((False, True), (False, True), (1, -1)):
        order = -1 if voice else 1
        query.append([[role, 1 if match else -1]])
        key.append([[[order, int(voice), int(voice)], [-order, int(voice), int(voice)]]])
        normalize.append(role)
    return torch.tensor(query, dtype=torch.float32), torch.tensor(key, dtype=torch.float32), \
        torch.ones((8, 1), dtype=torch.bool), torch.tensor(normalize, dtype=torch.float32)

@torch.no_grad()
def evaluate_model(pilot, receipt, folder, data, accepted):
    key = receipt["cell"]
    model = pilot.Head(key)
    path = folder / receipt["selected_checkpoint"]
    checked(path, receipt["selected_checkpoint_sha256"])
    with np.load(path, allow_pickle=False) as weights:
        model.load_state_dict({key: torch.from_numpy(weights[key]) for key in weights.files})
    q, k, mask, target = data
    aq, ak, am, signed = atomic_inputs()
    atomic = (model(aq, ak, am) * signed).reshape(2, 2, 2).numpy()
    projected = model(q, k, target).numpy()
    one = np.where(accepted, projected, 0)
    if receipt["mode"] == "marked":
        return {"marked_key_mask": one, "atomic_marked": atomic}
    logits = model(q, k, mask).numpy()
    return {"full_raw": logits, "full_guarded": np.where(accepted, logits, 0), "full_key_mask": one, "atomic_full": atomic}


def run(source, original, pilot_dir, fit_dir, qual, qual_sha, reg, dest):
    settings = spec()
    lock = settings["original_lock"]
    prereg = precheck(reg)
    pilot = load_pilot(pilot_dir, settings)
    pilot.prepare_cpu()
    committed = json.loads(checked(qual, qual_sha))
    raw_manifest = checked(source / "manifest.json", committed["data_manifest_sha256"])
    data_manifest = json.loads(raw_manifest)
    if not committed["independent_text_and_key_validation_passed"] or committed["protocol_sha256"] != LOCK:
        raise ValueError("missing independent stress qualification")
    compatible = check_compatibility(original, pilot, settings)
    matched_orig = pilot.study_prereg(pilot_dir / "preregistration.json")
    fit = pilot.inspect_fit(checked(fit_dir / "manifest.json", lock["fit_selection_sha256"]), pilot.config(), matched_orig, fit_dir)
    meta = data_manifest["files"]["readers.jsonl"]
    rows = [json.loads(line) for line in checked(source / "readers.jsonl", meta["sha256"]).splitlines()]
    if len(rows) != meta["rows"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("stress reader count changed")
    data, accepted, key_count = materialize(rows)
    vectors = {"row_ids": np.array([r["id"] for r in rows], dtype="<U64"), "accepted": accepted, "key_count": key_count, "exact_product_oracle": product_oracle(data, accepted)}
    for receipt in fit["fit_rows"]:
        for mode, values in evaluate_model(pilot, receipt, fit_dir, data, accepted).items():
            vectors[f"{mode}|{receipt['cell']}|{receipt['seed']}"] = values
    dest.mkdir(mode=0o700)
    np.savez(dest / "scores.npz", **vectors)
    commitment = {"protocol_sha256": LOCK, "precheck_sha256": prereg, "qualification_sha256": qual_sha,
                  "data_manifest_sha256": sha(raw_manifest), "original_unchanged_fit_receipt": lock["fit_selection_sha256"],
                  "scores_sha256": sha((dest / "scores.npz").read_bytes()), "source_reader_rows": len(rows),
                  "original_compatible_reader_rows": compatible, "frozen_checkpoint_count": len(fit["fit_rows"]),
                  "opened_stress_truth_during_score": False, "trained_after_initial_study": False}
    raw = wire(commitment) + b"\n"
    (dest / "manifest.json").write_bytes(raw)
    print("Blind frozen-checkpoint stress commitment SHA-256", sha(raw))


def fixture():
    base = {"id": "a" * 64, "context": "Entry EAAAAAAAAAAAA | Tala was greeted by Bora.\nEntry EBAAAAAAAAAAA | Bora greeted Tala.",
            "choices": ["Tala", "Bora"], "question": "Which person performed the action in entry EAAAAAAAAAAAA?"}
    assert visible(base)[4:] == (True, 1)
    collision = dict(base, context=base["context"].replace("EBAAAAAAAAAAA", "EAAAAAAAAAAAA"))
    assert visible(collision)[4:] == (False, 2)
    missing = dict(base, question=base["question"].replace("EAAAAAAAAAAAA", "ECAAAAAAAAAAA"))
    assert visible(missing)[4:] == (False, 0)
    mismatch = dict(base, context=base["context"].replace("Tala was greeted by Bora", "Nora was greeted by Vara"))
    assert visible(mismatch)[4:] == (False, 1)
    near = dict(base, context=base["context"].replace("EBAAAAAAAAAAA", "EFFFFFFFFFFFF"))
    assert visible(near) == visible(base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    for name in ("stress", "original", "pilot", "fit", "qualification", "preregistration", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--qualification-sha256")
    a = parser.parse_args()
    if a.self_test:
        fixture()
        print("Generated exact/near/collision/missing/mismatch feature controls passed")
    elif all((a.stress, a.original, a.pilot, a.fit, a.qualification, a.preregistration, a.out, a.qualification_sha256)):
        run(a.stress, a.original, a.pilot, a.fit, a.qualification, a.qualification_sha256, a.preregistration, a.out)
    else:
        parser.error("expected exact fit, stress qualification and separate blind output paths")
