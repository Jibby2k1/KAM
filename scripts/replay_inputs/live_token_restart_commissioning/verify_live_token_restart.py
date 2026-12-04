"""Authenticate and structurally validate the six archived live-token AdamW restarts on CPU."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from tempfile import NamedTemporaryFile

import torch


STUDY = "kam-live-token-matched-age256-restart-commissioning-v1"
AUTHORITY_STUDY = "kam-live-token-fit-loss-authority-v1"
AUTHORITY = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
ARCHIVE = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
TRAINING = "adde190e5f8705324d177dff4989c542899ac4e980d7c6508f773fdb4cb0479b"
CORPUS = "e31886416ca479b42de9ccd30ee34d30037c2045ddde3aa2d192149badf9cd90"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "uf-hpg-2024-04-19"
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
TRAIN_TORCH, TRAIN_CUDA = "2.8.0+cu128", "12.8"
SEEDS, ARMS = (731201, 731211, 731221), ("top4-linear", "top4-silu")
AGES, LAYERS = (64, 128, 192, 256), (7, 15, 23, 31)
FITS = tuple(product(SEEDS, ARMS))
AGE = AGES[-1]
HIDDEN, WIDTH, QUERY_BOTTLENECK = 4096, 64, 16
PEAK_LR = 8e-5
TERMINAL_PROGRESS = (AGE - 16) / (AGE - 16)
TERMINAL_LR = PEAK_LR * min(AGE / 16, 1) * (.1 + .45 * (1 + math.cos(math.pi * TERMINAL_PROGRESS)))
HEX = re.compile(r"[0-9a-f]{64}\Z")
KINDS = ("step", "exp_avg", "exp_avg_sq")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def exact_keys(value, order):
    return isinstance(value, dict) and set(value) == set(order)


def pin(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def equal_tree(a, b):
    # Raw torch metadata contains tuples where the authorized training JSON has arrays.
    return canon(a) == canon(b)


def docket(seal):
    expect = {"study": AUTHORITY_STUDY, "archive_sha256": ARCHIVE, "training_sha256": TRAINING,
              "token_manifest_sha256": CORPUS}
    require(exact_keys(seal, (*expect, "fits")) and all(seal[name] == value for name, value in expect.items())
            and exact_keys(seal["fits"], map(str, SEEDS)), "the original fit authority differs")
    for seed in SEEDS:
        arms = seal["fits"][str(seed)]
        require(exact_keys(arms, ARMS), "the two archived learning arms are missing")
        for arm in ARMS:
            item = arms[arm]
            require(exact_keys(item, ("checkpoints", "exposure_sha256", "training_receipt_sha256"))
                    and all(pin(item[name]) for name in ("exposure_sha256", "training_receipt_sha256"))
                    and exact_keys(item["checkpoints"], map(str, AGES)) and all(map(pin, item["checkpoints"].values())),
                    "an archived fit or four checkpoint commitments are missing")
        require(arms[ARMS[0]]["exposure_sha256"] == arms[ARMS[1]]["exposure_sha256"],
                "matched arms have different archived exposures")
    return seal["fits"]


def stable_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_bytes(path, wanted=None, *, limit=1024**2, owner_only=False):
    require(wanted is None or pin(wanted), "invalid independent SHA-256 commitment")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit,
                "checkpoint input is not an ordinary file of the expected size")
        # Preserve legacy trial permissions. The owner-only output never stores the read bytes.
        require(not owner_only or info.st_uid == os.geteuid(), "legacy restart is not owned by the executing user")
        data = handle.read(info.st_size + 1)
        require(len(data) == info.st_size and stable_identity(os.fstat(handle.fileno())) == stable_identity(info),
                "the examined artifact changed during reading")
    observed = sha256(data).hexdigest()
    require(wanted is None or observed == wanted, "artifact bytes fail the exact independent commitment")
    return data, observed


def parameters(hidden=HIDDEN, width=WIDTH, bottleneck=QUERY_BOTTLENECK, sites=len(LAYERS)):
    """Registration order of LiveTokenStack.modules.parameters and its tensor state_dict."""
    maps = (
        ("down", (width, hidden)), ("up", (hidden, width)), ("qkv", (3 * width, width)), ("out", (width, width)),
        ("query_in", (bottleneck, width)), ("query_out", (width, bottleneck)),
    )
    return tuple((f"{site}.{name}.weight", shape) for site in range(sites) for name, shape in maps)


def bytes64(number):
    require(type(number) is float and math.isfinite(number), "serialized schedule/group scalar is not a finite Python float")
    return struct.pack(">d", number)


def floats_identical(observed, expected):
    return bytes64(observed) == bytes64(expected)


def numpy_words(tensor):
    return tensor.detach().numpy().tobytes(order="C")


def fp32(tensor, shape):
    return type(tensor) is torch.Tensor and tensor.device.type == "cpu" and tensor.dtype == torch.float32 and (
        tuple(tensor.shape) == shape and tensor.layout == torch.strided and tensor.is_contiguous()
        and tensor.storage_offset() == 0 and bool(torch.isfinite(tensor).all())
    )


def check_storage_disjoint(tensors):
    regions = sorted((value.data_ptr(), value.data_ptr() + value.numel() * value.element_size()) for value in tensors)
    require(all(left[1] <= right[0] for left, right in zip(regions, regions[1:])),
            "distinct serialized tensor entries overlap storage")


def check_adapter(adapter, layout):
    require(isinstance(adapter, dict) and tuple(adapter) == tuple(name for name, _ in layout),
            "adapter parameter names or registration order differs from the original live-token stack")
    digest = sha256()
    for name, shape in layout:
        item = adapter[name]
        require(fp32(item, shape), "adapter weights have a different shape, dtype, storage or nonfinite word")
        digest.update(name.encode() + numpy_words(item))
    check_storage_disjoint(adapter.values())
    return digest.hexdigest()


def verify_train_metadata(training, seed, arm, authority, *, total=2_170_880):
    fixed = {"protocol_sha256": TRAINING, "model": MODEL, "revision": REVISION, "seed": seed, "arm": arm,
             "layers": list(LAYERS), "exposure_sha256": authority["exposure_sha256"], "parameters": total,
             "tokens_per_step": 4096, "gpu": GPU, "torch": TRAIN_TORCH, "cuda": TRAIN_CUDA}
    require(exact_keys(training, ("identity", "history", "peak_gpu_bytes")), "native training receipt envelope differs")
    identity = training["identity"]
    require(exact_keys(identity, (*fixed, "initial_sha256", "model_fingerprints"))
            and all(equal_tree(identity[name], value) for name, value in fixed.items())
            and pin(identity["initial_sha256"]) and type(identity["model_fingerprints"]) is str
            and bool(identity["model_fingerprints"]) and type(training["peak_gpu_bytes"]) is int and training["peak_gpu_bytes"] > 0,
            "archived live-token training identity or resource record differs")
    history = training["history"]
    require(type(history) is list and len(history) == len(AGES), "original training history does not cover all four ages")
    elapsed = 0.
    for age, row in zip(AGES, history, strict=True):
        require(exact_keys(row, ("step", "train_seconds", "train_ce", "train_kl", "adapter_sha256"))
                and type(row["step"]) is int and row["step"] == age
                and row["adapter_sha256"] == authority["checkpoints"][str(age)]
                and all(type(row[k]) is float and math.isfinite(row[k]) for k in ("train_seconds", "train_ce", "train_kl"))
                and row["train_seconds"] > elapsed and row["train_ce"] >= 0.,
                "history counters, losses, clock or archived checkpoint hashes differ")
        elapsed = row["train_seconds"]
    return identity, history


def verify_group(group, layout):
    flags = {"amsgrad": False, "maximize": False, "foreach": None, "capturable": False, "differentiable": False,
             "fused": True, "decoupled_weight_decay": True}
    numbers = {"lr": TERMINAL_LR, "eps": 1e-8, "weight_decay": .01}
    require(exact_keys(group, (*flags, *numbers, "betas", "params"))
            and all(group[name] is value for name, value in flags.items()),
            "the original PyTorch 2.8 fused AdamW group options differ")
    require(floats_identical(group["lr"], TERMINAL_LR), "terminal learning-rate bits differ from the original schedule")
    require(all(floats_identical(group[name], value) for name, value in numbers.items() if name != "lr")
            and type(group["betas"]) is tuple and len(group["betas"]) == 2
            and all(floats_identical(a, b) for a, b in zip(group["betas"], (.9, .999), strict=True)),
            "a registered AdamW hyperparameter differs")
    entries = group["params"]
    require(type(entries) is list and all(type(i) is int for i in entries) and entries == list(range(len(layout))),
            "optimizer param-group indices are missing, duplicated or permuted")


def verify_optimizer(optimizer, layout, adapter):
    require(exact_keys(optimizer, ("param_groups", "state")) and type(optimizer["param_groups"]) is list
            and len(optimizer["param_groups"]) == 1, "the original single AdamW group is required")
    group, moments = optimizer["param_groups"][0], optimizer["state"]
    verify_group(group, layout)
    require(exact_keys(moments, range(len(layout))) and all(type(name) is int for name in moments),
            "optimizer does not carry a moment slot for each registered parameter")
    digest = sha256(canon(group))
    tensors = list(adapter.values())
    for index, (name, shape) in enumerate(layout):
        entry = moments[index]
        require(exact_keys(entry, KINDS) and fp32(entry["step"], ())
                and numpy_words(entry["step"]) == struct.pack("<f", AGE),
                "per-parameter native AdamW scalar step differs from 256")
        require(fp32(entry["exp_avg"], shape) and fp32(entry["exp_avg_sq"], shape)
                and bool((entry["exp_avg_sq"] >= 0.).all()), "AdamW moments have wrong shapes, nonfinite words or negative square mass")
        digest.update(canon((index, name, shape)))
        for kind in KINDS:
            digest.update(kind.encode() + numpy_words(entry[kind]))
            tensors.append(entry[kind])
    check_storage_disjoint(tensors)
    return digest.hexdigest()


def check_restart(restart, snapshot, training, seed, arm, authority, layout):
    ident, history = verify_train_metadata(training, seed, arm, authority, total=sum(math.prod(shape) for _, shape in layout))
    require(exact_keys(snapshot, ("identity", "adapter", "step")) and exact_keys(
        restart, ("identity", "adapter", "optimizer", "step", "train_seconds", "history")),
        "restart payload or independent adapter snapshot has unexpected fields")
    require(all(type(record["step"]) is int and record["step"] == AGE and equal_tree(record["identity"], ident)
                for record in (restart, snapshot)), "restart and independent weights must share the exact age-256 fit identity")
    require(equal_tree(restart["history"], history) and floats_identical(restart["train_seconds"], history[-1]["train_seconds"]),
            "restart history or terminal train time does not reproduce the authorized fit receipt")
    snapshot_adapter, restart_adapter = snapshot["adapter"], restart["adapter"]
    reference = check_adapter(snapshot_adapter, layout)
    observed = check_adapter(restart_adapter, layout)
    require(observed == reference and all(numpy_words(snapshot_adapter[name]) == numpy_words(restart_adapter[name]) for name, _ in layout),
            "the restart parameter words differ from the independent admitted checkpoint")
    moment_hash = verify_optimizer(restart["optimizer"], layout, restart_adapter)
    return {"adapter_fingerprint_sha256": observed, "current_adamw_state_fingerprint_sha256": moment_hash,
            "parameter_registration_map_sha256": sha256(canon(layout)).hexdigest(),
            "weights_match_independent_snapshot_exactly": True, "snapshot_and_restart_identities_exact": True,
            "history_matches_authoritative_training_receipt": True,
            "parameter_order_and_moment_shapes_admitted": True, "all_native_adamw_steps_match": True,
            "fused_adamw_hyperparameters_and_terminal_lr_exact": True,
            "optimizer_words_finite_and_second_moments_nonnegative": True}


def parse_restart_pins(arguments):
    if arguments is None:
        return {}
    result = {}
    for seed_text, arm, digest in arguments:
        require(seed_text in set(map(str, SEEDS)) and arm in ARMS and pin(digest), "invalid independent restart file pin")
        state = int(seed_text), arm
        require(state not in result, "an independently pinned restart repeats a fit")
        result[state] = digest
    require(set(result) == set(FITS), "either all six current restart pin commitments or none are required")
    return result


def load_payload(raw):
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def audit_work(work, authority_path, restart_pins):
    torch.set_num_threads(1)
    authority = docket(json.loads(read_bytes(authority_path, AUTHORITY)[0]))
    _, train_pin = read_bytes(work / "training.json", TRAINING)
    layout = parameters()
    reports, identities = {}, {}
    for seed, arm in FITS:
        name = f"{seed}-{arm}"
        fit = authority[str(seed)][arm]
        train_raw, fit_pin = read_bytes(work / f"train-{name}.json", fit["training_receipt_sha256"])
        snapshot_raw, snapshot_pin = read_bytes(work / f"adapter-{name}-{AGE}.pt", fit["checkpoints"][str(AGE)], limit=16 * 1024**2)
        restart_raw, restart_pin = read_bytes(work / f"restart-{name}.pt", restart_pins.get((seed, arm)),
                                             limit=64 * 1024**2, owner_only=True)
        record = json.loads(train_raw)
        reports[name] = {
            "seed": seed, "arm": arm, "training_receipt_sha256": fit_pin, "archived_snapshot_sha256": snapshot_pin,
            "examined_restart_file_sha256": restart_pin,
            **check_restart(load_payload(restart_raw), load_payload(snapshot_raw), record, seed, arm, fit, layout),
        }
        identities[seed, arm] = {k: value for k, value in record["identity"].items() if k != "arm"}
    require(all(equal_tree(identities[seed, ARMS[0]], identities[seed, ARMS[1]]) for seed in SEEDS),
            "original paired exposure, initialization or runtime differs between fitted arms")
    return {
        "study": STUDY, "age": AGE, "fit_authority_sha256": AUTHORITY, "original_training_spec_sha256": train_pin,
        "archived_training_token_manifest_sha256": CORPUS, "fixed_fits": len(FITS), "native_parameters_per_fit": len(layout),
        "terminal_lr_ieee754_binary64_big_endian_hex": bytes64(TERMINAL_LR).hex(), "restart_fits": reports,
        "current_restart_file_pins_supplied": bool(restart_pins), "all_restarts_structurally_admitted": True,
        "paired_original_training_identities_match": True,
        "historical_optimizer_identity_independently_attested": False, "rng_state_saved_in_restart": False,
        "native_next_step_determinism_checked": False, "native_model_loaded": False,
        "training_continuation_run": False, "raw_parameter_or_optimizer_words_exported": False,
    }


def write_receipt(path, body):
    info = path.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "receipt must go in an ordinary owner-only directory")
    require(not os.path.lexists(path), "the commissioning receipt already exists")
    raw = canon(body)
    with NamedTemporaryFile(prefix=".restart-verify-", dir=path.parent) as sandbox_copy:
        sandbox_copy.write(raw)
        sandbox_copy.flush()
        os.fsync(sandbox_copy.fileno())
        os.link(sandbox_copy.name, path)
    return sha256(raw).hexdigest()


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("work", "fit-authority", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--restart-pin", nargs=3, action="append", metavar=("SEED", "ARM", "SHA256"))
    args = cli.parse_args()
    try:
        body = audit_work(args.work, args.fit_authority, parse_restart_pins(args.restart_pin))
        print(write_receipt(args.out, body), args.out.name)
    except ValueError as error:
        cli.exit(1, f"Restart commissioning stopped: {error}\n")
    except Exception as error:
        cli.exit(1, f"Restart commissioning stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
