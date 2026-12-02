"""Shared E428 driver admission, state bindings and isolated output helpers."""

from io import BytesIO
from pathlib import Path
import stat

import numpy as np

import e424_model
from e424_io import digest, encode, need, pin, read_bytes, stage_lock, stable_json
from e424_stage import PIN_FIELDS, verify_stage as parent_lock, zip_arrays
from e428_stage import PROSPECT_SHA, verify_stage as source_lock

torch = e424_model.torch
HERE = Path(__file__).resolve().parent
DRIVER_MANIFEST = "E428_DRIVER.sha256"
PARENT_STAGE = "55e120d3d8e28044fb56ebd636bf0a0e2504e650a1535d3e1a77c66cf6fcda2d"
SOURCE_STAGE = "170c9cfc19cdc75a97f4dcc0e5b37586aedc5ca658164ebb69ce6539298719df"
NATIVE_PARENT_SELECTION = "3c377d4a8db899e66548878c9b0067ca5fa186e5fbda5f73359c0fe0a7d593d8"
NATIVE_RUNTIME = {"device_type": "cuda", "device_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                  "torch_version": "2.8.0+cu128"}
NATIVE_SCHEDULE = {"rate": .01, "age": 256, "batch": 32}
STUDY = "kam-finqa-matched-twin-loss-e428-v1"
# Qualified numeric-role receipts from isolated CPU admission job 53858861.
NATIVE_TWINS = {
    "fit": ("f8e66ef60d1d9563677bf4bb0d58d184eb1f515a13b11658efe9a31fe2848645", 384, 271, 1072),
    "tuning": ("76e71448aaaf3b78e08fec67da1eb6a55e86750bf22bfce394cbe1bbd8187a9a", 60, 46, 168),
}
BASE = "nll_only"
TWIN = "genuine_twin"
BACKGROUND = "matched_background"
AUX = (TWIN, BACKGROUND)
METHODS = (BASE, *AUX)
_SELECTED = "selected"
_STOPPED = "stopped-no-eligible-auxiliary-weight"

DRIVER_FILES = {"E424_STAGE.sha256", "E428_STAGE.sha256", "e428_driver.py", "fit_e428.py",
                "rank_e428.py", "fixture_driver_e428.py", "GENERATED_DRIVER_E428.safe.json",
                "HANDOFF_DRIVER_E428.md"}
REPORT_FIELDS = {"status", "chosen_lambda", "schedule", "runtime", "base_replay", "matched_exposure",
                 "tuning_nll_only", "tuning_grid"}
PROVENANCE_FIELDS = {"driver_sha256", "parent_selection_sha256", "fit", "tuning"}
CONSTANT_FIELDS = {"study", "protocol_sha256", "pre_fit_stage_sha256", "parent_stage_sha256",
                   "native_dev_opened", "states"}


def verify_driver(expected):
    hashes = stage_lock(HERE, DRIVER_MANIFEST, expected, DRIVER_FILES)
    need(hashes["E424_STAGE.sha256"] == PARENT_STAGE and hashes["E428_STAGE.sha256"] == SOURCE_STAGE,
         "e428-driver-ancestor-manifests")
    parent_lock(PARENT_STAGE)
    source_lock(SOURCE_STAGE)


def runtime(device):
    need(device in ("cpu", "cuda"), "e428-driver-device")
    common = {"device_type": device, "torch_version": str(torch.__version__),
              "numpy_version": np.__version__, "cuda_version": torch.version.cuda,
              "device_name": None, "cuda_capability": None}
    if device == "cuda":
        need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "e428-single-visible-cuda-device")
        prop = torch.cuda.get_device_properties(0)
        common.update(device_name=prop.name, cuda_capability=[prop.major, prop.minor])
    return common


def runtime_receipt(value):
    need(type(value) is dict and set(value) == {"device_type", "torch_version", "numpy_version", "cuda_version",
                                              "device_name", "cuda_capability"}
         and value["device_type"] in ("cpu", "cuda")
         and all(type(value[k]) is str and value[k] for k in ("torch_version", "numpy_version")),
         "e428-archived-runtime-schema")
    if value["device_type"] == "cuda":
        cap = value["cuda_capability"]
        need(type(value["cuda_version"]) is str and type(value["device_name"]) is str
             and type(cap) is list and len(cap) == 2 and all(type(n) is int and n >= 0 for n in cap),
             "e428-archived-cuda-runtime")
    else:
        need(value["device_name"] is None and value["cuda_capability"] is None, "e428-archived-cpu-runtime")


def arm_roster(cfg):
    return [(arm, seed) for arm in METHODS for seed in cfg.seeds]


def state_name(arm, seed):
    return f"{arm}-{seed}.npz"


def state_arrays(value, cfg):
    need(type(value) is dict and set(value) == {"u", "v"} and all(
        type(a) is np.ndarray and a.dtype == np.float32 and a.shape == (cfg.dimension, cfg.rank)
        and np.isfinite(a).all() for a in value.values()), "e428-state-array-schema")


def state_commit(state):
    # Fixed order and little-endian FP32 preserve signed-zero distinctions.
    return digest(b"e428-u-v-f32le\0" + state["u"].astype("<f4", copy=False).tobytes(order="C")
                  + state["v"].astype("<f4", copy=False).tobytes(order="C"))


def fp32_bits(x, y):
    return x.dtype == y.dtype == np.dtype(np.float32) and x.shape == y.shape and np.array_equal(
        x.view(np.uint32), y.view(np.uint32))


def role_pins(binding, scope):
    need(type(binding) is dict and set(binding) == {"numeric", "twin_role_receipt_sha256"}
         and pin(binding["twin_role_receipt_sha256"]), "e428-selection-pair-binding")
    numeric = binding["numeric"]
    need(type(numeric) is dict and set(numeric) == PIN_FIELDS and all(pin(p) for p in numeric.values())
         and numeric["source_safe_sha256"] == scope.source and numeric["blind_input_sha256"] == scope.wire,
         "e428-selection-numeric-role")


def read_states(path, records, cfg):
    roster = arm_roster(cfg)
    need(type(records) is list and len(records) == len(roster) and path.is_dir() and not path.is_symlink()
         and stat.S_IMODE(path.stat().st_mode) == 0o700
         and {f.name for f in path.iterdir()} == {state_name(*r) for r in roster}, "e428-state-roster")
    states = {}
    for row, (arm, seed) in zip(records, roster, strict=True):
        name = state_name(arm, seed)
        need(type(row) is dict and set(row) == {"arm", "seed", "filename", "state_sha256", "array_sha256"}
             and row["arm"] == arm and row["seed"] == seed and row["filename"] == name,
             "e428-state-receipt-schema")
        raw = read_bytes(path / name, row["state_sha256"], 2 * 1024**2)
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            need(len(z.files) == 2 and set(z.files) == {"u", "v"}, "e428-checkpoint-file-keys")
            state = {field: z[field] for field in z.files}
        state_arrays(state, cfg)
        need(state_commit(state) == row["array_sha256"], "e428-checkpoint-arrays-digest")
        states[arm, seed] = state
    return states


def encode_rank(arrays):
    return zip_arrays(arrays)
