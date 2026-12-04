"""Numerical core for an admitted live-token suffix. Custody and launches live outside this module."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile

import torch


ARCHIVE_STEP = 256
FINAL_STEP = 512
SAVE_STEPS = (320, 384, 448, 512)
BATCH_SHAPE = (8, 513)
TOKEN_LIMIT = 128256
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
KL_WEIGHT, CLIP_NORM = .5, 1.
PEAK_LR = 8e-5
# The serialized cosine endpoint is one ULP above the literal 8e-6.
TERMINAL_LR_WORD = "3ee0c6f7a0b5ed8e"
TERMINAL_LR = struct.unpack(">d", bytes.fromhex(TERMINAL_LR_WORD))[0]
OPT_FIELDS = ("step", "exp_avg", "exp_avg_sq")
EXPOSURE_STUDY = "kam-live-token-suffix-batch-exposure-v1"
CHECKPOINT_STUDY = "kam-live-token-suffix-checkpoint-v1"
BOUND_PARENT = "_kam_live_token_suffix_binding"


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def pinned(word):
    return type(word) is str and re.fullmatch(r"[a-f0-9]{64}", word) is not None


def exact(record, fields):
    return isinstance(record, dict) and set(record) == set(fields)


def float_word(value):
    require(type(value) is float and math.isfinite(value), "the serialized optimizer scalar must be finite binary64")
    return struct.pack(">d", value).hex()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Binding:
    seed: int
    arm: str
    parent_restart_sha256: str
    parent_adapter_sha256: str
    parent_exposure_sha256: str
    suffix_manifest_sha256: str

    def __post_init__(self):
        require(type(self.seed) is int and self.seed in SEEDS and self.arm in ARMS
                and all(pinned(digest) for digest in (self.parent_restart_sha256, self.parent_adapter_sha256,
                                                      self.parent_exposure_sha256, self.suffix_manifest_sha256)),
                "a matched fit, unchanged archive and independently sealed suffix exposure are required")


@dataclass(frozen=True)
class Exposure:
    manifest_sha256: str
    suffix_plan_sha256: str
    suffix_packed_words_sha256: str
    batch_sha256: tuple

    def __post_init__(self):
        require(all(pinned(pin) for pin in (self.manifest_sha256, self.suffix_plan_sha256, self.suffix_packed_words_sha256))
                and type(self.batch_sha256) is tuple and len(self.batch_sha256) == FINAL_STEP - ARCHIVE_STEP
                and all(pinned(pin) for pin in self.batch_sha256), "invalid fixed suffix exposure")
        authenticate(exposure_bytes(self.suffix_plan_sha256, self.suffix_packed_words_sha256, self.batch_sha256),
                     self.manifest_sha256)

    @classmethod
    def read(cls, raw, binding):
        authenticate(raw, binding.suffix_manifest_sha256)
        def unique(pairs):
            mapping = dict(pairs)
            require(len(mapping) == len(pairs), "duplicate entry in the sealed suffix manifest")
            return mapping
        record = json.loads(raw, object_pairs_hook=unique)
        require(exact(record, ("study", "shape", "suffix_plan_sha256", "suffix_packed_words_sha256", "batch_sha256"))
                and record["study"] == EXPOSURE_STUDY and record["shape"] == [FINAL_STEP-ARCHIVE_STEP, *BATCH_SHAPE]
                and isinstance(record["batch_sha256"], list), "wrong canonical suffix manifest geometry")
        return cls(binding.suffix_manifest_sha256, record["suffix_plan_sha256"], record["suffix_packed_words_sha256"],
                   tuple(record["batch_sha256"]))

    def expected_batch(self, global_step):
        return self.batch_sha256[step_index(global_step)]


def exposure_bytes(plan_pin, packed_pin, batch_pins):
    manifest = {"study": EXPOSURE_STUDY, "shape": [FINAL_STEP-ARCHIVE_STEP, *BATCH_SHAPE],
                "suffix_plan_sha256": plan_pin, "suffix_packed_words_sha256": packed_pin,
                "batch_sha256": list(batch_pins)}
    return (canonical(manifest) + "\n").encode("ascii")


@dataclass(frozen=True)
class Update:
    global_step: int
    kl_phase: int
    packed_sha256: str
    losses_and_clip: tuple
    preclip: tuple | None
    adapter: dict | None
    optimizer: dict | None
    rng_unchanged: bool | None


def authenticate(raw, expected):
    require(type(raw) is bytes and pinned(expected) and sha256(raw).hexdigest() == expected,
            "sealed input bytes differ from their independent SHA-256")


def step_index(global_step):
    require(type(global_step) is int and ARCHIVE_STEP < global_step <= FINAL_STEP, "step is outside the declared suffix")
    return global_step - ARCHIVE_STEP - 1


def kl_phase(global_step):
    step_index(global_step)
    return (global_step - 1) % 4


def packed_digest(packed):
    require(isinstance(packed, torch.Tensor) and packed.dtype == torch.int64 and tuple(packed.shape) == BATCH_SHAPE,
            "the original int64 domain-major 8 by 513 batch is required")
    words = packed.detach().to("cpu").contiguous().numpy()
    require(int(words.min()) >= 0 and int(words.max()) < TOKEN_LIMIT, "native token word lies outside the frozen vocabulary")
    return sha256(words.astype("<u4").tobytes(order="C")).hexdigest()


def require_v3_policy(workspace_at_start):
    """Check the launcher-provided pre-import workspace and current strict flags."""
    require(workspace_at_start == ":4096:8" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == workspace_at_start
            and torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
            and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark,
            "the sealed strict V3 deterministic numerical policy differs")


def tensor_cpu(value):
    return value.detach().to("cpu", copy=True).contiguous()


def same_words(left, right):
    return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor) and left.shape == right.shape
            and left.dtype == right.dtype and left.device.type == right.device.type == "cpu"
            and torch.equal(left.detach().reshape(-1).contiguous().view(torch.uint8),
                            right.detach().reshape(-1).contiguous().view(torch.uint8)))


def same_adapter(left, right):
    return tuple(left) == tuple(right) and all(same_words(left[key], right[key]) for key in left)


def same_optimizer(left, right):
    return (exact(left, ("param_groups", "state")) and exact(right, ("param_groups", "state"))
            and canonical(left["param_groups"]) == canonical(right["param_groups"])
            and exact(left["state"], right["state"]) and all(exact(left["state"][i], OPT_FIELDS)
                and exact(right["state"][i], OPT_FIELDS) and all(same_words(left["state"][i][key], right["state"][i][key])
                    for key in OPT_FIELDS) for i in left["state"]))


def make_optimizer(modules):
    return torch.optim.AdamW(list(modules.parameters()), lr=PEAK_LR, weight_decay=.01, fused=True)


def ordered_params(modules, optimizer):
    named = tuple(modules.named_parameters())
    require(type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups) == 1 and named
            and [id(p) for _, p in named] == [id(p) for p in optimizer.param_groups[0]["params"]]
            and tuple(modules.state_dict()) == tuple(name for name, _ in named)
            and all(p.requires_grad and p.dtype == torch.float32 for _, p in named),
            "native AdamW and adapter parameter registration differ")
    return named


def verify_group(group, count):
    flags = {"amsgrad": False, "maximize": False, "foreach": None, "capturable": False, "differentiable": False,
             "fused": True, "decoupled_weight_decay": True}
    require(exact(group, (*flags, "lr", "eps", "weight_decay", "betas", "params"))
            and all(group[name] is value for name, value in flags.items())
            and type(group["params"]) is list and all(type(index) is int for index in group["params"])
            and group["params"] == list(range(count)), "the original fused AdamW group or parameter order differs")
    require(float_word(group["lr"]) == TERMINAL_LR_WORD and float_word(group["eps"]) == float_word(1e-8)
            and float_word(group["weight_decay"]) == float_word(.01)
            and type(group["betas"]) is tuple and len(group["betas"]) == 2
            and all(float_word(a) == float_word(b) for a, b in zip(group["betas"], (.9, .999), strict=True)),
            "serialized terminal learning-rate or AdamW hyperparameter words differ")


def check_counters(optimizer, params, step):
    counters = []
    for param in params:
        value = optimizer.state.get(param, {}).get("step")
        require(isinstance(value, torch.Tensor) and value.ndim == 0 and value.dtype == torch.float32
                and value.device == param.device, "the fused AdamW counter is not the original FP32 scalar on its parameter device")
        counters.append(value)
    actual = torch.stack(counters)
    require(torch.equal(actual, torch.full_like(actual, float(step))), "the suffix global step does not match every AdamW counter")


def verify_snapshot(adapter, moments, named, step):
    require(isinstance(adapter, dict) and tuple(adapter) == tuple(name for name, _ in named)
            and exact(moments, ("param_groups", "state")) and type(moments["param_groups"]) is list
            and len(moments["param_groups"]) == 1 and exact(moments["state"], range(len(named)))
            and all(type(index) is int for index in moments["state"]), "sealed weights or AdamW slot roster differ")
    verify_group(moments["param_groups"][0], len(named))

    def shape(value, expected):
        return (isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.float32
                and tuple(value.shape) == tuple(expected) and value.layout == torch.strided and value.is_contiguous()
                and value.storage_offset() == 0 and bool(torch.isfinite(value).all()))

    storage = []
    for index, (name, parameter) in enumerate(named):
        values = moments["state"][index]
        require(shape(adapter[name], parameter.shape) and exact(values, OPT_FIELDS) and shape(values["step"], ())
                and same_words(values["step"], torch.tensor(float(step), dtype=torch.float32))
                and all(shape(values[key], parameter.shape) for key in OPT_FIELDS[1:])
                and bool((values["exp_avg_sq"] >= 0.).all()), "sealed adapter or AdamW snapshot words or counters differ")
        storage.extend((adapter[name], *(values[field] for field in OPT_FIELDS)))
    ranges = sorted((x.data_ptr(), x.data_ptr() + x.numel() * x.element_size()) for x in storage)
    require(all(left[1] <= right[0] for left, right in zip(ranges[:-1], ranges[1:], strict=True)),
            "sealed adapter or AdamW entries overlap storage")


def capture(modules, optimizer, completed_step):
    named = ordered_params(modules, optimizer)
    check_counters(optimizer, [p for _, p in named], completed_step)
    state = optimizer.state_dict()
    require(all(exact(row, OPT_FIELDS) for row in state["state"].values()), "unrecognized AdamW state")
    for index, (_, param) in enumerate(named):
        require(all(state["state"][index][field].device == param.device for field in OPT_FIELDS),
                "native fitted moments left their parameter device")
    adapter = {name: tensor_cpu(value) for name, value in modules.state_dict().items()}
    moments = {"param_groups": deepcopy(state["param_groups"]),
               "state": {index: {key: tensor_cpu(value) for key, value in row.items()}
                         for index, row in state["state"].items()}}
    verify_snapshot(adapter, moments, named, completed_step)
    return adapter, moments


def restore_state(modules, optimizer, adapter, moments, completed_step):
    named = ordered_params(modules, optimizer)
    verify_snapshot(adapter, moments, named, completed_step)
    modules.load_state_dict(adapter, strict=True)
    optimizer.load_state_dict(moments)
    restored_adapter, restored_moments = capture(modules, optimizer, completed_step)
    require(same_adapter(restored_adapter, adapter) and same_optimizer(restored_moments, moments),
            "native checkpoint restore changed adapter or optimizer words")


def read_torch(raw, pin):
    authenticate(raw, pin)
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def check_binding(optimizer, binding, *, new=False):
    original = getattr(optimizer, BOUND_PARENT, None)
    require(original == binding or (new and original is None),
            "this live AdamW instance was not authenticated under the same suffix parent binding")


def restore_parent(modules, optimizer, restart_raw, snapshot_raw, binding):
    check_binding(optimizer, binding, new=True)
    restart = read_torch(restart_raw, binding.parent_restart_sha256)
    snapshot = read_torch(snapshot_raw, binding.parent_adapter_sha256)
    require(exact(restart, ("identity", "adapter", "optimizer", "step", "train_seconds", "history"))
            and exact(snapshot, ("identity", "adapter", "step")) and type(restart["step"]) is int
            and type(snapshot["step"]) is int and restart["step"] == snapshot["step"] == ARCHIVE_STEP
            and isinstance(restart["identity"], dict) and canonical(restart["identity"]) == canonical(snapshot["identity"])
            and restart["identity"].get("seed") == binding.seed and restart["identity"].get("arm") == binding.arm
            and restart["identity"].get("exposure_sha256") == binding.parent_exposure_sha256
            and isinstance(restart["adapter"], dict) and isinstance(snapshot["adapter"], dict)
            and same_adapter(restart["adapter"], snapshot["adapter"]), "step-256 archived parent identity, exposure or snapshot differs")
    restore_state(modules, optimizer, restart["adapter"], restart["optimizer"], ARCHIVE_STEP)
    setattr(optimizer, BOUND_PARENT, binding)
    return ARCHIVE_STEP


def rng_words(device):
    current = (torch.get_rng_state().clone(),)
    return current + (torch.cuda.get_rng_state(device).cpu().clone(),) if device.type == "cuda" else current


def native_update(model, stack, optimizer, packed, *, global_step, binding, exposure, last_layer,
                  reuse_prefix, losses, trace=False):
    phase = kl_phase(global_step)
    check_binding(optimizer, binding)
    require(exposure.manifest_sha256 == binding.suffix_manifest_sha256, "the current exposure does not match the checkpoint parent binding")
    packed_sha = packed_digest(packed)
    require(packed_sha == exposure.expected_batch(global_step), "packed words differ at the requested global suffix offset")
    named = ordered_params(stack.modules, optimizer)
    params = [param for _, param in named]
    require(all(param.device == packed.device for param in params), "the packed batch and fused adapter must share the registered device")
    verify_group(optimizer.state_dict()["param_groups"][0], len(named))
    check_counters(optimizer, params, global_step-1)
    original_rng = rng_words(packed.device) if trace else None
    optimizer.zero_grad(set_to_none=True)
    with reuse_prefix(model, stack, last_layer):
        ce, kl = losses(model, stack, packed, KL_WEIGHT, phase)
    combined = ce + KL_WEIGHT * kl
    combined.backward()
    preclip_device = None
    if trace:
        require(all(isinstance(param.grad, torch.Tensor) and param.grad.device == param.device
                    and param.grad.shape == param.shape and param.grad.dtype == torch.float32
                    for param in params), "a registered FP32 pre-clip gradient is absent")
        preclip_device = tuple(param.grad.detach().clone(memory_format=torch.preserve_format) for param in params)
    clip = torch.nn.utils.clip_grad_norm_(params, CLIP_NORM, error_if_nonfinite=True)
    optimizer.step()
    check_counters(optimizer, params, global_step)
    values = (ce, kl, combined, clip)
    if not trace:
        return Update(global_step, phase, packed_sha, tuple(value.detach() for value in values), None, None, None, None)
    require(all(value.ndim == 0 and value.dtype in (torch.float32, torch.bfloat16) and bool(torch.isfinite(value))
                for value in values), "native loss or clipping-norm word is invalid")
    rng_same = all(same_words(a, b) for a, b in zip(original_rng, rng_words(packed.device), strict=True))
    require(rng_same, "the strict update consumed a default CPU or device RNG stream")
    adapter, moments = capture(stack.modules, optimizer, global_step)
    return Update(global_step, phase, packed_sha, tuple(tensor_cpu(value) for value in values),
                  tuple(tensor_cpu(value) for value in preclip_device), adapter, moments, rng_same)


def checkpoint_bytes(modules, optimizer, binding, completed_step):
    step_index(completed_step)
    check_binding(optimizer, binding)
    adapter, moments = capture(modules, optimizer, completed_step)
    state = {"study": CHECKPOINT_STUDY, "binding": asdict(binding), "completed_global_step": completed_step,
             "next_suffix_offset": completed_step - ARCHIVE_STEP, "terminal_lr_word": TERMINAL_LR_WORD,
             "adapter": adapter, "optimizer": moments}
    stream = BytesIO()
    torch.save(state, stream)
    return stream.getvalue()


def restore_checkpoint(modules, optimizer, raw, pin, binding, *, expected_step):
    check_binding(optimizer, binding, new=True)
    offset = step_index(expected_step) + 1
    payload = read_torch(raw, pin)
    metadata = {"study": CHECKPOINT_STUDY, "binding": asdict(binding), "completed_global_step": expected_step,
                "next_suffix_offset": offset, "terminal_lr_word": TERMINAL_LR_WORD}
    require(exact(payload, (*metadata, "adapter", "optimizer"))
            and all(canonical(payload[key]) == canonical(value) for key, value in metadata.items()),
            "saved suffix parent, exposure, terminal word or next offset differs")
    restore_state(modules, optimizer, payload["adapter"], payload["optimizer"], expected_step)
    setattr(optimizer, BOUND_PARENT, binding)
    return expected_step


def publish_checkpoint(path, modules, optimizer, binding, completed_step):
    require(completed_step in SAVE_STEPS, "only the registered continuation save ages may be published")
    path = Path(path)
    raw = checkpoint_bytes(modules, optimizer, binding, completed_step)
    with NamedTemporaryFile(prefix=".continuation-checkpoint-", dir=path.parent) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    return sha256(raw).hexdigest()


def compare_updates(first, second):
    require((first.global_step, first.kl_phase, first.packed_sha256) == (second.global_step, second.kl_phase, second.packed_sha256)
            and first.rng_unchanged is True and second.rng_unchanged is True
            and all(result.preclip is not None and result.adapter is not None and result.optimizer is not None
                    and len(result.losses_and_clip) == 4 and len(result.preclip) == len(result.adapter)
                    for result in (first, second)), "strict duplicate comparison requires the same fully traced step and exposure")
    require(all(same_words(a, b) for a, b in zip(first.losses_and_clip, second.losses_and_clip, strict=True)),
            "strict duplicate forward or clipping words differ")
    require(all(same_words(a, b) for a, b in zip(first.preclip, second.preclip, strict=True)),
            "strict duplicate pre-clipping gradient words differ")
    require(same_adapter(first.adapter, second.adapter) and same_optimizer(first.optimizer, second.optimizer),
            "strict duplicate adapter or AdamW state words differ")


def compare_first_four(first, second):
    expected = tuple(range(ARCHIVE_STEP + 1, ARCHIVE_STEP + 5))
    require(tuple(step.global_step for step in first) == tuple(step.global_step for step in second) == expected
            and tuple(step.kl_phase for step in first) == tuple(step.kl_phase for step in second) == (0, 1, 2, 3),
            "the exact first four global steps and all four KL phases are required")
    for a, b in zip(first, second, strict=True):
        compare_updates(a, b)
