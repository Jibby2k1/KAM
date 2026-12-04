"""Measure late shape departure of checkpoint value maps without a model or dataset."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
import json
import math
import os

import torch


STUDY = "kam-live-token-late-operator-shape-v1"
AUTHORITY_PIN = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
FIT_LAYOUT_PIN = "2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131"
TRAINING_PIN = "adde190e5f8705324d177dff4989c542899ac4e980d7c6508f773fdb4cb0479b"
ARCHIVE_PIN = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
TOKEN_MANIFEST_PIN = "e31886416ca479b42de9ccd30ee34d30037c2045ddde3aa2d192149badf9cd90"
AUTHORITY_STUDY = "kam-live-token-fit-loss-authority-v1"
ARMS, SEEDS = ("top4-linear", "top4-silu"), (731201, 731211, 731221)
AGES, LAYERS = (64, 128, 192, 256), (7, 15, 23, 31)
THRESHOLD, EARLY_SINE, CHORD_RESOLUTION, NORM_RESOLUTION = .05, 1e-3, 1e-10, 1e-10
ROUND, CPU_THREADS = 2e-11, 4
EPS = torch.finfo(torch.float64).eps
SHAPES = {
    "down": (64, 4096), "up": (4096, 64), "qkv": (192, 64),
    "out": (64, 64), "query_in": (16, 64), "query_out": (64, 16),
}


class ShapeStop(ValueError):
    """An archived identity or numerical guard leaves the comparison unresolved."""


def require(condition, message):
    if not condition:
        raise ShapeStop(message)


def digest(data):
    return sha256(data).hexdigest()


def pinned(path, expected):
    require(type(expected) is str and len(expected) == 64 and all(c in "0123456789abcdef" for c in expected),
            "a full immutable SHA-256 is required")
    data = path.read_bytes()
    require(digest(data) == expected, f"{path.name} differs from its registered bytes")
    return data


def fit_layout():
    spec = find_spec("fit_probe_layout")
    require(spec is not None and spec.origin is not None, "exact training authority validator is missing")
    pinned(Path(spec.origin), FIT_LAYOUT_PIN)
    from fit_probe_layout import train_fit
    return train_fit


def registered_fits(work, authority_path):
    authority = json.loads(pinned(authority_path, AUTHORITY_PIN))
    require(set(authority) == {"study", "fits", "training_sha256", "archive_sha256", "token_manifest_sha256"}
            and authority["study"] == AUTHORITY_STUDY and authority["training_sha256"] == TRAINING_PIN
            and authority["archive_sha256"] == ARCHIVE_PIN and authority["token_manifest_sha256"] == TOKEN_MANIFEST_PIN
            and set(authority["fits"]) == set(map(str, SEEDS)), "frozen fit authority has different sources or IDs")
    pinned(work / "training.json", TRAINING_PIN)
    validate_fit = fit_layout()
    for seed in SEEDS:
        rows = authority["fits"][str(seed)]
        require(set(rows) == set(ARMS), "the frozen authority does not carry a matched pair")
        fits = {}
        for arm in ARMS:
            expected = rows[arm]
            record = json.loads(pinned(work / f"train-{seed}-{arm}.json", expected["training_receipt_sha256"]))
            fit = validate_fit(record, seed, arm)
            require(set(expected) == {"training_receipt_sha256", "checkpoints", "exposure_sha256"}
                    and fit["identity"]["exposure_sha256"] == expected["exposure_sha256"]
                    and {str(age): pin for age, pin in fit["checkpoints"].items()} == expected["checkpoints"],
                    "registered training identity, exposure or checkpoint history changed")
            fits[arm] = (fit["identity"], expected)
        common = [{k: v for k, v in identity.items() if k != "arm"} for identity, _ in fits.values()]
        require(common[0] == common[1], "paired fits diverge in training exposure or initialization")
        yield seed, fits


def load_state(path, pin, age, identity, *, shapes=SHAPES, layers=LAYERS):
    archive = torch.load(BytesIO(pinned(path, pin)), map_location="cpu", weights_only=True)
    require(isinstance(archive, dict) and set(archive) == {"identity", "adapter", "step"}
            and type(archive["step"]) is int and archive["step"] == age and isinstance(archive["identity"], dict),
            "checkpoint metadata differs from the immutable fit envelope or age")
    # Torch preserves the original layers tuple; the authenticated JSON receipt uses an array.
    wire = dict(sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(json.dumps(archive["identity"], **wire) == json.dumps(identity, **wire),
            "checkpoint metadata differs from the immutable fit identity")
    state = archive["adapter"]
    names = {f"{slot}.{name}.weight": shape for slot in range(len(layers)) for name, shape in shapes.items()}
    require(isinstance(state, dict) and set(state) == set(names), "checkpoint tensor roster differs")
    for name, shape in names.items():
        tensor = state[name]
        require(isinstance(tensor, torch.Tensor) and tensor.shape == shape and tensor.dtype == torch.float32
                and tensor.device.type == "cpu" and bool(torch.isfinite(tensor).all()), "invalid frozen operator operand")
    return state


def value_factors(state, slot):
    down, up, out, qkv = (state[f"{slot}.{name}.weight"].double() for name in ("down", "up", "out", "qkv"))
    value = qkv.chunk(3, dim=0)[2]
    return up @ out, value @ down


def diag_norm(vector):
    return float(torch.linalg.vector_norm(vector))


def clip_round(value, lower, upper):
    require(lower - ROUND <= value <= upper + ROUND, "reported bounded quantity exceeded roundoff tolerance")
    return max(lower, min(value, upper))


def shared_cores(factors):
    """Place every operator in common thin outer bases and independently form its raw Gram."""
    require(len(factors) == len(AGES), "all four frozen operator ages are required")
    lefts, rights = zip(*factors, strict=True)
    width = lefts[0].shape[1]
    dim_in, dim_out = rights[0].shape[1], lefts[0].shape[0]
    require(1 <= width <= 64 and all(
        left.shape == (dim_out, width) and right.shape == (width, dim_in)
        and left.dtype == right.dtype == torch.float64 and left.device.type == right.device.type == "cpu"
        and bool(torch.isfinite(left).all()) and bool(torch.isfinite(right).all())
        for left, right in factors), "operator factor shape or FP64 execution changed")
    left = torch.cat(lefts, dim=1)
    right = torch.cat(rights, dim=0)
    left_r = torch.linalg.qr(left, mode="r").R
    right_r = torch.linalg.qr(right.T, mode="r").R
    cores = tuple(a @ b.T for a, b in zip(left_r.split(width, dim=1), right_r.split(width, dim=1), strict=True))

    # Each block sums the trace of (L_s.T L_t) (R_t R_s.T).
    left_products = left.T @ left
    right_products = right @ right.T
    gram = (left_products * right_products).reshape(len(AGES), width, len(AGES), width).sum(dim=(1, 3))
    return cores, gram


def shape_geometry(factors):
    cores, gram_raw = shared_cores(factors)
    norms = torch.tensor([diag_norm(core) for core in cores], dtype=torch.float64)
    require(float(norms.max()) > 0. and bool((norms > NORM_RESOLUTION * norms.max()).all()),
            "an age has an unresolved whole-value operator norm")
    normalized = torch.stack([core.flatten() / norm for core, norm in zip(cores, norms, strict=True)])
    early_first, early_second, late_first, late_second = normalized
    early_cosine = clip_round(float(torch.dot(early_first, early_second)), -1., 1.)
    orthogonal = early_second - early_cosine * early_first
    orthogonal = orthogonal - torch.dot(orthogonal, early_first) * early_first
    early_sine = diag_norm(orthogonal)
    require(early_sine > EARLY_SINE, "the early whole-value span is not reliably two-dimensional")
    narrow = orthogonal / early_sine

    change = late_second - late_first
    parallel = torch.dot(change, early_first) * early_first + torch.dot(change, narrow) * narrow
    remainder = change - parallel
    novelty, parallel_norm, chord = (diag_norm(vector) for vector in (remainder, parallel, change))
    orthogonality = max(abs(float(torch.dot(remainder, axis))) for axis in (early_first, narrow))
    pythagoras = abs(novelty**2 + parallel_norm**2 - chord**2)
    require(orthogonality <= ROUND and pythagoras <= ROUND, "projection did not satisfy its numerical invariants")

    from_cores = normalized @ normalized.T
    from_factors = gram_raw / torch.outer(norms, norms)
    gram_error = float((from_cores - from_factors).abs().max())
    require(math.isfinite(gram_error) and gram_error <= ROUND, "independent normalized Gram calculation disagrees")
    z0 = float(from_factors[0, 3] - from_factors[0, 2])
    z1 = float(from_factors[1, 3] - from_factors[1, 2])
    cosine = float(from_factors[0, 1])
    sine_sq = (1. - cosine) * (1. + cosine)
    require(sine_sq > 0., "independent Gram does not resolve the early span")
    gram_novelty_sq = (float(from_factors[3, 3] + from_factors[2, 2] - 2. * from_factors[2, 3])
                       - z0**2 - (z1 - cosine * z0)**2 / sine_sq)
    gram_residual_error = abs(gram_novelty_sq - novelty**2)
    allowance = ROUND + 128. * EPS / early_sine**2
    require(math.isfinite(gram_residual_error) and gram_residual_error <= allowance,
            "independent Gram residual does not reproduce the direct projection")
    return {
        "value_map_norms": norms.tolist(), "early_span_dimension": 2, "early_cosine": early_cosine,
        "early_sine": early_sine, "late_normalized_chord": chord, "late_early_span_component": parallel_norm,
        "late_novel_shape": novelty,
        "late_novel_energy_fraction": clip_round((novelty / chord)**2, 0., 1.) if chord > CHORD_RESOLUTION else None,
        "orthogonality_max_abs": orthogonality, "pythagoras_absolute_error": pythagoras,
        "independent_normalized_gram_max_abs_error": gram_error, "independent_gram_novel_shape_squared": gram_novelty_sq,
        "independent_gram_residual_abs_error": gram_residual_error, "independent_gram_residual_allowance": allowance,
    }


def paired_summary(fit_rows):
    require([row["seed"] for row in fit_rows] == list(SEEDS), "incomplete or reordered fixed fit pairs")
    paired = {}
    for row in fit_rows:
        require(set(row["arms"]) == set(ARMS), "missing matched arm")
        for arm in ARMS:
            require([item["layer"] for item in row["arms"][arm]["sites"]] == list(LAYERS),
                    "incomplete or reordered layer roster")
        linear, silu = (row["arms"][arm]["sites"] for arm in ARMS)
        deltas = [b["late_novel_shape"] - a["late_novel_shape"] for a, b in zip(linear, silu, strict=True)]
        paired[str(row["seed"])] = {"site_differences": dict(zip(map(str, LAYERS), deltas, strict=True)),
                                    "mean_difference": fmean(deltas)}
    differences = [row["mean_difference"] for row in paired.values()]
    mean = fmean(differences)
    all_positive = all(value > 0. for value in differences)
    return {"by_fixed_seed": paired, "mean_silu_minus_linear": mean, "target": THRESHOLD,
            "all_fixed_fit_differences_positive": all_positive,
            "selective_late_shape_departure_supported": mean >= THRESHOLD and all_positive}


@torch.inference_mode()
def run(work, authority, protocol, protocol_pin):
    pinned(protocol, protocol_pin)
    torch.set_num_threads(CPU_THREADS)
    fit_rows, checkpoint_count = [], 0
    for seed, fits in registered_fits(work, authority):
        arms = {}
        for arm in ARMS:
            identity, expected = fits[arm]
            pins = expected["checkpoints"]
            states = [load_state(work / f"adapter-{seed}-{arm}-{age}.pt", pins[str(age)], age, identity)
                      for age in AGES]
            checkpoint_count += len(states)
            sites = []
            for slot, layer in enumerate(LAYERS):
                try:
                    geometry = shape_geometry([value_factors(state, slot) for state in states])
                except ShapeStop as failure:
                    raise ShapeStop(f"fit {seed} arm {arm} layer {layer}: {failure}") from failure
                sites.append({"layer": layer, **geometry})
            arms[arm] = {"checkpoint_sha256": pins, "training_receipt_sha256": expected["training_receipt_sha256"],
                         "sites": sites}
            del states
        fit_rows.append({"seed": seed, "arms": arms})
    require(checkpoint_count == len(SEEDS) * len(ARMS) * len(AGES), "checkpoint count differs")
    return {"study": STUDY, "protocol_sha256": protocol_pin, "implementation_sha256": digest(Path(__file__).read_bytes()),
            "training_authority_sha256": AUTHORITY_PIN, "training_sha256": TRAINING_PIN,
            "archived_fit_layout_sha256": FIT_LAYOUT_PIN, "checkpoint_count": checkpoint_count,
            "ages": list(AGES), "layers": list(LAYERS), "arms": list(ARMS), "seeds": list(SEEDS),
            "cpu": {"torch": str(torch.__version__), "dtype": "float64", "threads": CPU_THREADS},
            "model_loaded": False, "outcomes_opened": False, "optimization_run": False,
            "fits": fit_rows, "primary": paired_summary(fit_rows)}


def write_once(path, payload):
    require(path.parent.is_dir(), "output parent must exist")
    with NamedTemporaryFile(dir=path.parent, prefix=".shape-") as temp:
        temp.write(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("work", "fit-authority", "protocol", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    require(not os.path.lexists(args.out), "result output already exists")
    result = run(args.work, args.fit_authority, args.protocol, args.protocol_sha256)
    write_once(args.out, result)
    print(digest(args.out.read_bytes()), args.out.name)


if __name__ == "__main__":
    main()
