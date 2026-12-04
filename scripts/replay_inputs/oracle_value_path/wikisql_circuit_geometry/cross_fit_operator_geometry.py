"""Compare authenticated WikiSQL adapter OV updates without materializing full operators."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from itertools import permutations
import json
from pathlib import Path
from statistics import mean, median
import sys

import torch


SIBLING_MODULES = Path(__file__).resolve().parent.parent / "wikisql_residual_patch"
if SIBLING_MODULES.is_dir():
    sys.path.append(str(SIBLING_MODULES))

import parameter_geometry as geometry
import parameter_geometry_cpu as checkpoint


SCHEMA = "kam-wikisql-cross-fit-ov-geometry-v1"
PROTOCOL_SHA256 = "7ad5f3b047f0fb581bb5a368c2e273a13c03a6e229d24910db6d1e115830352f"
PROTOCOL_COMMIT = "f4cbd01e"
TOP = 5
RELATIVE_TOLERANCE = geometry.RANK_CUTOFF
AXES = ("output", "input")


@dataclass(frozen=True)
class ThinSVD:
    left: torch.Tensor
    values: torch.Tensor
    right: torch.Tensor
    frobenius: float
    rank: int

    def axis_basis(self, axis):
        return self.left if axis == "output" else self.right


@dataclass(frozen=True)
class FitOperators:
    parent: ThinSVD
    delta: ThinSVD
    endpoint_norm: float
    delta_resolution: float

    @property
    def has_delta(self):
        return self.delta.frobenius > self.delta_resolution


def thin_svd(factors):
    left_q, core, right_q = geometry._core(*factors)
    u, sigma, vh = torch.linalg.svd(core, full_matrices=False)
    norm = float(torch.linalg.vector_norm(sigma))
    rank = int((sigma > RELATIVE_TOLERANCE * sigma[0]).count_nonzero())
    return ThinSVD(left_q @ u, sigma, right_q @ vh.T, norm, rank)


def fit_operators(parent, endpoint):
    delta_factors = (torch.cat((endpoint[0], -parent[0]), dim=1),
                     torch.cat((endpoint[1], parent[1]), dim=0))
    parent_svd = thin_svd(parent)
    endpoint_norm = float(torch.linalg.vector_norm(geometry._core(*endpoint)[1]))
    delta = thin_svd(delta_factors)
    resolution = RELATIVE_TOLERANCE * max(endpoint_norm, parent_svd.frobenius)
    return FitOperators(parent_svd, delta, endpoint_norm, resolution)


def leading_span(svd, axis, available=True):
    if not available or not svd.rank:
        return None, {"status": "unresolved_operator", "dimension": 0, "relative_boundary_gap": None}
    if svd.rank < TOP:
        return None, {"status": "rank_below_five", "dimension": 0, "relative_boundary_gap": None}
    next_value = svd.values[TOP] if svd.rank > TOP else 0.
    gap = float((svd.values[TOP - 1] - next_value) / svd.values[0])
    if gap <= RELATIVE_TOLERANCE:
        return None, {"status": "tied_at_cutoff", "dimension": 0, "relative_boundary_gap": gap}
    return svd.axis_basis(axis)[:, :TOP], {"status": "full_top_five", "dimension": TOP, "relative_boundary_gap": gap}


def signed_delta_cosine(donor, recipient):
    if not donor.has_delta or not recipient.has_delta:
        return None
    a, b = donor.delta, recipient.delta
    left = a.left.T @ b.left
    right = a.right.T @ b.right
    weights = (a.values / a.frobenius)[:, None] * (b.values / b.frobenius)[None, :]
    return float(torch.sum(left * right * weights).clamp(-1., 1.))


def captured_energy(basis, recipient, axis):
    if basis is None or not recipient.has_delta:
        return None
    delta = recipient.delta
    projection = basis.T @ delta.axis_basis(axis)
    weighted = projection * (delta.values / delta.frobenius)
    return float(weighted.square().sum().clamp(0., 1.))


def own_ceiling(recipient):
    basis, _ = leading_span(recipient.delta, AXES[0], recipient.has_delta)
    if basis is None:
        return None
    return float(((recipient.delta.values[:TOP] / recipient.delta.frobenius).square().sum()).clamp(0., 1.))


def principal_overlap(donor, recipient):
    if donor is None or recipient is None:
        return {"compared_dimensions": 0, "mean_squared_overlap": None}
    audit = geometry._angles(donor, recipient)
    return {"compared_dimensions": audit["compared_dimensions"], "mean_squared_overlap": audit["mean_squared_overlap"]}


def compare(donor, recipient):
    axes = {}
    for axis in AXES:
        donor_delta, _ = leading_span(donor.delta, axis, donor.has_delta)
        donor_parent, _ = leading_span(donor.parent, axis)
        recipient_delta, _ = leading_span(recipient.delta, axis, recipient.has_delta)
        delta_capture = captured_energy(donor_delta, recipient, axis)
        parent_capture = captured_energy(donor_parent, recipient, axis)
        axes[axis] = {
            "donor_delta_capture": delta_capture,
            "donor_parent_capture": parent_capture,
            "delta_minus_parent_capture": (
                delta_capture - parent_capture if delta_capture is not None and parent_capture is not None else None
            ),
            "delta_principal_angles": principal_overlap(donor_delta, recipient_delta),
        }
    return {"signed_frobenius_delta_cosine": signed_delta_cosine(donor, recipient),
            "recipient_delta_own_top_five_ceiling": own_ceiling(recipient), "axes": axes}


def fit_audit(fit):
    return {
        "parent_frobenius": fit.parent.frobenius,
        "endpoint_frobenius": fit.endpoint_norm,
        "delta_frobenius": fit.delta.frobenius,
        "delta_frobenius_resolution": fit.delta_resolution,
        "delta_direction_defined": fit.has_delta,
        "parent_numerical_rank": fit.parent.rank,
        "delta_numerical_rank": fit.delta.rank if fit.has_delta else 0,
        "delta_relative_to_parent": fit.delta.frobenius / fit.parent.frobenius if fit.parent.frobenius else None,
        "parent_top_five": leading_span(fit.parent, AXES[0])[1],
        "delta_top_five": leading_span(fit.delta, AXES[0], fit.has_delta)[1],
    }


def read_frozen_pair(source, work, seed):
    pins = checkpoint.PINS[seed]
    endpoint_path = work / f"position-adapter-{seed}-endpoint.pt"
    receipt = json.loads((work / f"position-train-{seed}-endpoint.json").read_text())
    if geometry.digest(endpoint_path) != pins.endpoint_file or receipt["adapter_sha256"] != pins.endpoint_file:
        raise ValueError("endpoint checkpoint bytes disagree with the frozen receipt")
    saved = torch.load(endpoint_path, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    expected = checkpoint.TRAINING_IDENTITY | {
        "seed": seed, "source_checkpoint_sha256": pins.parent_file, "initial_adapter_sha256": pins.parent_parameters,
    }
    if (saved["step"] != expected["steps"] or any(identity.get(k) != v for k, v in expected.items())
            or any(receipt.get(k) != v for k, v in identity.items()) or receipt["parameter_sha256"] != pins.endpoint_parameters):
        raise ValueError("endpoint training identity disagrees with the frozen protocol")
    parent, parent_pin = geometry.load_prior_adapter(source, seed, identity)
    endpoint = saved["adapter"]
    if (parent_pin != pins.parent_file or checkpoint.parameter_fingerprint(parent) != pins.parent_parameters
            or checkpoint.parameter_fingerprint(endpoint) != pins.endpoint_parameters):
        raise ValueError("saved adapter tensors disagree with their frozen fingerprints")
    return parent, endpoint


def scalar_summary(values):
    defined = [value for value in values if value is not None]
    return {"rows": len(values), "defined": len(defined), "mean": mean(defined) if defined else None,
            "median": median(defined) if defined else None, "minimum": min(defined) if defined else None,
            "maximum": max(defined) if defined else None}


def summarize_pair_rows(rows):
    axes = {}
    for axis in AXES:
        observations = [row["axes"][axis] for row in rows]
        complete = [row for row in observations if row["delta_minus_parent_capture"] is not None]
        axes[axis] = {metric: scalar_summary([row[metric] for row in observations])
                      for metric in ("donor_delta_capture", "donor_parent_capture", "delta_minus_parent_capture")}
        axes[axis]["delta_principal_mean_squared_overlap"] = scalar_summary(
            [row["delta_principal_angles"]["mean_squared_overlap"] for row in observations])
        axes[axis]["primary_complete_pairs"] = {
            "total_ordered_pairs": len(rows), "defined_pairs": len(complete),
            "mean_delta_capture": mean(row["donor_delta_capture"] for row in complete) if complete else None,
            "mean_parent_capture": mean(row["donor_parent_capture"] for row in complete) if complete else None,
            "mean_delta_minus_parent_capture": mean(row["delta_minus_parent_capture"] for row in complete) if complete else None,
        }
    return {
        "signed_frobenius_delta_cosine": scalar_summary([row["signed_frobenius_delta_cosine"] for row in rows]),
        "recipient_delta_own_top_five_ceiling": scalar_summary([row["recipient_delta_own_top_five_ceiling"] for row in rows]),
        "axes": axes,
    }


def cross_seed_rows(fits):
    return [{"donor_seed": donor, "recipient_seed": recipient, **compare(fits[donor], fits[recipient])}
            for donor, recipient in permutations(fits, 2)]


@torch.no_grad()
def run(source, work, protocol, protocol_sha256):
    if protocol_sha256 != PROTOCOL_SHA256 or geometry.digest(protocol) != PROTOCOL_SHA256:
        raise ValueError("prospective protocol differs from its committed SHA-256")
    states = {seed: read_frozen_pair(source, work, seed) for seed in geometry.SEEDS}
    layers = []
    cpu = torch.device("cpu")
    for slot, layer in enumerate(geometry.LAYERS):
        fits = {seed: fit_operators(*(geometry._layer_map(state, slot, cpu)[2] for state in states[seed]))
                for seed in geometry.SEEDS}
        pairs = cross_seed_rows(fits)
        layers.append({"layer": layer, "decoder_block": layer + 1,
                       "fits": [{"seed": seed, **fit_audit(fit)} for seed, fit in fits.items()],
                       "ordered_pairs": pairs, "summary": summarize_pair_rows(pairs)})
    return {
        "study": SCHEMA,
        "provenance": {"protocol_sha256": protocol_sha256, "protocol_commit": PROTOCOL_COMMIT,
                       "analyzer_sha256": geometry.digest(Path(__file__)),
                       "parameter_geometry_sha256": geometry.digest(Path(geometry.__file__)),
                       "parameter_geometry_cpu_sha256": geometry.digest(Path(checkpoint.__file__)),
                       "pytorch": str(torch.__version__), "seed_checkpoint_pins": {str(seed): asdict(checkpoint.PINS[seed])
                                                                                 for seed in geometry.SEEDS}},
        "design": {"seed_order": geometry.SEEDS, "zero_based_layers": geometry.LAYERS, "top_dimension": TOP,
                   "numerical_rank_relative_to_largest_singular_value": RELATIVE_TOLERANCE,
                   "tie_relative_gap_at_top_five_boundary": RELATIVE_TOLERANCE,
                   "delta_frobenius_resolution_relative_to_larger_checkpoint": RELATIVE_TOLERANCE,
                   "operator": "Whole single-token OV in frozen outer RMS-normalized residual coordinates.",
                   "signed_delta": "Endpoint minus its own parent within seed and layer.",
                   "top_five_scope": "Numerical rank below five or tied boundary leaves the corresponding span undefined.",
                   "uniform_independent_five_plane_capture_reference": TOP / checkpoint.FACTOR_SHAPES["up"][0],
                   "paired_scope": "Fixed fits and layers. Ordered pairs share maps; summaries are descriptive.",
                   "capture_denominator": "Recipient’s whole represented delta squared Frobenius norm.",
                   "owner_data_read": "Authenticated parent and endpoint adapters and training receipts only."},
        "layers": layers,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original top-four linear training directory")
    parser.add_argument("--work", type=Path, required=True, help="Frozen position-training endpoint directory")
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("CROSS_FIT_OPERATOR_PROSPECT.md"))
    parser.add_argument("--protocol-sha256", default=PROTOCOL_SHA256)
    parser.add_argument("--out", type=Path, required=True, help="New aggregate-only JSON receipt")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("--threads must be between 1 and 16")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    result = run(args.source, args.work, args.protocol, args.protocol_sha256)
    with args.out.open("x") as handle:
        json.dump(result, handle, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
