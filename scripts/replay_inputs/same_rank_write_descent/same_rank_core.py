"""Generated-tested primitives for one trainable value-write matrix of unchanged rank.

The owner binds source roles, checkpoint identity and train/test separation outside
this numerical module. These functions never load model or dataset files.
"""

from dataclasses import dataclass, field
import math

import torch
from torch import nn
from torch.nn import functional as F


class BasisStop(ValueError):
    """A well-formed source failed an explicit geometry qualification."""


@dataclass(frozen=True, repr=False)
class TrainBankPair:
    width_band: int
    witness: torch.Tensor
    editorial: torch.Tensor


@dataclass(frozen=True)
class BasisCalibration:
    in_span: torch.Tensor = field(repr=False)
    steered: torch.Tensor = field(repr=False)
    random_complement: torch.Tensor = field(repr=False)
    summary: dict


def _matrix(value, name):
    if (not isinstance(value, torch.Tensor) or value.ndim != 2 or min(value.shape) == 0
            or value.device.type != "cpu" or not value.is_floating_point()
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f"{name} must be a nonempty finite floating CPU matrix")
    return value.detach().to(torch.float64)


def _max_gram_error(basis):
    eye = torch.eye(basis.shape[1], dtype=basis.dtype, device=basis.device)
    return float((basis.T @ basis - eye).abs().max())


def _check_spaces(parent, candidate):
    error = _max_gram_error(candidate)
    cross = float((parent.T @ candidate).abs().max())
    if max(error, cross) > 1e-9:
        raise BasisStop("orthogonal_basis_replay_failed")
    return error, cross


def _parent_basis(weight):
    basis, spectrum, _ = torch.linalg.svd(weight, full_matrices=False)
    leading = float(spectrum[0])
    floor = torch.finfo(weight.dtype).eps * max(weight.shape) * leading
    if float(spectrum[-1]) <= 10. * floor:
        raise BasisStop("unresolved_parent_rank")
    if _max_gram_error(basis) > 1e-9:
        raise BasisStop("parent_basis_replay_failed")
    return basis, float(spectrum[-1]) / leading


def _sources(pairs, channels):
    if not isinstance(pairs, (list, tuple)) or not pairs:
        raise ValueError("complete basis-construction families are required")
    groups = [[], []]
    for item in pairs:
        if type(item) is not TrainBankPair or type(item.width_band) is not int or item.width_band not in (0, 1):
            raise ValueError("invalid basis-construction width band")
        w = _matrix(item.witness, "witness")
        c = _matrix(item.editorial, "editorial")
        if w.shape[1] != channels or w.shape != c.shape:
            raise ValueError("paired source banks must have equal row count and registered residual width")
        groups[item.width_band].append((w, c))
    if not all(groups):
        raise BasisStop("missing_basis_construction_width")
    return groups


def _weighted_blocks(groups, parent):
    """Scale each bank by its own rows, each article by width membership."""
    for group in groups:
        family_weight = .5 / len(group)
        for w, c in group:
            for bank, sign in ((w, 1.), (c, -1.)):
                projected = bank - (bank @ parent) @ parent.T
                yield projected * math.sqrt(family_weight / len(bank)), sign


def _contrast_spectrum(groups, parent):
    """Use thin QR when pooled rows are fewer than ambient dimensions."""
    rows = sum(2 * len(w) for group in groups for w, _ in group)
    width = parent.shape[0]
    energy = 0.
    if rows < width:
        blocks = tuple(_weighted_blocks(groups, parent))
        matrix = torch.cat([block for block, _ in blocks])
        energy = float(matrix.square().sum())
        signs = torch.cat([torch.full((len(block),), sign, dtype=parent.dtype) for block, sign in blocks])
        frame, triangular = torch.linalg.qr(matrix.T, mode="reduced")
        contrast = (triangular * signs) @ triangular.T
        path = "thin_qr_signed_row_span"
    else:
        frame = None
        contrast = parent.new_zeros((width, width))
        for block, sign in _weighted_blocks(groups, parent):
            contrast.addmm_(block.T, block, alpha=sign)
            energy += float(block.square().sum())
        path = "ambient_signed_covariance"
    if not math.isfinite(energy) or not bool(torch.isfinite(contrast).all()):
        raise BasisStop("nonfinite_covariance")
    contrast = contrast * .5 + contrast.T * .5
    values, vectors = torch.linalg.eigh(contrast)
    if not bool(torch.isfinite(values).all()):
        raise BasisStop("nonfinite_contrast_spectrum")
    return values, vectors, frame, rows, path, energy


def _check_eigenpairs(groups, parent, candidate, eigenvalues, rows, spectral_norm):
    # Apply the moments independently to the original row blocks. This does
    # not trust the QR reconstruction or form an extra ambient square matrix.
    realized = torch.zeros_like(candidate)
    for block, sign in _weighted_blocks(groups, parent):
        realized.addmm_(block.T, block @ candidate, alpha=sign)
    scale = max(spectral_norm, torch.finfo(candidate.dtype).tiny)
    denominator = scale * math.sqrt(candidate.shape[1])
    residual = float(torch.linalg.vector_norm(realized - candidate * eigenvalues)) / denominator
    tolerance = max(1e-10, 100. * torch.finfo(candidate.dtype).eps * max(rows, len(parent)))
    if not math.isfinite(residual) or residual > tolerance:
        raise BasisStop("contrast_eigenpair_replay_failed")
    return residual


def train_only_bases(represented_up, pairs, *, random_seed, gap_floor=1e-6):
    """Construct equal-dimensional parent, steered and random complement bases.

    Inputs are the admitted represented checkpoint matrix and already authorized
    basis-role banks in fixed order. Tensor custody and lineage are caller duties.
    The contrast uses uncentered second moments of the *preformed R/S differences*.
    No gradient or outcome is used to construct any basis.
    """
    weight = _matrix(represented_up, "parent up weight")
    width, rank = weight.shape
    if width < 2 * rank:
        raise BasisStop("insufficient_complement_dimension")
    if type(random_seed) is not int or not 0 <= random_seed < 2**63:
        raise ValueError("random complement requires a registered integer seed")
    if type(gap_floor) is not float or not math.isfinite(gap_floor) or not 0. < gap_floor < 1.:
        raise ValueError("invalid relative eigen-gap floor")
    groups = _sources(pairs, width)
    parent, parent_ratio = _parent_basis(weight)
    values, vectors, frame, rows, path, energy = _contrast_spectrum(groups, parent)
    if len(values) < rank:
        raise BasisStop("too_few_positive_contrast_modes")
    leading = float(values[-1])
    boundary = float(values[-rank])
    # The full problem has parent-span zero modes even if the thin solver
    # excluded them. They are candidates for the first omitted mode.
    omitted = max(0., float(values[-rank - 1])) if len(values) > rank else 0.
    # Reference scale is the unsigned moment energy. Using the signed
    # spectrum alone makes cancellation roundoff appear to be a real axis.
    numerical_floor = torch.finfo(weight.dtype).eps * max(width, rows) * energy
    if boundary <= numerical_floor:
        raise BasisStop("too_few_positive_contrast_modes")
    relative_gap = (boundary - omitted) / leading
    if relative_gap < gap_floor:
        raise BasisStop("ambiguous_contrast_boundary")
    steered = vectors[:, -rank:]
    if frame is not None:
        steered = frame @ steered
    steered_error, steered_cross = _check_spaces(parent, steered)
    residual = _check_eigenpairs(groups, parent, steered, values[-rank:], rows, float(values.abs().max()))

    rng = torch.Generator(device="cpu").manual_seed(random_seed)
    gaussian = torch.randn((width, rank), generator=rng, dtype=weight.dtype)
    gaussian = gaussian - parent @ (parent.T @ gaussian)
    random_basis, triangle = torch.linalg.qr(gaussian, mode="reduced")
    random_pivots = triangle.diag().abs()
    if float(random_pivots.min()) <= torch.finfo(weight.dtype).eps * max(width, rank) * float(random_pivots.max()):
        raise BasisStop("unresolved_random_complement_rank")
    random_error, random_cross = _check_spaces(parent, random_basis)
    observed = {"ambient_width": width, "rank": rank, "basis_articles_by_width": [len(x) for x in groups],
                "weighted_rows": rows, "solver": path, "positive_modes_above_floor": int((values > numerical_floor).sum()),
                "parent_min_over_max_singular": parent_ratio, "largest_contrast_eigenvalue": leading,
                "retained_boundary_eigenvalue": boundary, "first_omitted_eigenvalue_or_zero": omitted,
                "relative_boundary_gap": relative_gap, "contrast_numeric_floor": numerical_floor,
                "weighted_unsigned_moment_trace": energy, "eigenpair_relative_residual": residual,
                "steered_orthogonality_error": steered_error, "steered_parent_max_overlap": steered_cross,
                "random_orthogonality_error": random_error, "random_parent_max_overlap": random_cross}
    return BasisCalibration(parent.contiguous(), steered.contiguous(), random_basis.contiguous(), observed)


class _ExactStockAdd(torch.autograd.Function):
    """Preserve even signed-zero stock words and use the ordinary add gradient."""

    @staticmethod
    def forward(ctx, stock, correction):
        return torch.where(correction == 0., stock, stock + correction)

    @staticmethod
    def backward(ctx, derivative):
        return None, derivative


class SameRankUp(nn.Module):
    """Drop-in public ``nn.Linear``-style value readout at the frozen ``up`` site.

    ``effective_weight`` composes a single matrix in coefficient precision and
    casts it to the original stored weight dtype. Dispatch and outer residual
    casting/addition stay with the caller's ordinary native adapter forward.
    """

    def __init__(self, original_weight, basis, *, coefficient_dtype=torch.float32):
        super().__init__()
        base = _matrix(original_weight, "original up weight")
        basis64 = _matrix(basis, "update basis")
        if basis64.shape != base.shape or _max_gram_error(basis64) > 1e-9:
            raise ValueError("update basis must be orthonormal and match the parent operator shape")
        if coefficient_dtype not in (torch.float32, torch.float64):
            raise ValueError("same-rank coefficients require FP32 or FP64")
        self.out_features, self.in_features = base.shape
        self.register_buffer("stock_weight", original_weight.detach().clone().contiguous())
        self.register_buffer("basis", basis64.to(coefficient_dtype).contiguous())
        self.coefficient = nn.Parameter(torch.zeros((self.in_features, self.in_features), dtype=coefficient_dtype))

    @classmethod
    def from_linear(cls, up, basis, *, coefficient_dtype=torch.float32):
        if not isinstance(up, nn.Linear) or up.bias is not None:
            raise ValueError("native adapter up must be a bias-free nn.Linear")
        return cls(up.weight, basis, coefficient_dtype=coefficient_dtype)

    def real_weight(self):
        if self.coefficient.dtype not in (torch.float32, torch.float64) or self.basis.dtype != self.coefficient.dtype:
            raise ValueError("preserve coefficient precision while staging the update")
        with torch.autocast(device_type=self.coefficient.device.type, enabled=False):
            correction = self.basis @ self.coefficient
            combined_dtype = torch.promote_types(self.stock_weight.dtype, correction.dtype)
            return _ExactStockAdd.apply(self.stock_weight.to(combined_dtype), correction.to(combined_dtype))

    def effective_weight(self):
        return self.real_weight().to(self.stock_weight.dtype)

    def forward(self, read):
        return F.linear(read, self.effective_weight())


def analytic_coefficient_gradient(basis, read, write_gradient):
    """FP64 BᵀH for a continuous write, H = sum_i g_i t_iᵀ."""
    b, t, g = (_matrix(value, name) for value, name in (
        (basis, "update basis"), (read, "frozen weighted read"), (write_gradient, "write covector")))
    if t.shape[0] != g.shape[0] or t.shape[1] != b.shape[1] or g.shape[1] != b.shape[0]:
        raise ValueError("the frozen read and covectors must align by row and channel")
    return b.T @ (g.T @ t)


@torch.no_grad()
def scalar_sgd_step(module, *, rate, max_grad_norm):
    """One gauge-equivariant update in real arithmetic, with a common global clip."""
    if not isinstance(module, SameRankUp):
        raise ValueError("expected the same-rank trainable up module")
    for value in (rate, max_grad_norm):
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0.:
            raise ValueError("rate and Frobenius gradient cap must be finite and positive")
    grad = module.coefficient.grad
    if grad is None or not bool(torch.isfinite(grad).all()):
        raise ValueError("require a fresh finite coefficient gradient")
    norm = float(torch.linalg.vector_norm(grad.double()))
    if not math.isfinite(norm):
        raise ValueError("nonfinite Frobenius gradient norm")
    scale = min(1., max_grad_norm / norm) if norm else 1.
    candidate = module.coefficient - (rate * scale) * grad
    if not bool(torch.isfinite(candidate).all()):
        raise ValueError("nonfinite proposed SGD state")
    module.coefficient.copy_(candidate)
    module.coefficient.grad = None
    return {"gradient_frobenius": norm, "clip_multiplier": scale, "update_frobenius": rate * scale * norm}
