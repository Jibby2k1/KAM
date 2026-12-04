"""Outcome-free streaming moments for fixed rank-64 native write corrections.

Only the basis-role worker may call this module. The caller authenticates the
roster, native route, archived parent matrix and the zero-coefficient forward.
All geometry and accumulation use FP64. No activation rows are retained.
"""

from bisect import bisect_left
from dataclasses import dataclass, field
from hashlib import sha256
import math
import re

import torch

from same_rank_core import BasisStop, _check_spaces, _max_gram_error, _matrix, _parent_basis


VIEWS = ("I", "S", "R")
VIEW_WEIGHT = 0.5
BASIS_WIDTH_COUNTS = (8, 8)
IDENTIFIER = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
SHUFFLE_DOMAIN = "kam:nq:write-basis:shuffle:v1"
MAX_POSITIONS = 8192


@dataclass(frozen=True, repr=False)
class BasisFamily:
    id: str
    width_band: int


@dataclass(frozen=True, repr=False)
class Moments:
    paired: torch.Tensor
    marginal: torch.Tensor
    shuffled: torch.Tensor


@dataclass(frozen=True)
class BasisResult:
    parent: torch.Tensor = field(repr=False)
    paired: torch.Tensor = field(repr=False)
    marginal: torch.Tensor = field(repr=False)
    shuffled: torch.Tensor = field(repr=False)
    summary: dict


class ConstructionStop(BasisStop):
    """An admitted role did not identify one of the required fixed bases."""

    def __init__(self, reason, summary):
        super().__init__(reason)
        self.summary = dict(summary, stop=reason)


def _valid_id(case_id):
    return type(case_id) is str and IDENTIFIER.fullmatch(case_id) is not None


def _valid_shuffle_settings(seed, width):
    return (type(seed) is int and 0 <= seed < 2**63
            and type(width) is int and 1 <= width <= 64)


def _validated_positions(positions):
    if (not isinstance(positions, torch.Tensor) or positions.dtype != torch.int64
            or positions.ndim != 1 or not 0 < len(positions) <= MAX_POSITIONS):
        raise ValueError("use nonempty rank-one int64 physical positions")
    rows = positions.detach().cpu().tolist()
    if rows[0] < 0 or rows[-1] >= MAX_POSITIONS or any(a >= b for a, b in zip(rows, rows[1:])):
        raise ValueError("physical positions must be distinct, causal and increasing")
    return rows


def feature_derangement(positions, *, case_id, view, seed, width):
    """Map each covector row to a feature row; preserve physical bins and singletons."""
    if not _valid_id(case_id) or view not in VIEWS or not _valid_shuffle_settings(seed, width):
        raise ValueError("unregistered shuffle scope")
    rows = _validated_positions(positions)
    assignments = list(range(len(rows)))
    singleton = []
    stratum_count = 0
    start = 0
    while start < len(rows):
        physical_bin = rows[start] // width
        stop = start + 1
        while stop < len(rows) and rows[stop] // width == physical_bin:
            stop += 1
        stratum_count += 1
        if stop == start + 1:
            singleton.append(start)
        else:
            prefix = f"{SHUFFLE_DOMAIN}:{seed}:{case_id}:{view}:{physical_bin}:".encode("ascii")
            order = sorted(range(start, stop), key=lambda i: (sha256(prefix + str(rows[i]).encode("ascii")).digest(), rows[i]))
            for i, j in zip(order, order[1:] + order[:1]):
                assignments[i] = j
        start = stop
    return torch.tensor(assignments, dtype=torch.int64), tuple(singleton), stratum_count


def _canonical_signs(basis):
    column = torch.arange(basis.shape[1], device=basis.device)
    pivot = basis[basis.abs().argmax(dim=0), column]
    return (basis * torch.where(pivot < 0, -1., 1.)).contiguous()


def _rank_settings(relative_singular, relative_eigengap):
    return all(type(x) in (float, int) and math.isfinite(x) and 0. < x < 1.
               for x in (relative_singular, relative_eigengap))


def _positive_fraction(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _projection_fractions(basis, matrices):
    return {name: _positive_fraction((basis.T @ matrix).square().sum(), matrix.square().sum())
            for name, matrix in matrices.items()}


def _principal_degrees(left, right):
    singular = torch.linalg.svdvals(left.T @ right).clamp(0., 1.)
    angles = torch.rad2deg(singular.acos())
    return {"minimum": float(angles.min()), "mean": float(angles.mean()), "maximum": float(angles.max())}


class BasisAccumulator:
    def __init__(self, parent_up_cpu, roster, *, role, shuffle_seed, stratum_width,
                 min_relative_singular, min_relative_eigengap, moment_device="cpu", chunk_rows=1024):
        if role != "basis":
            raise ValueError("moments may only be built on the authorized basis role")
        if (type(roster) not in (tuple, list) or len(roster) != sum(BASIS_WIDTH_COUNTS)
                or any(type(x) is not BasisFamily or not _valid_id(x.id)
                       or type(x.width_band) is not int or x.width_band not in (0, 1) for x in roster)
                or len({x.id for x in roster}) != len(roster)
                or tuple(sum(x.width_band == band for x in roster) for band in (0, 1)) != BASIS_WIDTH_COUNTS):
            raise ValueError("require one independent 8+8 basis roster in sealed order")
        if not _valid_shuffle_settings(shuffle_seed, stratum_width) or not _rank_settings(
                min_relative_singular, min_relative_eigengap):
            raise ValueError("explicit registered shuffle and spectrum floors required")
        self.device = torch.device(moment_device)
        if self.device.type not in ("cpu", "cuda") or type(chunk_rows) is not int or not 1 <= chunk_rows <= MAX_POSITIONS:
            raise ValueError("expected CPU or CUDA and bounded FP64 moment chunks")
        weight = _matrix(parent_up_cpu, "represented parent up weight")
        self.width, self.rank = weight.shape
        if self.width < 2 * self.rank:
            raise BasisStop("insufficient_complement_dimension")
        parent, self._parent_minmax = _parent_basis(weight)
        self._parent = _canonical_signs(parent)
        self._thresholds = (float(min_relative_singular), float(min_relative_eigengap))
        self._settings = (shuffle_seed, stratum_width)
        self._chunk_rows = chunk_rows
        self._schedule = tuple((x.id, view, 0.5 * VIEW_WEIGHT / BASIS_WIDTH_COUNTS[x.width_band])
                               for x in roster for view in VIEWS)
        self._observed = 0
        self._finished = False
        kwargs = {"dtype": torch.float64, "device": self.device}
        self._moments = Moments(torch.zeros((self.width, self.rank), **kwargs),
                                torch.zeros((self.width, self.width), **kwargs),
                                torch.zeros((self.width, self.rank), **kwargs))
        self._singleton_paired = torch.zeros((self.width, self.rank), **kwargs)
        # Weighted sums of squared covector and feature norms: all, singleton.
        self._energy = torch.zeros((2, 2), **kwargs)
        self._counts = {view: dict(prompts=0, rows=0, strata=0, singleton_rows=0, moved_rows=0)
                        for view in VIEWS}

    @torch.no_grad()
    def add_prompt(self, case_id, view, positions, features, covectors):
        """Accumulate one I/S/R prompt's active rows with bare per-view mean-loss g.

        Positions are native absolute token indices in increasing order, including
        active rows with zero derivative. t and g must align exactly with those
        indices. Either floating dtype on CPU or CUDA is accepted. This method
        copies chunks as needed and retains neither source tensors nor their graph.
        """
        if self._finished or self._observed >= len(self._schedule):
            raise ValueError("basis moment stream is sealed")
        expected_id, expected_view, weight = self._schedule[self._observed]
        if case_id != expected_id or view != expected_view:
            raise ValueError("basis prompt order, case or view differs from sealed roster")
        permutation, singleton, strata = feature_derangement(
            positions, case_id=case_id, view=view, seed=self._settings[0], width=self._settings[1])
        n = len(permutation)
        for matrix, columns in ((features, self.rank), (covectors, self.width)):
            if (not isinstance(matrix, torch.Tensor) or matrix.shape != (n, columns)
                    or matrix.device.type not in ("cpu", "cuda") or not matrix.is_floating_point()
                    or not bool(torch.isfinite(matrix).all())):
                raise ValueError("finite paired row features and write covectors are required")
        feature_perm = permutation.to(features.device)
        for start in range(0, n, self._chunk_rows):
            stop = min(start + self._chunk_rows, n)
            t = features[start:stop].detach().to(device=self.device, dtype=torch.float64)
            g = covectors[start:stop].detach().to(device=self.device, dtype=torch.float64)
            shuffled = features.index_select(0, feature_perm[start:stop]).detach().to(
                device=self.device, dtype=torch.float64)
            self._moments.paired.addmm_(g.T, t, alpha=weight)
            self._moments.marginal.addmm_(g.T, g, alpha=weight)
            self._moments.shuffled.addmm_(g.T, shuffled, alpha=weight)
            self._energy[0, 0].add_(g.square().sum(), alpha=weight)
            self._energy[0, 1].add_(t.square().sum(), alpha=weight)
            local = singleton[bisect_left(singleton, start):bisect_left(singleton, stop)]
            if local:
                index = torch.tensor([i - start for i in local], device=self.device)
                s_t, s_g = t.index_select(0, index), g.index_select(0, index)
                self._singleton_paired.addmm_(s_g.T, s_t, alpha=weight)
                self._energy[1, 0].add_(s_g.square().sum(), alpha=weight)
                self._energy[1, 1].add_(s_t.square().sum(), alpha=weight)
        additions = {"prompts": 1, "rows": n, "strata": strata, "singleton_rows": len(singleton), "moved_rows": n - len(singleton)}
        for key, count in additions.items():
            self._counts[view][key] += count
        self._observed += 1

    def _require_complete(self):
        if self._observed != len(self._schedule):
            raise ValueError("not every frozen basis prompt contributed its moments")

    def read_moments(self):
        """Optional owner-local exact FP64 copies for fidelity checks, never a public output."""
        self._require_complete()
        return Moments(*(x.detach().to(device="cpu", copy=True)
                         for x in (self._moments.paired, self._moments.marginal, self._moments.shuffled)))

    @torch.no_grad()
    def finish(self):
        """Return candidate bases and scalar summaries, independent of scored outcomes."""
        self._require_complete()
        if self._finished:
            raise ValueError("basis extraction was already attempted")
        self._finished = True
        h, c, shuffled = (x.detach().cpu()
                          for x in (self._moments.paired, self._moments.marginal, self._moments.shuffled))
        energy = self._energy.cpu()
        singleton_h = self._singleton_paired.cpu()
        if not all(bool(torch.isfinite(x).all()) for x in (h, c, shuffled, energy, singleton_h)):
            raise BasisStop("nonfinite_basis_moments")
        parent = self._parent
        eps = torch.finfo(torch.float64).eps
        rank, width = self.rank, self.width
        singular_min, eigen_gap = self._thresholds
        summary = {
            "role": "basis", "families_by_width": list(BASIS_WIDTH_COUNTS), "views": self._counts,
            "width": width, "rank": rank, "fp64_accumulator": self.device.type,
            "chunk_rows": self._chunk_rows, "shuffle_domain": SHUFFLE_DOMAIN,
            "shuffle_seed": self._settings[0], "physical_stratum_width": self._settings[1],
            "relative_singular_floor": singular_min, "relative_marginal_eigengap_floor": eigen_gap,
            "per_prompt_scalar_weight": self._schedule[0][2],
            "parent_min_over_max_singular": self._parent_minmax,
            "parent_gram_max_error": _max_gram_error(parent),
            "fidelity": {
                "weighted_covector_energy": float(energy[0, 0]),
                "weighted_feature_energy": float(energy[0, 1]),
                "weighted_singleton_covector_energy": float(energy[1, 0]),
                "weighted_singleton_feature_energy": float(energy[1, 1]),
                "singleton_paired_frobenius": float(torch.linalg.vector_norm(singleton_h)),
                "real_shuffled_moment_rms_difference": float(torch.linalg.vector_norm(h - shuffled)) / math.sqrt(h.numel()),
            },
            "spectra": {},
        }
        projected_h = h - parent @ (parent.T @ h)
        projected_shuffled = shuffled - parent @ (parent.T @ shuffled)
        bases = {"parent": parent}
        for name, raw, projected in (("paired", h, projected_h), ("shuffled", shuffled, projected_shuffled)):
            vectors, singular, _ = torch.linalg.svd(projected, full_matrices=False)
            lead, last = float(singular[0]), float(singular[-1])
            numeric = 10. * eps * max(raw.shape) * float(torch.linalg.vector_norm(raw))
            observed_rank = int((singular > max(numeric, singular_min * lead)).sum())
            summary["spectra"][name] = {
                "singular_values": singular.tolist(), "smallest_over_largest": _positive_fraction(last, lead),
                "numeric_absolute_floor": numeric, "achieved_rank": observed_rank,
                "raw_frobenius": float(torch.linalg.vector_norm(raw)),
                "complement_frobenius": float(torch.linalg.vector_norm(projected)),
            }
            if observed_rank != rank:
                raise ConstructionStop(f"unresolved_{name}_rank", summary)
            bases[name] = _canonical_signs(vectors)

        left = c - parent @ (parent.T @ c)
        projected_c = left - (left @ parent) @ parent.T
        projected_c = projected_c * 0.5 + projected_c.T * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(projected_c)
        top = eigenvalues[-rank:].flip(0)
        lead, last, omitted = float(top[0]), float(top[-1]), max(0., float(eigenvalues[-rank - 1]))
        c_numeric = 10. * eps * width * float(c.trace())
        c_gap = _positive_fraction(last - omitted, lead)
        summary["spectra"]["marginal"] = {
            "retained_eigenvalues": top.tolist(), "first_omitted_or_zero": omitted, "relative_boundary_gap": c_gap,
            "positive_modes_above_numeric_floor": int((eigenvalues > c_numeric).sum()),
            "numeric_absolute_floor": c_numeric,
            "raw_trace": float(c.trace()), "complement_trace": float(projected_c.trace()),
        }
        if last <= c_numeric:
            raise ConstructionStop("unresolved_marginal_rank", summary)
        if c_gap is None or c_gap < eigen_gap:
            raise ConstructionStop("ambiguous_marginal_eigengap", summary)
        marginal = _canonical_signs(eigenvectors[:, -rank:].flip(1))
        error_scale = math.sqrt(rank) * max(lead, torch.finfo(torch.float64).tiny)
        residual = float(torch.linalg.vector_norm(projected_c @ marginal - marginal * top)) / error_scale
        summary["spectra"]["marginal"]["eigenpair_relative_residual"] = residual
        if not math.isfinite(residual) or residual > max(1e-10, 100. * eps * width):
            raise ConstructionStop("marginal_eigenpair_replay_failed", summary)
        bases["marginal"] = marginal

        summary["candidate_geometry"] = {}
        for name, basis in bases.items():
            try:
                gram_error, overlap = ((_max_gram_error(parent), None) if name == "parent"
                                       else _check_spaces(parent, basis))
            except BasisStop as exc:
                raise ConstructionStop(f"{name}_orthogonality_failed", summary) from exc
            summary["candidate_geometry"][name] = {
                "gram_max_error": gram_error, "max_absolute_parent_overlap": overlap,
                "moment_energy_fraction": _projection_fractions(
                    basis, {"paired": h, "shuffled": shuffled, "paired_complement": projected_h,
                            "shuffled_complement": projected_shuffled}),
            }
        summary["principal_angles_degrees"] = {
            f"{a}_vs_{b}": _principal_degrees(bases[a], bases[b])
            for a, b in (("paired", "marginal"), ("paired", "shuffled"), ("marginal", "shuffled"))
        }
        return BasisResult(parent, bases["paired"], marginal, bases["shuffled"], summary)
