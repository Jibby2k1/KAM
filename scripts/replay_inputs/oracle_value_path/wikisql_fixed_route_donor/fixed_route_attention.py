"""Native Llama Flash donor values at a frozen local query/key route."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from torch.nn import functional as F


LAYERS = tuple(range(8, 16))
HEAD_LAYOUT = (32, 8, 128)
MIRRORS = 2
SELF, TRUE, SHAM = "self", "true", "sham"
NORM_RTOL = .01
EPSILON = 64 * torch.finfo(torch.float64).eps


@dataclass(frozen=True)
class SourceGeometry:
    case_id: str
    width: int
    receiver: int
    evidence: tuple[int, ...]

    @classmethod
    def from_case(cls, case):
        identity, width, receiver = case["id"], case["width"], case["receiver"]
        evidence = tuple(case["evidence"])
        if (not isinstance(identity, str) or not identity or type(width) is not int or type(receiver) is not int
                or not 0 < receiver < width or tuple(sorted(set(evidence))) != evidence
                or any(type(position) is not int or not 0 < position < receiver for position in evidence)):
            raise ValueError("invalid fixed-route source identity, sender positions, or receiver suffix")
        return cls(identity, width, receiver, evidence)


@dataclass(frozen=True)
class StockLayer:
    query_suffix: torch.Tensor
    keys: torch.Tensor
    evidence_values: torch.Tensor


@dataclass(frozen=True)
class StockWorld:
    geometry: SourceGeometry
    layers: tuple[StockLayer, ...]


@dataclass(frozen=True)
class PendingRead:
    native: torch.Tensor
    base: torch.Tensor
    donor: torch.Tensor | None


def same_words(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype and left.device == right.device
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def preserved_clone(tensor):
    copied = tensor.detach().clone(memory_format=torch.preserve_format)
    if copied.stride() != tensor.stride():
        raise ValueError("a fixed-route clone changed the native Flash strides")
    return copied


def graft_values(values, indices, donor_words):
    """Replace the specified token-axis V rows while retaining the full native V layout."""
    if (donor_words.shape != (values.shape[0], values.shape[1], indices.numel(), values.shape[3])
            or donor_words.dtype != values.dtype or donor_words.device != values.device):
        raise ValueError("donor V words do not fit the registered recipient positions")
    edited = preserved_clone(values)
    edited.index_copy_(2, indices, donor_words)
    return edited


def row_norm(tensor):
    return torch.linalg.vector_norm(tensor, dim=-1, keepdim=True)


def unit(tensor, norm):
    return tensor / torch.where(norm > 0, norm, 1.)


def remove_plane(vector, radial, perpendicular):
    vector = vector - (vector * radial).sum(dim=-1, keepdim=True) * radial
    return vector - (vector * perpendicular).sum(dim=-1, keepdim=True) * perpendicular


def deterministic_axis(radial, perpendicular, *, layer, receiver):
    """Use exogenous coordinate signs, with an ordered coordinate fallback."""
    mirrors, receivers, width = radial.shape
    coordinates = torch.arange(width, device=radial.device, dtype=torch.int64)
    row = torch.arange(receiver, receiver + receivers, device=radial.device, dtype=torch.int64)[None, :, None]
    mirror = torch.arange(mirrors, device=radial.device, dtype=torch.int64)[:, None, None]
    salt = 1283 * coordinates + 16633 * layer + 2137 * row + 9037 * mirror
    signs = torch.where((salt * salt + 9841 * salt + 15731).remainder(8191) < 4095, 1., -1.).double()
    shifted = remove_plane(remove_plane(signs, radial, perpendicular), radial, perpendicular)
    shifted_norm = row_norm(shifted)
    change_axis = shifted_norm <= EPSILON * width**.5
    if bool(change_axis.any()):
        # Among equally unoccupied coordinates, begin at a fixed offset from
        # the public layer, receiver and mirror indices.
        offset = (layer * 131 + 17 * row + 7 * mirror).remainder(width)
        order = (coordinates + offset).remainder(width)
        occupied = radial.square() + perpendicular.square()
        picked = order.gather(-1, occupied.gather(-1, order).argmin(dim=-1, keepdim=True))
        canonical = torch.zeros_like(radial).scatter_(-1, picked, 1.)
        fallback = remove_plane(remove_plane(canonical, radial, perpendicular), radial, perpendicular)
        shifted = torch.where(change_axis, fallback, shifted)
        shifted_norm = row_norm(shifted)
    return unit(shifted, shifted_norm), shifted_norm > EPSILON


def directional_sham(base, donor, *, layer, receiver):
    """Rotate each actual post-projection write and count its represented dose checks."""
    if (base.shape != donor.shape or base.ndim != 3 or not base.numel() or base.dtype != donor.dtype
            or base.device != donor.device or not base.is_floating_point()
            or not bool(torch.isfinite(base).all() and torch.isfinite(donor).all())):
        raise ValueError("directional controls need two finite same-layout output writes")
    dry, wet = base.double(), donor.double()
    delta = wet - dry
    delta_norm = row_norm(delta)
    radial_norm = row_norm(dry)
    radial = unit(dry, radial_norm)
    parallel = (delta * radial).sum(dim=-1, keepdim=True) * radial
    perpendicular = delta - parallel
    perpendicular_norm = row_norm(perpendicular)
    nonzero = delta_norm > 0
    # The FP64 threshold absorbs cancellation error when the represented
    # vectors are parallel; zero-base rows instead rotate the full delta.
    parallel_only = nonzero & (radial_norm > 0) & (perpendicular_norm <= EPSILON * delta_norm)
    candidate = nonzero & ~parallel_only
    plane_perpendicular = unit(perpendicular, perpendicular_norm)
    direction, has_axis = deterministic_axis(radial, plane_perpendicular, layer=layer, receiver=receiver)
    rotatable = candidate & has_axis
    proposal = (dry + parallel + direction * perpendicular_norm).to(base.dtype)
    finite = torch.isfinite(proposal).all(dim=-1, keepdim=True)
    changed = (proposal != donor).any(dim=-1, keepdim=True)
    executed = rotatable & finite & changed
    issued = torch.where(executed, proposal, donor)
    issued_double = issued.double()
    dose_matched = nonzero & ((row_norm(issued_double - dry) - delta_norm).abs() <= NORM_RTOL * delta_norm)
    donor_norm = row_norm(wet)
    result_matched = nonzero & ((row_norm(issued_double) - donor_norm).abs() <= NORM_RTOL * donor_norm)
    counts = torch.stack(tuple(mask.sum() for mask in (
        nonzero, ~nonzero, parallel_only, candidate & ~executed, executed,
        dose_matched, result_matched, dose_matched & result_matched))).tolist()
    keys = ("nonzero_rows", "zero_rows", "parallel_rows", "failed_rows", "executed_rows",
            "dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows")
    return issued, dict(zip(keys, counts, strict=True)) | {"rotatable_rows": counts[4]}


def flatten_attention(words):
    return words.reshape(*words.shape[:2], -1).contiguous()


def attention_type(parent, *, head_layout=HEAD_LAYOUT, layers=LAYERS, directional_control=directional_sham):
    """Wrap native Flash, with an optional post-projection directional control."""
    if not callable(directional_control):
        raise TypeError("the directional control must be callable")
    selected = set(layers)
    if not selected or tuple(sorted(selected)) != tuple(layers):
        raise ValueError("expected ordered unique donor layers")

    class StockFixedDonorAttention(parent):
        def __init__(self, model):
            super().__init__(model)
            self.projections = {layer: model.model.layers[layer].self_attn.o_proj for layer in layers}
            if (len({id(module) for module in self.projections.values()}) != len(layers)
                    or any(type(projection) is not torch.nn.Linear for projection in self.projections.values())):
                raise ValueError("the fixed-route core requires distinct native linear O projections")
            self._installed = False
            self._pending = {}
            self._captures = {}
            self._audits = {}
            self._clear()

        @contextmanager
        def installed(self):
            if self._installed:
                raise RuntimeError("fixed-route hook is already installed")
            self._installed = True
            handles = []
            try:
                with super().installed():
                    for layer, projection in self.projections.items():
                        handles.append(projection.register_forward_hook(partial(self._projected_hook, layer)))
                    yield self
            finally:
                for handle in handles:
                    handle.remove()
                self._installed = False
                self._clear()

        def _clear(self):
            self._mode = None
            self._geometry = None
            self._recipient = None
            self._donor = None
            self._indices = None
            self._pending.clear()
            self._captures.clear()
            self._audits.clear()

        def _start(self, geometry, mode):
            if not self._installed or self._mode is not None:
                raise RuntimeError("start one fixed-route forward at a time under the installed hook")
            self._geometry, self._mode = geometry, mode

        def start_capture(self, case):
            self._start(SourceGeometry.from_case(case), "capture")

        def finish_capture(self):
            if self._mode != "capture" or self._pending or set(self._captures) != selected:
                raise RuntimeError("stock capture must visit every nominated layer exactly once")
            stock = StockWorld(self._geometry, tuple(self._captures[layer] for layer in layers))
            self._clear()
            return stock

        def start_exchange(self, case, recipient_bundle, donor_bundle, mode):
            geometry = SourceGeometry.from_case(case)
            if (mode not in (SELF, TRUE, SHAM) or not geometry.evidence
                    or not isinstance(recipient_bundle, StockWorld) or not isinstance(donor_bundle, StockWorld)
                    or recipient_bundle.geometry != geometry or donor_bundle.geometry != geometry
                    or len(recipient_bundle.layers) != len(layers) or len(donor_bundle.layers) != len(layers)
                    or ((mode == SELF) != (recipient_bundle is donor_bundle))):
                raise ValueError("incompatible mode or stock bundles for the same frozen case")
            self._start(geometry, mode)
            self._recipient = dict(zip(layers, recipient_bundle.layers, strict=True))
            self._donor = dict(zip(layers, donor_bundle.layers, strict=True))

        def finish_exchange(self):
            if self._mode not in (SELF, TRUE, SHAM) or self._pending or set(self._audits) != selected:
                raise RuntimeError("the exchange must issue exactly one projected write at each nominated layer")
            result = dict(self._audits)
            self._clear()
            return result

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            layer = module.layer_idx

            def native(query, keys, values):
                return self.original(module, query, keys, values, mask, dropout=dropout, scaling=scaling, **kwargs)

            if layer not in selected or self._mode is None:
                return native(q, k, v)
            geometry = self._geometry
            heads, kv_heads, head_dim = head_layout
            if (mask is not None or dropout or not module.is_causal or module.o_proj is not self.projections[layer]
                    or q.shape != (MIRRORS, heads, geometry.width, head_dim)
                    or k.shape != (MIRRORS, kv_heads, geometry.width, head_dim) or v.shape != k.shape
                    or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
                    or any(t.stride(-1) != 1 or t.device != q.device for t in (q, k, v))):
                raise ValueError("fixed local routing requires unpadded native BF16 grouped-query Flash")
            if layer in self._captures or layer in self._pending or layer in self._audits:
                raise RuntimeError("the fixed-route forward repeated a nominated layer")
            if self._indices is None:
                self._indices = torch.tensor(geometry.evidence, device=v.device, dtype=torch.long)
            if self._indices.device != v.device:
                raise ValueError("frozen sender positions and the current V device disagree")
            live, auxiliary = native(q, k, v)
            if auxiliary is not None or live.shape != (MIRRORS, geometry.width, heads, head_dim) or live.dtype != v.dtype:
                raise ValueError("the ordinary Flash read did not preserve its native output layout")
            current_evidence = v.index_select(2, self._indices)
            receiver = geometry.receiver
            if self._mode == "capture":
                if not same_words(current_evidence[0], current_evidence[1]):
                    raise ValueError("stock evidence V depends on the later answer mirror")
                self._captures[layer] = StockLayer(
                    q[:, :, receiver:].detach().clone(), preserved_clone(k), current_evidence.detach())
                return live, auxiliary

            recipient, donor = self._recipient[layer], self._donor[layer]
            if not same_words(current_evidence, recipient.evidence_values):
                raise ValueError("current-arm registered evidence V differs from causal stock recipient words")
            if (recipient.query_suffix.shape != q[:, :, receiver:].shape
                    or recipient.query_suffix.dtype != q.dtype or recipient.query_suffix.device != q.device
                    or recipient.keys.shape != k.shape or recipient.keys.dtype != k.dtype
                    or recipient.keys.device != k.device or recipient.keys.stride() != k.stride()):
                raise ValueError("stock recipient Q/K do not fit the native Flash layout")
            fixed_q = preserved_clone(q)
            fixed_q[:, :, receiver:].copy_(recipient.query_suffix)
            donor_v = graft_values(v, self._indices, donor.evidence_values)
            base, base_aux = native(fixed_q, recipient.keys, donor_v if self._mode == SELF else v)
            donor_read, donor_aux = native(fixed_q, recipient.keys, donor_v) if self._mode != SELF else (None, None)
            for alternative, aux in ((base, base_aux), (donor_read, donor_aux)):
                if aux is not None or (alternative is not None and
                                        (alternative.shape != live.shape or alternative.dtype != live.dtype)):
                    raise ValueError("a fixed-route read changed the native Flash output layout")
            if self._mode == SELF and not same_words(base[:, receiver:], live[:, receiver:]):
                raise ValueError("cloned same-value fixed-route Flash replay changed registered attention words")
            self._pending[layer] = PendingRead(live, base, donor_read)
            return live, auxiliary

        def _projected_hook(self, layer, module, args, live_write):
            if self._mode is None or self._mode == "capture":
                return None
            pending = self._pending.pop(layer, None)
            if pending is None or len(args) != 1 or not same_words(args[0], flatten_attention(pending.native)):
                raise RuntimeError("native attention output projection did not receive the registered live read")
            receiver = self._geometry.receiver

            def project(at):
                # Use the full original projection shape and weights. This is
                # a counterfactual computation, not a second projection of
                # the returned output or a different-size projection kernel.
                result = F.linear(flatten_attention(at), module.weight, module.bias)
                if (result.shape != live_write.shape or result.dtype != live_write.dtype
                        or result.device != live_write.device):
                    raise ValueError("fixed-route projection changed the full native O layout")
                return result[:, receiver:]

            base = project(pending.base)
            audit = {"outside_words_exact": True, "recipient_values_exact": True, "self_exact": False,
                     "receiver_rows": base.shape[0] * base.shape[1], "nonzero_rows": 0}
            if self._mode == SELF:
                if not same_words(base, live_write[:, receiver:]):
                    raise ValueError("cloned same-value replay changed the registered native projected words")
                self._audits[layer] = audit | {"self_exact": True}
                return None

            donor = project(pending.donor)
            if self._mode == SHAM:
                edit, counts = directional_control(base, donor, layer=layer, receiver=receiver)
                audit |= counts
            else:
                if not bool(torch.isfinite(base).all() and torch.isfinite(donor).all()):
                    raise ValueError("nonfinite native fixed-route output write")
                edit = donor
                audit["nonzero_rows"] = int((base != donor).any(dim=-1).sum())
            result = preserved_clone(live_write)
            result[:, receiver:].copy_(edit)
            if not same_words(result[:, :receiver], live_write[:, :receiver]):
                raise RuntimeError("an unregistered live projected write changed")
            self._audits[layer] = audit
            return result

    return StockFixedDonorAttention
