"""CPU GQA fixture for the fixed-operand sender-mass and sender-allocation control."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


BATCH, QUERY_HEADS, KV_HEADS, TOKENS, HEAD_DIM = 2, 32, 8, 48, 128
SEED = 731201
SCALE = HEAD_DIM ** -0.5
SENDER_INDICES = (0, 5, 6, 11, 19)
ATOL = 5e-13


@dataclass(frozen=True)
class Read:
    full: torch.Tensor
    mass: torch.Tensor
    means: tuple[torch.Tensor, torch.Tensor]


def fixture_inputs():
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    def packed(heads):
        return torch.randn(BATCH, TOKENS, heads, HEAD_DIM, generator=generator, dtype=torch.float64).transpose(1, 2)

    slots = torch.arange(TOKENS)
    sender = torch.isin(slots, torch.tensor(SENDER_INDICES))
    causal = (slots[None, :] <= slots[:, None]).expand(BATCH, QUERY_HEADS, TOKENS, TOKENS).contiguous()
    protected = causal.clone()
    protected[:, :4, 4:] &= ~sender
    protected[:, 4:8, 12:] &= sender
    protected[:, 8:16, :, 11] = False
    protected[:, 8:16, :, 3] = False
    protected[0, 8, -1] = False
    if (protected & ~causal).any().item():
        raise AssertionError("The protected fixture mask adds a noncausal key")
    return (packed(QUERY_HEADS), packed(KV_HEADS), packed(KV_HEADS)), causal, protected, sender


def reader(q, k, v, mask):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.,
                                              scale=SCALE, enable_gqa=True)


def mass_probe(v, sender):
    indicators = torch.zeros_like(v, memory_format=torch.preserve_format)
    indicators[..., 0] = sender.to(v.dtype)
    indicators[..., 1] = (~sender).to(v.dtype)
    if indicators.stride() != v.stride():
        raise AssertionError("The two-channel probe changed the value layout")
    return indicators


def conditional_mean(numerator, mass):
    available = mass > 0
    divisor = torch.where(available, mass, 1.)
    quotient = numerator / divisor[..., None]
    return quotient.masked_fill(~available[..., None], torch.nan)


def measure(q, k, v, allowed, sender):
    # One read supplies both masses with the same shape and attention mask.
    mass = reader(q, k, mass_probe(v, sender), allowed)[..., :2].double()
    numerators = []
    for target in (sender, ~sender):
        values = v.clone(memory_format=torch.preserve_format)
        values.masked_fill_(~target[..., None], 0.)
        if values.stride() != v.stride():
            raise AssertionError("The group numerator probe changed value strides")
        numerators.append(reader(q, k, values, allowed).double())
    means = tuple(conditional_mean(numerator, mass[..., channel]) for channel, numerator in enumerate(numerators))
    return Read(reader(q, k, v, allowed).double(), mass, means)


def probabilities(q, k, allowed):
    key = k.double().repeat_interleave(QUERY_HEADS // KV_HEADS, dim=1)
    scores = torch.einsum("bhid,bhjd->bhij", q.double(), key) * SCALE
    masked = scores.masked_fill(~allowed, -torch.inf)
    nonempty = allowed.any(dim=-1, keepdim=True)
    stable = torch.where(nonempty, masked, 0.)
    return torch.where(allowed, stable.softmax(dim=-1), 0.)


def weights_read(weights, v):
    values = v.double().repeat_interleave(QUERY_HEADS // KV_HEADS, dim=1)
    return torch.einsum("bhij,bhjd->bhid", weights, values)


def group_probability(weights, membership):
    return weights.masked_fill(~membership, 0.)


def reference(weights, v, sender):
    grouped = tuple(group_probability(weights, membership) for membership in (sender, ~sender))
    mass = torch.stack([term.sum(dim=-1) for term in grouped], dim=-1)
    means = tuple(conditional_mean(weights_read(term, v), mass[..., channel]) for channel, term in enumerate(grouped))
    return Read(weights_read(weights, v), mass, means)


def conditional_weights(weights, membership):
    group = group_probability(weights, membership)
    mass = group.sum(dim=-1, keepdim=True)
    return group / torch.where(mass > 0, mass, 1.)


def reference_factorial(p, f, v, sender, eligible):
    complement = conditional_weights(p, ~sender)
    allocations = [conditional_weights(weights, sender) for weights in (p, f)]

    cells = []
    for mass_reference in (p, f):
        mass = group_probability(mass_reference, sender).sum(dim=-1, keepdim=True)
        for allocation in allocations:
            weights = (1 - mass) * complement + mass * allocation
            selected = weights[eligible]
            if (selected < 0).any().item():
                raise AssertionError("A controlled factorial cell used negative conditional weights")
            torch.testing.assert_close(selected.sum(dim=-1), torch.ones_like(selected[:, 0]), atol=ATOL, rtol=0)
            cells.append(weights_read(weights, v))
    return cells


def make_cells(protected, dense):
    complement = protected.means[1]
    return [(1 - mass) * complement + mass * mean
            for mass in (protected.mass[..., 0, None], dense.mass[..., 0, None])
            for mean in (protected.means[0], dense.means[0])]


def verify_support(measured, allowed, sender):
    visible = torch.stack([(allowed & membership).any(dim=-1) for membership in (sender, ~sender)], dim=-1)
    if not torch.equal(measured.mass > 0, visible):
        raise AssertionError("A finite mass was manufactured for a hidden group, or a visible group's mass vanished")
    if torch.count_nonzero(measured.mass[~visible]).item():
        raise AssertionError("An entirely hidden group must return exact zero probe mass")
    for channel, mean in enumerate(measured.means):
        defined = visible[..., channel]
        if not torch.isfinite(mean[defined]).all().item() or not torch.isnan(mean[~defined]).all().item():
            raise AssertionError("Undefined group conditionals require an explicit unavailable sentinel")
    if torch.count_nonzero(measured.full[~visible.any(dim=-1)]).item():
        raise AssertionError("The entirely masked CPU SDPA row should return zero")
    return visible


def maximum_error(left, right):
    return float((left - right).abs().max())


def run_precision(operands, full_mask, protected_mask, sender, dtype):
    q, k, v = (tensor.to(dtype) for tensor in operands)
    masks = (protected_mask, full_mask)
    observed = [measure(q, k, v, allowed, sender) for allowed in masks]
    weights = [probabilities(q, k, allowed) for allowed in masks]
    expected = [reference(p, v, sender) for p in weights]
    support = [verify_support(read, allowed, sender) for read, allowed in zip(observed, masks, strict=True)]
    common_mask = (protected_mask == full_mask).all(dim=-1)
    if (not torch.equal(observed[0].mass[common_mask], observed[1].mass[common_mask])
            or not torch.equal(observed[0].full[common_mask], observed[1].full[common_mask])):
        raise AssertionError("Rows with an unchanged mask must reproduce the normal read and both probe channels")
    for channel in (0, 1):
        defined = common_mask & support[0][..., channel]
        if not torch.equal(observed[0].means[channel][defined], observed[1].means[channel][defined]):
            raise AssertionError("Rows with an unchanged mask must reproduce any defined conditional mean")

    # The complete four-cell design uses protected complement and both sender shapes.
    eligible = support[0].all(dim=-1) & support[1][..., 0]
    if not eligible.any().item() or eligible.all().item():
        raise AssertionError("The fixture must exercise both available and unavailable factorial rows")
    cells = make_cells(*observed)
    truth_cells = reference_factorial(*weights, v, sender, eligible)
    interaction = (cells[3] - cells[2]) - (cells[1] - cells[0])
    delta_mass = observed[1].mass[..., 0, None] - observed[0].mass[..., 0, None]
    delta_mean = observed[1].means[0] - observed[0].means[0]
    expected_interaction = (truth_cells[3] - truth_cells[2]) - (truth_cells[1] - truth_cells[0])

    constant = v.clone(memory_format=torch.preserve_format)
    constant[..., sender, :] = .625
    constant_sender = [reference(p, constant, sender).means[0][eligible] for p in weights]
    torch.testing.assert_close(constant_sender[0], constant_sender[1], atol=ATOL, rtol=0)
    for operand in constant_sender:
        torch.testing.assert_close(operand, torch.full_like(operand, .625), atol=ATOL, rtol=0)

    if dtype == torch.float64:
        for got, want in zip(cells, truth_cells, strict=True):
            torch.testing.assert_close(got[eligible], want[eligible], atol=ATOL, rtol=0)
        torch.testing.assert_close(cells[0][eligible], observed[0].full[eligible], atol=ATOL, rtol=0)
        torch.testing.assert_close(interaction[eligible], (delta_mass * delta_mean)[eligible], atol=ATOL, rtol=0)
        for got, want in zip(observed, expected, strict=True):
            torch.testing.assert_close(got.mass, want.mass, atol=ATOL, rtol=0)
            torch.testing.assert_close(got.full, want.full, atol=ATOL, rtol=0)

    return {
        "complete_factorial_rows": int(eligible.sum()),
        "unchanged_causal_mask_rows": int(common_mask.sum()),
        "supported_rows": {name: {"sender_zero": int((~seen[..., 0]).sum()),
                                   "complement_zero": int((~seen[..., 1]).sum()),
                                   "all_keys_invisible": int((~seen.any(dim=-1)).sum())}
                           for name, seen in zip(("protected", "full_causal"), support, strict=True)},
        "max_abs_mass_error": maximum_error(observed[0].mass, expected[0].mass),
        "max_abs_mass_error_full_causal": maximum_error(observed[1].mass, expected[1].mass),
        "max_abs_mass_sum_error_on_protected_nonempty_rows": maximum_error(
            observed[0].mass.sum(dim=-1)[support[0].any(dim=-1)], torch.ones_like(observed[0].mass.sum(dim=-1)[support[0].any(dim=-1)])),
        "max_abs_conditional_mean_error": max(maximum_error(got.means[channel][seen[..., channel]],
                                                           want.means[channel][seen[..., channel]])
                                              for got, want, seen in zip(observed, expected, support, strict=True)
                                              for channel in (0, 1)),
        "max_abs_factorial_cell_error": {name: maximum_error(got[eligible], want[eligible])
                                         for name, got, want in zip(("00", "01", "10", "11"), cells, truth_cells, strict=True)},
        "max_abs_protected_stock_reconstruction_error": maximum_error(cells[0][eligible], observed[0].full[eligible]),
        "max_abs_factorial_interaction_error": maximum_error(interaction[eligible], expected_interaction[eligible]),
        "max_abs_interaction_vs_product_identity": maximum_error(interaction[eligible], (delta_mass * delta_mean)[eligible]),
        "max_abs_reference_interaction": float(expected_interaction[eligible].abs().max()),
    }


def fixture():
    operands, full, protected, sender = fixture_inputs()
    return {"study": "kam-wikisql-edge-factorial-cpu-fixture-v1", "seed": SEED,
            "query_shape": list(operands[0].shape), "key_value_shape": list(operands[1].shape),
            "cpu_backend": "PyTorch math SDPA with GQA and fixed explicit causal masks",
            "torch_version": str(torch.__version__), "threads": torch.get_num_threads(),
            "total_query_head_rows": BATCH * QUERY_HEADS * TOKENS,
            "sender_positions": list(SENDER_INDICES), "mass_probe_channels": ["sender", "complement"],
            "bf16_reference": "analytic float64 with the same BF16-rounded input operands",
            "native_gpu_or_model_run": False,
            "measurements": {"float64": run_precision(operands, full, protected, sender, torch.float64),
                             "bfloat16": run_precision(operands, full, protected, sender, torch.bfloat16)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        result = fixture()
    payload = json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if args.out is None:
        print(payload, end="")
    else:
        with args.out.open("x") as handle:
            handle.write(payload)
