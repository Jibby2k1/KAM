"""Independent dyadic host arithmetic and cut/order/geometry canaries, without checkpoint access."""
from argparse import ArgumentParser
import json

from geometry_e230 import compare_paths, need, pack, raw, stats, unpack


def run(torch):
    # Distinct output widths and signed dyadic entries catch a Q/K/V permutation,
    # transposed weight interpretation, mistaken physical crop and loose numeric-only equality.
    parts = (4, 2, 1)
    source = [[2, -1, 4], [0, 5, -2], [3, -2, 1], [0, 0, 0]]
    weight_rows = [[1, 2, -3], [2, -1, 0], [8, 0, 4], [-1, 5, -3], [4, 2, 1], [-1, 0, 3], [7, 1, -2]]
    scalar = [[sum(x * y for x, y in zip(a, b, strict=True)) for b in weight_rows] for a in source]
    x, weights = (torch.tensor(a, dtype=torch.bfloat16) for a in (source, weight_rows))
    ws = tuple(weights[a:b].clone() for a, b in ((0, 4), (4, 6), (6, 7)))
    result = torch.nn.functional.linear(x, pack(torch, ws))
    exact = torch.tensor(scalar, dtype=torch.bfloat16)
    need(raw(torch, result, exact), "Independent scalar packing/transpose fixture failed")
    need(all(raw(torch, a, torch.nn.functional.linear(x, w))
             for a, w in zip(unpack(result, parts), ws, strict=True)), "Unpack order differed from separate stock calls")
    need(not raw(torch, torch.nn.functional.linear(x, pack(torch, (ws[0], ws[2], ws[1]))), exact),
         "Swapped K/V canary insensitive")

    compact = torch.zeros((160, 3), dtype=torch.bfloat16)
    lo = torch.tensor([2, 79, 158])
    hi = torch.tensor([10, 143, 237])
    compact[lo] = x[:3]
    wide = torch.cat((compact, torch.zeros((96, 3), dtype=torch.bfloat16)))
    native = torch.ones((256, 3), dtype=torch.bfloat16)
    native[hi] = x[:3]
    outputs = {name: unpack(torch.nn.functional.linear(a, weights), parts) for name, a in (
        ("native64", native), ("compact40_actual", compact.clone()),
        ("compact40_scatter", compact), ("wide64_prefix", wide))}
    at = {"native64": hi, "compact40_actual": lo, "compact40_scatter": lo, "wide64_prefix": lo}
    stock = {name: tuple(t.clone() for t in values) for name, values in outputs.items()}
    stock["wide64_prefix"][1][79, 0] += 1
    check = compare_paths(torch, outputs, stock, at)
    need(all(v["changed_raw_coordinates"] == 0 for path in check["fused"].values() for v in path.values()),
         "Exact comparison fixture lost width/retained parity")
    need(check["fused_vs_stock"]["wide64_prefix"]["retained"]["k_proj"]["changed_raw_coordinates"] == 1,
         "Independent stock mismatch was not detected")
    need(not raw(torch, wide[1:161], compact), "Incorrect crop canary insensitive")
    positive_zero = torch.zeros((1, 1), dtype=torch.bfloat16)
    negative_zero = -positive_zero
    signed = stats(torch, positive_zero, negative_zero)
    need(signed["changed_raw_coordinates"] == 1 and signed["changed_numeric_coordinates"] == 0,
         "Signed-zero test did not separate raw vs numeric")
    return {"passed": True, "independent_dyadic_outputs": result.numel(),
            "route_counts": 4, "retained_rows": 3, "swapped_kv_rejected": True,
            "wrong_crop_rejected": True, "independent_stock_mismatch_detected": True,
            "signed_zero_raw_difference_detected": True}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    import torch

    torch.set_num_threads(1)
    with open(args.output, "x") as f:
        json.dump(run(torch), f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
