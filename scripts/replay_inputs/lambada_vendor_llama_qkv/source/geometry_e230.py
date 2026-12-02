"""Pure generated-array layout and parity helpers shared with the CPU canary."""

LAYOUTS = ("native64", "compact40_actual", "compact40_scatter", "wide64_prefix")
ROWS = dict(zip(LAYOUTS, (256, 160, 160, 256), strict=True))
OPS = ("q_proj", "k_proj", "v_proj")
PARTS = (4096, 1024, 1024)
K = 4096
N = sum(PARTS)
WORKSPACE = 32 << 20


def need(valid, message):
    if not valid:
        raise ValueError(message)


def raw(torch, a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and a.dtype == torch.bfloat16 and
            torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def pack(torch, weights):
    return torch.cat(weights, dim=0)


def unpack(result, parts=PARTS):
    return result.split(parts, dim=-1)


def view_rows(tensor):
    return tensor.view(-1, tensor.shape[-1])


def selected(tensor, indexes):
    return view_rows(tensor).index_select(0, indexes)


def stats(torch, a, b):
    a, b = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    need(a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16 and a.ndim == 2 and a.numel(),
         "Unaligned BF16 comparison")
    need(bool(torch.isfinite(a).all() and torch.isfinite(b).all()), "Nonfinite projection comparison")
    changed = a.view(torch.int16) != b.view(torch.int16)
    delta = (a.double() - b.double()).abs()
    return {"rows": a.shape[0], "columns": a.shape[1], "coordinates": a.numel(),
            "changed_raw_coordinates": int(changed.sum()), "changed_raw_rows": int(changed.any(dim=1).sum()),
            "changed_numeric_coordinates": int((delta != 0).sum()),
            "max_abs": float(delta.max()), "mean_abs": float(delta.mean())}


def comparison(torch, left, right):
    return {op: stats(torch, a, b) for op, a, b in zip(OPS, left, right, strict=True)}


def take_parts(parts, indices):
    return tuple(x.index_select(0, indices) for x in parts)


def compare_paths(torch, fused, stock, indexes):
    native, actual, compact, wide = LAYOUTS
    result = {}
    for route, by_layout in (("fused", fused), ("stock", stock)):
        result[route] = {
            "width_only_all_first_160": comparison(torch, by_layout[compact], tuple(x[:ROWS[compact]] for x in by_layout[wide])),
            "width_only_retained": comparison(torch, take_parts(by_layout[compact], indexes[compact]),
                                              take_parts(by_layout[wide], indexes[wide])),
            "native_actual_retained": comparison(torch, take_parts(by_layout[native], indexes[native]),
                                                 take_parts(by_layout[actual], indexes[actual])),
        }
    result["fused_vs_stock"] = {
        layout: {
            "all_physical": comparison(torch, fused[layout], stock[layout]),
            "retained": comparison(torch, take_parts(fused[layout], indexes[layout]),
                                   take_parts(stock[layout], indexes[layout])),
        } for layout in LAYOUTS}
    return result


def is_exact(by_op):
    return all(s["changed_raw_coordinates"] == 0 for s in by_op.values())
