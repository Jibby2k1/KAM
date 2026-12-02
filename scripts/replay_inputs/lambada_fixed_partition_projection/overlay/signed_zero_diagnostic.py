"""Count candidate versus reference signed-zero differences on the original tiny canary."""
from argparse import ArgumentParser
from pathlib import Path

from common import digest, require, write
from split_projection import project


def main(args):
    import torch
    import triton

    require(torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8"
            and triton.__version__ == "3.4.0" and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "Unexpected E210 CUDA runtime")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        x = ((torch.arange(1, device="cuda") % 9)-4).reshape(1, 1).bfloat16()
        w = ((torch.arange(7, device="cuda") % 7)-3).reshape(7, 1).bfloat16()
        wide = torch.cat((x.new_zeros((13, 1)), x, x.new_zeros((4, 1))))
        stock = (x.float() @ w.float().T).bfloat16()
        expected = torch.tensor([[12, 8, 4, 0, -4, -8, -12]], device="cuda", dtype=torch.bfloat16)
        candidate, ptx = project(torch, x, w, record_kernel=True)
        padded, padded_ptx = project(torch, wide, w, record_kernel=True)
        bits = lambda z: z.contiguous().view(torch.int16)
        changed = bits(candidate) != bits(stock)
        zero = expected == 0
        raw_changed = int(changed.sum())
        numerically_changed = int((candidate != stock).sum())
        both_match_integer = bool((candidate == expected).all() & (stock == expected).all())
        exact_pad = torch.equal(bits(candidate), bits(padded[13:14]))
        sign_only = (raw_changed == 1 and numerically_changed == 0 and both_match_integer
                     and bool((changed == zero).all()) and int((bits(candidate) ^ bits(stock))[zero].item()) == -32768)
        receipt = {"study": "kam-e210-generated-reference-signed-zero-diagnostic-v1", "generated_only": True,
                   "no_model_or_native_path_accepted": True,
                   "device": torch.cuda.get_device_name(), "torch": torch.__version__, "triton": triton.__version__,
                   "shape_mkn": [1, 1, 7], "padded_rows": 18, "raw_reference_differences": raw_changed,
                   "numeric_reference_differences": numerically_changed, "both_match_exact_integer": both_match_integer,
                   "candidate_negative_zeros": int(torch.signbit(candidate[zero]).sum()),
                   "stock_negative_zeros": int(torch.signbit(stock[zero]).sum()),
                   "signed_zero_only_attested": sign_only, "same_width_aligned_raw": exact_pad,
                   "same_width_ptx": ptx == padded_ptx, "split_ptx_sha256": ptx,
                   "source_sha256": digest(Path(__file__))}
    print(write(args.output, receipt, sync=True), flush=True)
    require(sign_only and exact_pad and ptx == padded_ptx, "Signed-zero hypothesis not qualified")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
