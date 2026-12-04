"""Native generated-only commissioning of the published SameRankUp path."""

from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from tempfile import NamedTemporaryFile
import json
import math
import os

import torch
from torch import nn
from torch.nn import functional as F


# Verify the mechanisms and old archive loaders before executing their imports.
PROTOCOL_SHA256 = "cb8eeda3d5c32aec8089de2f04f03b5b1b7a865953e9899d7ee1121175c82249"
NATIVE_HELPER_SHA256 = "5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4"
PINS = {
    "route_control":"2bd24b04901742ad1332c8c2cf56d02e6e7582560ffc5b1fda382d20cc29abfc",
    "same_rank_core":"5ab66ada0caf6f274495c49ea3d22e02dbe931c527dd7aa33ab86123c1985894",
    "kam_live_token_factorial":"d27da604675d584347b78b98155155c951b1de561a36433104466d4590dc8a80",
    "live_operator_shape":"0a6a45c4bec1aef41c88741bba8ac7ac7d2e663b04233628c2d0dd2c1446ba8d",
    "fit_probe_layout":"2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131",
}
STUDY = "kam-same-rank-native-generated-commission-v1"
SEED, ARM, AGE, BLOCK = 731201,"top4-silu",256,16
RATE, GRAD_CLIP, RNG = .01,1.,598121
SHORT = ((32,1),(64,2))
LONG = {"2k":2048,"8k":8192}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def pinned(path,pin):
    source = path.read_bytes()
    require(sha256(source).hexdigest() == pin,f"archived source identity changed: {path.name}")
    return source


def verify_imports():
    for module,pin in PINS.items():
        spec = find_spec(module)
        require(spec is not None and spec.origin is not None,"missing exact archived route/fit helper")
        pinned(Path(spec.origin),pin)


def native_helper(path):
    source = pinned(path,NATIVE_HELPER_SHA256)
    result = ModuleType("commission_archived_stock")
    result.__file__ = str(path)
    exec(compile(source,str(path),"exec"),result.__dict__)
    return result


def byte_view(tensor):
    flat = tensor.detach().reshape(-1).contiguous()
    # A one-element slice can be contiguous with a non-unit reported stride.
    return flat.as_strided((flat.numel(),),(1,)).view(torch.uint8)


def same_words(a,b):
    return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and torch.equal(byte_view(a),byte_view(b))


def tensor_fingerprint(tensor):
    return sha256(byte_view(tensor).cpu().numpy().tobytes()).hexdigest()


def module_version(module,*,skip=None):
    all_words = (*module.named_parameters(),*module.named_buffers())
    stamp = {}
    for name,value in all_words:
        if value is skip:
            continue
        require(not torch.is_inference(value),"inference tensor may not participate in a training backward")
        stamp[name] = (id(value),value._version,value.dtype,tuple(value.shape),value.device)
    return stamp


def check_frozen_parameters(model,adapter,coefficient):
    parameters = (*model.parameters(),*adapter.parameters())
    require([id(parameter) for parameter in parameters if parameter.requires_grad] == [id(coefficient)],
            "a non-coefficient parameter acquired training authority")
    require(all(parameter.grad is None for parameter in parameters if parameter is not coefficient),
            "a frozen model or route operand received a gradient")


def tensor_state(module,*,omit=()):
    return {name:tensor_fingerprint(value) for name,value in module.state_dict().items() if name not in omit}


def generated_tokens(width,vocab,bos,device):
    require(type(width) is int and width >= 4 and 0 <= bos < vocab,"bad B1 generated prompt geometry")
    generator = torch.Generator(device="cpu").manual_seed(RNG+width)
    signal = torch.randint(0,min(128000,vocab),(1,width+1),generator=generator,dtype=torch.long)
    signal[0,0] = bos
    signal = signal.to(device=device)
    return signal[:,:-1],signal[:,-1]


@contextmanager
def attach(block,adapter):
    def apply(_module,_inputs,output):
        if isinstance(output,tuple):
            require(bool(output) and isinstance(output[0],torch.Tensor),"unsupported registered block output tuple")
            return (adapter(output[0]),*output[1:])
        require(isinstance(output,torch.Tensor),"unsupported registered block output type")
        return adapter(output)

    handle = block.register_forward_hook(apply)
    try:
        yield
    finally:
        handle.remove()


def b1_final_logits(model,adapter,prompt,*,mixed_precision):
    require(prompt.ndim == 2 and prompt.shape[0] == 1 and prompt.dtype == torch.long,
            "commissioning must preserve native B1 word geometry")
    mask = torch.ones_like(prompt,dtype=torch.bool)
    positions = (mask.long().cumsum(-1)-1).clamp_min(0)
    adapter.mask = mask
    try:
        with mixed_precision():
            output = model.model(input_ids=prompt,attention_mask=mask,position_ids=positions,
                                 past_key_values=None,use_cache=False)
            hidden = output.last_hidden_state
            require(output.past_key_values is None and hidden.shape[:2] == prompt.shape
                    and hidden.dtype == torch.bfloat16,"native B1 reader left the uncached BF16 path")
            logits = model.lm_head(hidden[0,-1:])
        require(logits.shape == (1,model.config.vocab_size) and logits.dtype == torch.bfloat16
                and bool(torch.isfinite(logits).all()),"final full-vocabulary BF16 head geometry changed")
        return logits
    finally:
        adapter.mask = None


def captured_stock_words(read,up,prompt):
    signature = []

    def capture(_module,_inputs,output):
        require(output.dtype == torch.bfloat16 and output.shape[:2] == prompt.shape
                and bool(torch.isfinite(output).all()),"registered up write changed dtype, rows or finiteness")
        signature.append(tensor_fingerprint(output))

    handle = up.register_forward_hook(capture)
    try:
        result = read(prompt)
    finally:
        handle.remove()
    require(len(signature) == 1,"expected exactly one physical up write")
    return result,signature[0]


def represented_words(up):
    with torch.no_grad():
        return up.effective_weight().to(torch.bfloat16).contiguous().view(torch.int16)


def route_trial(model,block,archived,basis,route,prompt,target,steps,*,fixed_route_write,scalar_sgd_step,mixed_precision):
    """Technical result for a fresh route/width, no dataset or performance inference."""
    require(steps in (1,2) and not model.training and not archived.training
            and archived.up.weight.device.type == "cpu","native route staging must start with frozen CPU source words")
    require(target.shape == (1,) and target.dtype == torch.long,"one generated next-token target is required")
    original_adapter = tensor_state(archived)
    base_versions = module_version(model)
    device = prompt.device
    with fixed_route_write(archived,basis,route) as routed:
        routed = routed.to(device=device)
        replacement = routed.up
        coefficient = replacement.coefficient
        stock = deepcopy(archived.up).requires_grad_(False).eval().to(device=device)
        require(coefficient.dtype == torch.float32 and not torch.count_nonzero(coefficient).item()
                and same_words(replacement.effective_weight(),stock.weight),"zero coefficient weight failed exact stock replay")
        check_frozen_parameters(model,routed,coefficient)
        constants = tensor_state(routed,omit=("up.coefficient",))
        adapter_versions = module_version(routed,skip=coefficient)

        def read(pack):
            return b1_final_logits(model,routed,pack,mixed_precision=mixed_precision)

        with attach(block,routed):
            with torch.no_grad():
                routed.up = stock
                try:
                    before,ref_write = captured_stock_words(read,stock,prompt)
                finally:
                    routed.up = replacement
                starting,active_write = captured_stock_words(read,replacement,prompt)
                require(same_words(before,starting) and ref_write == active_write,
                        "zero coefficient changed the routed stock BF16 write or head words")
                initial_loss = float(F.cross_entropy(starting.float(),target))
            base_bf16 = represented_words(replacement).clone()
            rows = []
            for step in range(steps):
                before_step = coefficient.detach().clone()
                previous_weight = represented_words(replacement).clone()
                with torch.enable_grad():
                    logits = read(prompt)
                    loss = F.cross_entropy(logits.float(),target)
                    require(math.isfinite(float(loss.detach())) and loss.requires_grad,
                            "nonfinite loss or no native backward graph")
                    loss.backward()
                check_frozen_parameters(model,routed,coefficient)
                g = coefficient.grad
                require(g is not None and g.dtype == torch.float32 and torch.isfinite(g).all().item()
                        and torch.count_nonzero(g).item() > 0,"nonfinite or zero native coefficient gradient")
                step_info = scalar_sgd_step(replacement,rate=RATE,max_grad_norm=GRAD_CLIP)
                require(coefficient.grad is None and not same_words(before_step,coefficient)
                        and torch.isfinite(coefficient).all().item(),"scalar SGD did not issue a finite nonzero update")
                require(module_version(model) == base_versions
                        and module_version(routed,skip=coefficient) == adapter_versions,
                        "a frozen parameter or buffer changed identity/version during training")
                issued = represented_words(replacement)
                rows.append({"step":step+1,"generated_ce":float(loss.detach()),**step_info,
                             "changed_bf16_weight_words":int(torch.count_nonzero(issued != previous_weight))})
            with torch.no_grad():
                final = read(prompt)
                final_loss = float(F.cross_entropy(final.float(),target))
                require(math.isfinite(final_loss),"post-step native loss was nonfinite")
            check_frozen_parameters(model,routed,coefficient)
        require(module_version(model) == base_versions and module_version(routed,skip=coefficient) == adapter_versions
                and tensor_state(routed,omit=("up.coefficient",)) == constants
                and tensor_state(archived) == original_adapter,"frozen inputs changed during the committed route trial")
        return {"route":route,"prompt_width":prompt.shape[1],"steps":rows,
                "zero_coefficient_stock_up_words_exact":True,"zero_coefficient_stock_final_vocab_words_exact":True,
                "frozen_model_versions_and_adapter_words_preserved":True,"coefficient_count":coefficient.numel(),
                "initial_generated_ce":initial_loss,"final_generated_ce":final_loss,
                "final_bf16_weight_words_different_from_stock":int(torch.count_nonzero(represented_words(replacement) != base_bf16)),
                "native_final_vocab_words_changed":not same_words(before,final)}


def load_archive(work,fit_authority,model_root,native):
    import live_operator_shape as archive
    from kam_live_token_factorial import LiveTokenAdapter
    from same_rank_core import _parent_basis

    seed,fits = next(archive.registered_fits(work,fit_authority))
    require(seed == SEED and archive.LAYERS[1] == BLOCK-1,"archived fit or block index differs")
    identity, fit = fits[ARM]
    pin = fit["checkpoints"][str(AGE)]
    state = archive.load_state(work/f"adapter-{SEED}-{ARM}-{AGE}.pt",pin,AGE,identity)
    expected = (native.MODEL_ID,native.MODEL_REVISION,(model_root/"model-sha256.txt").read_text(),
                native.REFERENCE_PRECISION["gpu"],native.REFERENCE_PRECISION["torch"],native.REFERENCE_PRECISION["cuda"])
    keys = ("model","revision","model_fingerprints","gpu","torch","cuda")
    require(tuple(identity[key] for key in keys) == expected,"archived fit and admitted native reader differ")
    archived = LiveTokenAdapter(4096,ARM,SEED+BLOCK-1).requires_grad_(False).eval()
    archived.load_state_dict({key.removeprefix("1."):word for key,word in state.items() if key.startswith("1.")},strict=True)
    basis, condition = _parent_basis(archived.up.weight.bfloat16().double())
    return archived,basis,{"seed":SEED,"arm":ARM,"update":AGE,"one_based_block":BLOCK,
                            "checkpoint_sha256":pin,"training_receipt_sha256":fit["training_receipt_sha256"],
                            "fit_authority_sha256":archive.AUTHORITY_PIN,"represented_up_min_over_max":condition}


def write_once(path,value):
    payload = (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    with NamedTemporaryFile(prefix=".rank-native-",dir=path.parent) as file:
        file.write(payload)
        file.flush()
        os.fsync(file.fileno())
        os.link(file.name,path)
    return sha256(payload).hexdigest()


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    verify_imports()
    from route_control import ROUTES, fixed_route_write
    from same_rank_core import scalar_sgd_step

    require(args.protocol_sha256 == PROTOCOL_SHA256,"unregistered generated-only prospect")
    pinned(args.protocol,PROTOCOL_SHA256)
    require(not os.path.lexists(args.out) and args.out.parent.is_dir(),"unused aggregate output path required")
    require((args.phase == "small") == (args.route is None),"small checks all routes; long canaries name exactly one route")
    native = native_helper(args.native_helper)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION,"archived single RTX BF16 CUDA runtime required")
    model_dir = native.admit_model(args.model_root)
    model = native.load_reader(model_dir)
    archived,basis,identity = load_archive(args.fit_work,args.fit_authority,args.model_root,native)
    block = model.model.layers[BLOCK-1]
    mixed = lambda:torch.autocast("cuda",dtype=torch.bfloat16)
    routes = tuple(ROUTES) if args.phase == "small" else (args.route,)
    schedule = SHORT if args.phase == "small" else ((LONG[args.phase],1),)
    rows = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for width,steps in schedule:
            prompt,target = generated_tokens(width,model.config.vocab_size,native.USER_HEADER[0],"cuda")
            for route in routes:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                result = route_trial(model,block,archived,basis,route,prompt,target,steps,
                        fixed_route_write=fixed_route_write,scalar_sgd_step=scalar_sgd_step,mixed_precision=mixed)
                torch.cuda.synchronize()
                rows.append(result | {"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                                       "peak_reserved_bytes":torch.cuda.max_memory_reserved()})
    require(native.native_precision(torch) == native.REFERENCE_PRECISION,"native runtime changed mid-commissioning")
    receipt = {"study":STUDY,"phase":args.phase,"protocol_sha256":PROTOCOL_SHA256,
               "worker_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"source_pins":PINS,
               "native_helper_sha256":NATIVE_HELPER_SHA256,"model_receipt_sha256":native.MODEL_RECEIPT,
               "native_precision":native.REFERENCE_PRECISION,"identity":identity,"routes":rows,
               "generated_tokens_only":True,"real_source_opened":False,"model_quality_measured":False,
               "job_id":os.environ.get("SLURM_JOB_ID")}
    output = write_once(args.out,receipt)
    print(output,args.out.name)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("native-helper","model-root","fit-work","fit-authority","protocol","out"):
        cli.add_argument(f"--{name}",type=Path,required=True)
    cli.add_argument("--protocol-sha256",required=True)
    cli.add_argument("--phase",required=True,choices=("small","2k","8k"))
    cli.add_argument("--route",choices=("soft-odd","top4-odd","top4-silu"))
    run(cli.parse_args())


if __name__ == "__main__":
    main()
