"""Score frozen live-token checkpoints on the same already-seen training batches."""

import argparse
import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from fit_probe_layout import AGES, ARMS, BATCHES as ROWS, DOMAINS, ROLE_BATCHES as BATCHES_PER_ROLE
from fit_probe_layout import ROLES, SEEDS, WIDTH, load_probe


STUDY = "kam-live-token-fit-loss-worker-v1"
REPEAT = (0, BATCHES_PER_ROLE - 1)
STATES = (("pretrained", 0), *((arm, age) for arm in ARMS for age in AGES))


def log_probs_at_probe_positions(logits):
    return logits[:, 0::4].float().log_softmax(dim=-1)


def token_losses(logits, targets, teacher_log_p):
    """Return FP32 CE for all targets and forward KL for every fourth target."""
    if logits.ndim != 3 or logits.shape[:2] != targets.shape or targets.ndim != 2:
        raise ValueError("native logits and shifted targets have inconsistent axes")
    ce = F.cross_entropy(logits.flatten(0, 1).float(), targets.reshape(-1), reduction="none")
    student_log_p = log_probs_at_probe_positions(logits) if teacher_log_p is not None else None
    if student_log_p is None:
        # The untreated reference has identically zero self-KL.
        kl = ce.new_zeros(targets[:, 0::4].shape)
    else:
        if student_log_p.shape != teacher_log_p.shape or teacher_log_p.dtype != torch.float32:
            raise ValueError("forward KL did not use the original teacher and probe positions")
        kl = F.kl_div(student_log_p, teacher_log_p, reduction="none", log_target=True).sum(dim=-1)
    return ce.view_as(targets), kl


def domain_means(losses):
    # Each window has the same target count, so averaging window means is
    # equivalent to weighting all observed tokens equally within each domain.
    parts = [value.double().mean(dim=-1).split(ROWS) for value in losses]
    return {domain: {name: float(chunk.mean()) for name, chunk in zip(("ce", "kl"), values, strict=True)}
            for domain, values in zip(DOMAINS, zip(*parts, strict=True), strict=True)}


def exact_loss_replay(first, repeat):
    for state in STATES:
        for a, b in zip(first[state], repeat[state], strict=True):
            if (a.dtype != torch.float32 or b.dtype != torch.float32 or a.shape != b.shape
                    or not torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))):
                raise ValueError("a repeated native token loss vector changed FP32 words")


def verify_registered_model(root, identities):
    from kam_adapter_preservation import LLAMA_ID, LLAMA_SOURCE, digest, model_identity
    from kam_live_token_factorial import GPU

    model, revision, _ = model_identity(root)
    model_path = root / "model"
    receipt = (root / "model-sha256.txt").read_text()
    if (model != LLAMA_ID or model_path.resolve() != LLAMA_SOURCE or not torch.cuda.is_available()
            or torch.cuda.get_device_name() != GPU):
        raise ValueError("this probe requires the registered HPG Llama and original RTX PRO 6000")
    expected = (model, revision, receipt, GPU, str(torch.__version__), torch.version.cuda)
    fields = ("model", "revision", "model_fingerprints", "gpu", "torch", "cuda")
    if any(tuple(identity[key] for key in fields) != expected for identity in identities):
        raise ValueError("model fingerprints or runtime differ from the archived fits")
    entries = {}
    for line in receipt.splitlines():
        stamp, name = line.split()
        if name in entries or Path(name).name != name or len(stamp) != 64:
            raise ValueError("malformed registered model fingerprint file")
        entries[name] = stamp
    weight_names = {path.name for path in model_path.glob("model-*.safetensors")}
    required = weight_names | {"config.json", "model.safetensors.index.json", "tokenizer.json"}
    if len(weight_names) != 4 or not required <= entries.keys():
        raise ValueError("the original model must bind all four shards, tokenizer and config")
    if any(digest(model_path / name) != entries[name] for name in sorted(required)):
        raise ValueError("registered model bytes differ from the checkpoint training identity")
    return model, revision, GPU


def admit_weights(work, probe, seed):
    from kam_adapter_preservation import digest
    from kam_live_token_factorial import fingerprint

    banks, pins = {}, {}
    for arm in ARMS:
        fit = probe.fits[arm]
        pins[arm] = {}
        for age in AGES:
            name = f"{seed}-{arm}"
            path = work / f"adapter-{name}-{age}.pt"
            stamp = fit["checkpoints"][age]
            if digest(path) != stamp:
                raise ValueError("a checkpoint file differs from the archived training commitment")
            saved = torch.load(path, weights_only=True, map_location="cpu")
            if (set(saved) != {"identity", "adapter", "step"} or saved["step"] != age
                    or json.dumps(saved["identity"], sort_keys=True) != json.dumps(fit["identity"], sort_keys=True)):
                raise ValueError("checkpoint metadata differs from the archived training identity")
            state = saved["adapter"]
            if not state or any(value.dtype != torch.float32 or not bool(torch.isfinite(value).all())
                                for value in state.values()):
                raise ValueError("an archived native adapter tensor was nonfinite or changed dtype")
            banks[arm, age] = (state, fingerprint(state))
            pins[arm][str(age)] = stamp
    return banks, pins


class NativeProbe:
    def __init__(self, model, stacks, weights):
        self.model = model
        self.stacks = stacks
        self.weights = weights

    def logits(self, packed):
        from kam_pretrained_adapters import mixed_precision

        with mixed_precision():
            hidden = self.model.model(input_ids=packed[:, :-1], use_cache=False).last_hidden_state
            logits = self.model.lm_head(hidden)
        if (logits.shape != (sum(ROWS), WIDTH, self.model.config.vocab_size)
                or logits.dtype != torch.bfloat16):
            raise ValueError("native full-logit shape or inference precision changed")
        return logits

    @torch.inference_mode()
    def token_vectors(self, batch):
        from kam_live_token_factorial import fingerprint

        packed = torch.as_tensor(batch, device="cuda")
        if packed.dtype != torch.int64 or packed.shape != (sum(ROWS), WIDTH + 1):
            raise ValueError("the probe did not preserve the archived B8 train layout")
        targets = packed[:, 1:]
        for stack in self.stacks.values():
            stack.active = False
        logits = self.logits(packed)
        teacher_log_p = log_probs_at_probe_positions(logits)
        by_state = {STATES[0]: tuple(value.cpu() for value in token_losses(logits, targets, None))}
        del logits
        for arm, age in STATES[1:]:
            stack = self.stacks[arm]
            state, state_stamp = self.weights[arm, age]
            stack.modules.load_state_dict(state, strict=True)
            stack.active = True
            try:
                losses = token_losses(self.logits(packed), targets, teacher_log_p)
                by_state[arm, age] = tuple(value.cpu() for value in losses)
            finally:
                stack.active = False
            if fingerprint(stack.modules.state_dict()) != state_stamp:
                raise ValueError("copying or evaluating a frozen checkpoint changed parameter words")
        if any(not bool(torch.isfinite(value).all()) for pair in by_state.values() for value in pair):
            raise ValueError("a fixed batch had a nonfinite token CE or teacher KL")
        return by_state


def summarize_batch(by_state):
    return {"pretrained": domain_means(by_state[STATES[0]])} | {
        arm: {str(age): domain_means(by_state[arm, age]) for age in AGES} for arm in ARMS
    }


def evaluate_roles(roles, score_batch, *, canary):
    result = {}
    for role in ROLES:
        panel = roles[role]
        if tuple(panel.shape) != (BATCHES_PER_ROLE, sum(ROWS), WIDTH + 1):
            raise ValueError("short or invalid frozen probe role")
        saved, summaries = {}, []
        for index in REPEAT if canary else range(BATCHES_PER_ROLE):
            vectors = score_batch(panel[index])
            if index in REPEAT:
                saved[index] = vectors
            if not canary:
                summaries.append(summarize_batch(vectors))
        for index in REPEAT:
            exact_loss_replay(saved[index], score_batch(panel[index]))
        if not canary:
            result[role] = summaries
    return None if canary else result


def write_receipt(path, payload):
    parent = path.parent.stat()
    if parent.st_uid != os.geteuid() or stat.S_IMODE(parent.st_mode) & 0o777 != 0o700:
        raise ValueError("the worker output directory must be owned and owner-only")
    with NamedTemporaryFile(mode="w", dir=path.parent) as temp:
        json.dump(payload, temp, sort_keys=True, allow_nan=False)
        temp.write("\n")
        temp.flush()
        os.link(temp.name, path)


def run(args):
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint

    if args.out.exists() or args.out.is_symlink():
        raise ValueError("the worker refuses to replace an existing receipt")
    probe = load_probe(args.root, args.work, args.authority, args.seed)
    admitted_layout = json.loads(args.layout.read_bytes())
    if admitted_layout["fit_pins"][str(args.seed)] != probe.pins:
        raise ValueError("native read differs from the CPU-admitted probe layouts")
    identities = [probe.fits[arm]["identity"] for arm in ARMS]
    model_id, revision, gpu = verify_registered_model(args.root, identities)
    weights, pins = admit_weights(args.work, probe, args.seed)
    model, _ = load_registered_model(args.root)
    stacks = {}
    try:
        for arm, identity in zip(ARMS, identities, strict=True):
            stack = stacks[arm] = LiveTokenStack(model, args.seed, arm)
            stack.active = False
            stack.modules.eval().requires_grad_(False)
            if (tuple(identity["layers"]) != layers_for(model)
                    or sum(value.numel() for value in stack.modules.parameters()) != identity["parameters"]
                    or fingerprint(stack.modules.state_dict()) != identity["initial_sha256"]):
                raise ValueError("the native adapter architecture or original initialization changed")
        evaluator = NativeProbe(model, stacks, weights)
        roles = evaluate_roles(probe.roles, evaluator.token_vectors, canary=args.canary)
    finally:
        for stack in stacks.values():
            stack.reset()
            stack.close()

    write_receipt(args.out, {
        "study": STUDY, "phase": "canary" if args.canary else "full", "seed": args.seed,
        "pins": probe.pins, "checkpoint_sha256": pins, "retained_batches_per_role": BATCHES_PER_ROLE,
        "repeated_batch_indices": list(REPEAT), "loss_words_exact": True, "adapter_weights_exact": True,
        "model": model_id, "revision": revision, "job": os.environ.get("SLURM_JOB_ID"), "roles": roles,
        "native_precision": {
            "gpu": gpu, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "logit_dtype": "bfloat16", "score_dtype": "float32", "physical_batch_size": sum(ROWS),
            "sequence_width": WIDTH, "kl_position_start": 0, "kl_position_stride": 4,
        },
    })


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "authority", "layout", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
