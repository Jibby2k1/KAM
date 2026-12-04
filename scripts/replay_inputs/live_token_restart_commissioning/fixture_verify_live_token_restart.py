"""Invented CPU-only checks for the retained restart admission and custody requirements."""

from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn

import verify_live_token_restart as check


def fails(function, expected):
    try:
        function()
    except ValueError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError(f"expected a structural failure for {expected}")


def signed(path):
    return sha256(path.read_bytes()).hexdigest()


class ToyLiveAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(8, 4, bias=False)
        self.up = nn.Linear(4, 8, bias=False)
        self.qkv = nn.Linear(4, 12, bias=False)
        self.out = nn.Linear(4, 4, bias=False)
        self.query_in = nn.Linear(4, 2, bias=False)
        self.query_out = nn.Linear(2, 4, bias=False)
        self.register_buffer("silu", torch.tensor(True), persistent=False)
        self.register_buffer("sparse", torch.tensor(True), persistent=False)


def restart_state(seed, arm, layout, train_pin):
    toy = nn.ModuleList([ToyLiveAdapter(), ToyLiveAdapter()])
    assert tuple((name, tuple(value.shape)) for name, value in toy.named_parameters()) == layout
    optimized = torch.optim.AdamW(toy.parameters(), lr=check.TERMINAL_LR, weight_decay=.01, fused=True)
    for p in toy.parameters():
        p.grad = torch.full_like(p, .25)
    optimized.step()
    optimizer = optimized.state_dict()
    for entry in optimizer["state"].values():
        entry["step"].fill_(check.AGE)
    weights = toy.state_dict()
    ident = {
        "protocol_sha256": train_pin, "model": check.MODEL, "revision": check.REVISION, "seed": seed, "arm": arm,
        "layers": check.LAYERS, "exposure_sha256": "2" * 64, "parameters": sum(p.numel() for p in toy.parameters()),
        "tokens_per_step": 4096, "gpu": check.GPU, "torch": check.TRAIN_TORCH, "cuda": check.TRAIN_CUDA,
        "initial_sha256": "3" * 64, "model_fingerprints": "invented model fingerprints",
    }
    snapshot = {"identity": ident, "adapter": weights, "step": check.AGE}
    history = [{"step": step, "train_seconds": float(i + 1), "train_ce": 1.2 + i * .1,
                "train_kl": -.001 + i * .001, "adapter_sha256": str(i + 4) * 64}
               for i, step in enumerate(check.AGES)]
    restart = {"identity": ident, "adapter": deepcopy(weights), "step": check.AGE,
               "optimizer": optimizer, "train_seconds": history[-1]["train_seconds"], "history": deepcopy(history)}
    training = {"identity": ident, "history": history, "peak_gpu_bytes": 472639}
    return restart, snapshot, training


def generate_work(root, layout, train_spec_pin):
    docket = {"study": check.AUTHORITY_STUDY, "archive_sha256": check.ARCHIVE,
              "training_sha256": train_spec_pin, "token_manifest_sha256": check.CORPUS, "fits": {}}
    supplied = []
    for seed, arm in check.FITS:
        restart, snapshot, training = restart_state(seed, arm, layout, train_spec_pin)
        stem = f"{seed}-{arm}"
        archive = root / f"adapter-{stem}-256.pt"
        torch.save(snapshot, archive)
        snapshot_pin = signed(archive)
        training["history"][-1]["adapter_sha256"] = snapshot_pin
        restart["history"][-1]["adapter_sha256"] = snapshot_pin
        restart_path = root / f"restart-{stem}.pt"
        torch.save(restart, restart_path)
        supplied.append((str(seed), arm, signed(restart_path)))
        record = root / f"train-{stem}.json"
        record.write_bytes(check.canon(training))
        fit = {"exposure_sha256": training["identity"]["exposure_sha256"], "training_receipt_sha256": signed(record),
               "checkpoints": {str(item["step"]): item["adapter_sha256"] for item in training["history"]}}
        docket["fits"].setdefault(str(seed), {})[arm] = fit
    file = root / "fit-authority.json"
    file.write_bytes(check.canon(docket))
    return file, supplied, docket


def structural_cases():
    layout = check.parameters(hidden=8, width=4, bottleneck=2, sites=2)
    restart, snapshot, record = restart_state(check.SEEDS[0], check.ARMS[0], layout, check.TRAINING)
    authority = {"exposure_sha256": record["identity"]["exposure_sha256"],
                 "checkpoints": {str(item["step"]): item["adapter_sha256"] for item in record["history"]}}
    evaluate = lambda value: check.check_restart(value, snapshot, record, check.SEEDS[0], check.ARMS[0], authority, layout)
    result = evaluate(restart)
    assert result["weights_match_independent_snapshot_exactly"] and check.pin(result["current_adamw_state_fingerprint_sha256"])
    assert check.TERMINAL_LR.hex() == "0x1.0c6f7a0b5ed8ep-17" and check.TERMINAL_LR != 8e-6
    assert sum(p.numel() for p in restart["adapter"].values()) == sum(torch.Size(shape).numel() for _, shape in layout)
    assert sum(torch.Size(shape).numel() for _, shape in check.parameters()) == 2_170_880

    cases = (
        ("terminal learning-rate bits", lambda value: value["optimizer"]["param_groups"][0].update(lr=8e-6)),
        ("fused AdamW group options", lambda value: value["optimizer"]["param_groups"][0].update(fused=False)),
        ("fused AdamW group options", lambda value: value["optimizer"]["param_groups"][0].pop("decoupled_weight_decay")),
        ("AdamW hyperparameter", lambda value: value["optimizer"]["param_groups"][0].update(betas=(.8, .999))),
        ("indices are missing", lambda value: value["optimizer"]["param_groups"][0]["params"].reverse()),
        ("scalar step differs", lambda value: value["optimizer"]["state"][0]["step"].fill_(255)),
        ("scalar step differs", lambda value: value["optimizer"]["state"][0].update(step=torch.tensor(256))),
        ("wrong shapes", lambda value: value["optimizer"]["state"][0]["exp_avg_sq"].fill_(-.1)),
        ("nonfinite words", lambda value: value["optimizer"]["state"][0]["exp_avg"].fill_(float("inf"))),
        ("native AdamW", lambda value: value["optimizer"]["state"][1].update(step=torch.tensor(256., dtype=torch.float64))),
        ("restart history", lambda value: value["history"][-1].update(train_kl=.21)),
        ("unexpected fields", lambda value: value.update(rng=torch.get_rng_state())),
        ("parameter names or registration order", lambda value: value.update(adapter=OrderedDict(reversed(value["adapter"].items())))),
        ("parameter words differ", lambda value: value["adapter"][layout[0][0]].fill_(.321)),
        ("overlap storage", lambda value: value["optimizer"]["state"][0].update(exp_avg=value["adapter"][layout[0][0]])),
    )
    for detail, edit in cases:
        mutant = deepcopy(restart)
        edit(mutant)
        fails(lambda: evaluate(mutant), detail)

    # Equality of numerical weights would accept these distinct IEEE-754 words.
    key = layout[0][0]
    snapshot["adapter"][key].view(-1)[0] = 0.
    signed_zero = deepcopy(restart)
    signed_zero["adapter"][key].view(-1)[0] = -0.
    assert torch.equal(snapshot["adapter"][key].view(-1)[:1], signed_zero["adapter"][key].view(-1)[:1])
    fails(lambda: evaluate(signed_zero), "parameter words differ")


def seal_cases():
    layout = check.parameters(hidden=8, width=4, bottleneck=2, sites=2)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        train = root / "training.json"
        train.write_bytes(b'{"fixture":true}\n')
        train_pin = signed(train)
        authority, pins, _ = generate_work(root, layout, train_pin)
        authority_pin = signed(authority)
        with patch.multiple(check, TRAINING=train_pin, AUTHORITY=authority_pin, parameters=lambda: layout):
            report = check.audit_work(root, authority, check.parse_restart_pins(pins))
            assert report["fixed_fits"] == 6 and report["current_restart_file_pins_supplied"]
            assert report["all_restarts_structurally_admitted"] and not report["native_next_step_determinism_checked"]
            assert not report["historical_optimizer_identity_independently_attested"] and not report["training_continuation_run"]
            assert "training_ce" not in check.canon(report).decode()
            path = root / "audit.safe.json"
            pin = check.write_receipt(path, report)
            assert pin == signed(path) and path.stat().st_mode & 0o077 == 0
            fails(lambda: check.write_receipt(path, report), "already exists")
            fails(lambda: check.parse_restart_pins(pins[:-1]), "all six")
            wrong = root / "restart-731201-top4-linear.pt"
            wrong.write_bytes(wrong.read_bytes() + b" ")
            fails(lambda: check.audit_work(root, authority, check.parse_restart_pins(pins)), "independent commitment")


if __name__ == "__main__":
    torch.manual_seed(283)
    torch.set_num_threads(1)
    structural_cases()
    seal_cases()
    print("Invented CPU AdamW state, parameter-word, exact terminal-rate, archive and custody fixtures passed.")
