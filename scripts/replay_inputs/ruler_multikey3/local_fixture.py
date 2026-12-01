"""CPU-only RULER preflight of the complete decode/wire/gold boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from grade_local import clean_bits, effects, normalized_score_api, validate_generation
from common import declared_stop_ids, digest, read, write
from runner import generated, projection


def main():
    basedir = Path(__file__).resolve().parent
    execution = read(basedir / "e154-stage" / "execution.json")
    minimal_gpu = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None), bool=torch.bool,
                                  cat=torch.cat, ones_like=torch.ones_like)
    stops = frozenset((128001, 128009))

    def decode(ids, **options):
        assert options == {"skip_special_tokens": True}
        return str(len(ids))

    tok = SimpleNamespace(decode=decode, pad_token_id=128001, eos_token_id=128001,
                          convert_tokens_to_ids=lambda text: 128009)
    assert declared_stop_ids([128001, 128009], 128001, tok, execution) == stops

    def pad(rows, pad_token):
        assert pad_token == 128001 and len(rows) == 1
        x = torch.tensor(rows)
        return x, torch.ones_like(x, dtype=torch.bool)

    resets = []
    calls = []
    stack = SimpleNamespace(reset=lambda: resets.append(True))
    opaque_net = object()
    prompt = [128000] + [15] * 8063

    def step(model, stack_arg, x, mask, past, use_cache):
        ordinal = len(calls)
        assert model is opaque_net and stack_arg is stack and use_cache and mask.dtype == torch.bool
        assert mask.shape[-1] == len(prompt) + ordinal
        assert x.shape[-1] == (len(prompt) if ordinal == 0 else 1)
        assert past == (None if ordinal == 0 else ordinal)
        calls.append(ordinal)
        full = torch.zeros((1, 128010))
        full[0, 128009 if ordinal == 1 else 13] = 1
        return full, ordinal + 1

    out, receipt, seconds = generated(minimal_gpu, step, pad, opaque_net, stack, tok, prompt, stops, execution)
    assert receipt == {"generated_tokens": 1, "decode_steps": 2, "stop": "eos"} and out == "1"
    assert len(calls) == 2 and len(resets) == 2 and seconds >= 0
    calls.clear()
    resets.clear()
    out, receipt, _ = generated(minimal_gpu, step, pad, opaque_net, stack, tok, prompt, (), execution)
    assert receipt == {"generated_tokens": 128, "decode_steps": 128, "stop": "budget"}
    assert out == "128" and len(calls) == 128 and len(resets) == 2
    assert len(prompt) + receipt["generated_tokens"] == 8192
    try:
        generated(minimal_gpu, step, pad, opaque_net, stack, tok, prompt + [15], (), execution)
    except ValueError as error:
        assert "capacity" in str(error)
    else:
        raise AssertionError("Decoded an over-budget prompt")

    settings = execution["timing"]
    m = {"load_s": .25, "unload_s": .25, "natural": {
        "4096": [{"seconds": .25} for i in range(8)],
        "8192": [{"seconds": .5} for i in range(8)],
    }, "peak": {"allocated_bytes": 100, "reserved_bytes": 200}}
    checks = {str(i): m for i in range(7)}
    p = projection(100., checks, settings, 7)
    assert p["go"] and abs(p["projected_all_in_s"] - 1030.6) < 1e-9
    assert not projection(2500., checks, settings, 7)["go"]
    excessive = dict(m, peak={"allocated_bytes": 100, "reserved_bytes": settings["reserved_cap_bytes"] + 1})
    assert not projection(100., dict(checks, **{"0": excessive}), settings, 7)["go"]

    post, _ = normalized_score_api(basedir / "official-main")
    gold = "deadbeef-1111-4222-a333-444444444444"
    held = clean_bits([gold.upper(), " " + gold, "result " + gold], [[gold]] * 3, post)
    assert held["official"].tolist() == [1, 1, 1] and held["strict"].tolist() == [0, 1, 0]
    seeds = [731201, 731211, 731221]
    per_arm = {"0-untouched-pretrained": {"official": np.zeros(128), "strict": np.zeros(128)}}
    per_arm.update({f"{s}-lower_lr_kl05-{a}": {m: np.ones(128) if a == "kam" else np.zeros(128)
                                              for m in ("official", "strict")} for s in seeds for a in ("kam","dot")})
    report = effects(per_arm, seeds, np.random.default_rng(305197), 128)
    assert report["official"]["kam_minus_dot"]["paired_95_interval_percentage_points"] == [100., 100.]
    assert report["strict"]["dot_minus_untouched"]["percentage_points"] == 0

    with TemporaryDirectory() as d:
        directory = Path(d)
        terminal = directory / "terminal.json"
        write(terminal, {"status": "preflight-stop", "held_truth_opened": False})
        try:
            validate_generation(directory, digest(terminal), execution, {}, {})
        except ValueError as error:
            assert "No complete" in str(error)
        else:
            raise AssertionError("Score validator accepted incomplete outputs")
    print("CPU cached-loop trace, EOS, 8192 boundary, timing admission, score parsing and paired effects passed.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
