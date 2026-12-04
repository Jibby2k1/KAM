"""Test blinded stock replay, exact checkpoint lineage, and privacy on invented CPU inputs."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Its local path setup also resolves the original immutable stock helpers.
from fixture_head_geometry import GeneratedAttention, cases_for_fixture, native
from native_intervene import exact_logits, raw_margins
from parameter_geometry_cpu import CheckpointPins, FACTOR_SHAPES
import run_head_origin as origin


def reject(action, message):
    try:
        action()
    except ValueError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError("invalid generated baseline input was accepted")


def check_real_geometry_formulas():
    cases = cases_for_fixture()
    heads, groups, dim = 32, 8, 8
    hook = origin.original.attention_type(GeneratedAttention, head_layout=(heads, groups, dim))(None)
    random = torch.Generator().manual_seed(901232)
    sites = []
    for block in origin.LAYERS:
        projection = torch.nn.Linear(heads * dim, 12, bias=False, dtype=torch.bfloat16)
        projection.weight.copy_(torch.randn(projection.weight.shape, generator=random, dtype=torch.bfloat16))
        sites.append(SimpleNamespace(layer_idx=block, is_causal=True, o_proj=projection))
    cohorts = {
        case["width"]: [
            tuple(torch.randn(2, case["width"], count, dim, generator=random, dtype=torch.bfloat16).transpose(1, 2)
                  for count in (heads, groups, groups))
            for _ in sites
        ] for case in cases
    }

    def infer(tokens, mask):
        assert mask.all()
        width = tokens.size(1)
        carry = (tokens.double() / 64).bfloat16()[:, None, :, None]
        for layer, (q, k, v) in zip(sites, cohorts[width], strict=True):
            use = hook.forward if hook.hooked else native
            result, aux = use(layer, q + carry, k, v, None, dropout=0., scaling=dim**-.5)
            assert aux is None
            after = layer.o_proj(result.reshape(2, width, heads * dim))
            carry = after.mean(-1)[:, None, :, None]
        return after[:, -1, :2].float()

    _, clean = origin.HELD.clean_reference(cases, infer, raw_margins, nullcontext, "cpu")
    signed = origin.original.stock_mass.development.signed_margin_words
    archived = [[signed(pair) for pair in case["worlds"]] for case in clean]
    kwargs = dict(canary=False)
    old_aggregate = origin.original.score(cases, archived, infer, hook, raw_margins, exact_logits,
                                          nullcontext, "cpu", **kwargs)
    rows, aggregate = origin.replay_families(cases, infer, hook, raw_margins, exact_logits, nullcontext, "cpu",
                                            archived_margins=archived)
    origin.verify_endpoint_aggregate(aggregate, old_aggregate, exact_logits)
    assert [record["id"] for record in rows] == [case["id"] for case in cases]
    for measure in ("projected_energy", "source_mass"):
        recalc = torch.zeros((4, heads), dtype=torch.float64)
        for record in rows:
            assert set(record) == {"id", "projected_energy", "source_mass"}
            tensor = torch.tensor(record[measure], dtype=torch.float64)
            assert tensor.shape == (4, heads)
            recalc += tensor
        assert exact_logits(recalc / len(rows), aggregate[measure])

    changed_geometry = deepcopy(old_aggregate)
    changed_geometry["projected_energy"][0][0] += 0.01
    reject(lambda: origin.verify_endpoint_aggregate(aggregate, changed_geometry, exact_logits),
           "differs from the archived FP64 words")
    bad = deepcopy(archived)
    bad[0][0] = signed([0.0, 0.0])
    reject(lambda: origin.replay_families(cases, infer, hook, raw_margins, exact_logits, nullcontext, "cpu",
                                         archived_margins=bad), "historical stock margin parity")

    def perturbed(tokens, mask):
        result = infer(tokens, mask)
        if hook.hooked:
            result[0, 0] += .01
        return result

    reject(lambda: origin.replay_families(cases, perturbed, hook, raw_margins, exact_logits, nullcontext, "cpu"),
           "stock observer changed native A/B")
    assert not hook.hooked
    return rows, aggregate


def check_distinct_groups_and_no_signal():
    assert origin.distinct_kv_share([[10, 9, 8, 7, 3, 2, 1, 0], [0] * 8], kv_heads=2) == [.325, 0.]
    assert origin.distinct_kv_share([[3, 0, 0, 0, 1, 0, 0, 0]], kv_heads=2) == [1.]
    reject(lambda: origin.distinct_kv_share([[0] * 7 + [-1]], kv_heads=2), "nonnegative")
    reject(lambda: origin.distinct_kv_share([[0] * 7], kv_heads=2), "exact KV groups")
    rows = [{"projected_energy": [[1.0] + [0.0] * 31] * 4}, {"projected_energy": [[0.0] * 32] * 4}]
    aggregate = {name: torch.zeros(4, 32) for name in ("projected_energy", "source_mass")}
    result = origin.summarize_profiles(rows, aggregate)
    assert result["mean_distinct_kv_top_two_energy_share_by_block"] == [0.5] * 4
    assert result["positive_family_energy_count_by_block"] == result["zero_family_energy_count_by_block"] == [1] * 4


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_checkpoint_lineage():
    seed = origin.SEEDS[0]
    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        root, source, work = [scratch / name for name in ("model", "source", "work")]
        for directory in (root, source, work):
            directory.mkdir()
        model, revision = "meta-llama/Meta-Llama-3-8B-Instruct", "uf-hpg-2024-04-19"
        (root / "model-origin.txt").write_text(f"{model}\n{revision}\n")
        fake_manifest = "invented-model-fingerprint\n"
        (root / "model-sha256.txt").write_text(fake_manifest)
        parent = {f"{index}.{factor}.weight": torch.zeros(shape, dtype=torch.float32)
                  for index in range(4) for factor, shape in FACTOR_SHAPES.items()}
        endpoint = parent | {"0.down.weight": parent["0.down.weight"] + 0.125}
        parent_file = source / f"adapter-{seed}-top4-linear-256.pt"
        parent_identity = {"seed": seed, "arm": "top4-linear", "model": model, "revision": revision,
                           "model_fingerprints": fake_manifest, "layers": list(origin.ADAPTER_LAYERS),
                           "parameters": origin.TRAINING_IDENTITY["parameters"]}
        torch.save({"step": 256, "identity": parent_identity, "adapter": parent}, parent_file)
        parent_sha = digest(parent_file)
        parent_fingerprint = origin.parameter_fingerprint(parent)
        (source / f"train-{seed}-top4-linear.json").write_text(json.dumps(
            {"identity": parent_identity, "history": [{"step": 256, "adapter_sha256": parent_sha}]}
        ))
        end_identity = origin.TRAINING_IDENTITY | {"seed": seed, "source_checkpoint_sha256": parent_sha,
                                                  "initial_adapter_sha256": parent_fingerprint}
        end_file = work / f"position-adapter-{seed}-endpoint.pt"
        torch.save({"step": 128, "identity": end_identity, "adapter": endpoint}, end_file)
        end_sha = digest(end_file)
        end_fingerprint = origin.parameter_fingerprint(endpoint)
        end_receipt = work / f"position-train-{seed}-endpoint.json"
        end_receipt.write_text(json.dumps(end_identity | {"adapter_sha256": end_sha, "parameter_sha256": end_fingerprint}))
        pins = CheckpointPins(end_sha, parent_sha, end_fingerprint, parent_fingerprint)
        with patch.dict(origin.PINS, {seed: pins}):
            states = origin.read_matched_adapters(root, source, work, seed)
            assert origin.parameter_fingerprint(states["endpoint"]) == end_fingerprint
            assert origin.parameter_fingerprint(states["parent"]) == parent_fingerprint
            assert origin.checkpoint_identities(None, (origin.BASE_ROLE,)) == {
                "untouched": {"checkpoint_sha256": None, "parameter_sha256": None}
            }
            (root / "model-sha256.txt").write_text("different-manifest\n")
            reject(lambda: origin.read_matched_adapters(root, source, work, seed), "registered backbone")


def check_private_tape(rows, aggregate):
    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        args = SimpleNamespace(stage=stage, phase="base", seed=None)
        identity = {"phase": "base", "checkpoint_identities": origin.checkpoint_identities(None, ("untouched",))}
        safe = identity | {"profiles_summary": {"untouched": origin.summarize_profiles(rows, aggregate)}}
        origin.write_result(args, identity, {"untouched": rows}, safe)
        target = stage / "head-origin-base"
        tape, receipt = target / "families.private.json", target / "receipt.safe.json"
        assert tape.stat().st_mode & 0o777 == 0o600 and receipt.stat().st_mode & 0o777 == 0o600
        assert json.loads(tape.read_bytes()) == identity | {"records": {"untouched": rows}}
        published = json.loads(receipt.read_bytes())
        assert published == safe | {"family_tape_sha256": digest(tape)}

        args.phase = "canary"
        canary = {"phase": "canary", "paired_components": 2}
        origin.write_result(args, identity, {"untouched": rows}, canary)
        assert json.loads((stage / "head-origin-canary.safe.json").read_bytes()) == canary
        assert not (stage / "families.private.json").exists()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        generated, stock = check_real_geometry_formulas()
        check_distinct_groups_and_no_signal()
        check_checkpoint_lineage()
        check_private_tape(generated, stock)
    print("Generated CPU WikiSQL stock replay reproduced all four aggregate tensors, checkpoint seals and margin-free tapes.")
