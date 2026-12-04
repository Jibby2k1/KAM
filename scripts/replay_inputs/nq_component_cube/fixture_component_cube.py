"""Generated stock to sealed cube and full CPU two-host replay."""

from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from cube_hooks import CORNERS, HOSTS, OutgoingRowExchange, recombine
from fixture_cube_hooks import Toy
from fixture_review_stock import invented_rows, invented_tape, rejects
import cube_preflight as preflight
import run_component_cube as cube
from run_upstream_stock import NativeLikelihood


DIGEST = "a" * 64
SEED = cube.gate.SEEDS[0]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def custody(root):
    rows = invented_rows()[:3]
    receipts = {seed: {"checkpoints_sha256": {preflight.ARM: {str(preflight.AGE): DIGEST}},
                       "execution_sha256": DIGEST, "native_rows_sha256": DIGEST, "job_id": str(100 + index),
                       "canary_job_id": str(110 + index)} for index, seed in enumerate(cube.gate.SEEDS)}
    lineage = dict.fromkeys(preflight.LINKAGE_FIELDS, DIGEST)
    tapes = dict.fromkeys(cube.gate.SEEDS, invented_tape(rows))
    result, plans = preflight.assemble(tapes, rows, receipts, lineage)
    assert result["continuation_authorized"] and len(plans) == 3
    assert result["all_archive_states"]["cells"] == 36 and result["focal_states"]["cells"] == 9
    assert result["focal_stock"]["mean"] == .25 and result["focal_stock"]["passed"]
    assert result["focal_states"]["statistics"]["bf16_vector_interaction_norm"]["p0_p50_p95_p100"] == [0.] * 4
    muted, denied = preflight.assemble(dict.fromkeys(cube.gate.SEEDS, invented_tape(rows, score_lift=0.)), rows, receipts, lineage)
    assert not muted["continuation_authorized"] and not denied
    directory = root / "preflight"
    preflight.publish(directory, result, plans)
    plan_path, receipt_path = directory / f"cube-plan-{SEED}.private.pt", directory / "preflight.safe.json"
    args = SimpleNamespace(seed=SEED, output_root=root, plan=plan_path, plan_sha256=digest(plan_path), preflight=receipt_path,
                           preflight_sha256=digest(receipt_path), phase="canary", canary_sha256=None)
    linkage = (lineage, {}, rows, {"fit_receipts": {str(seed): item for seed, item in receipts.items()}})
    with patch.object(cube.setup, "read_linkage", return_value=linkage):
        cases, identity = cube.read_stage(args, "900")
        assert [item.row["id"] for item in cases] == [row["id"] for row in rows]
        rejects(lambda: cube.read_stage(args, "100"), "distinct")
        old_plan = args.plan.read_bytes()
        args.plan.write_bytes(old_plan + b'x')
        rejects(lambda: cube.read_stage(args, "900"), "SHA-256")
        args.plan.write_bytes(old_plan)
        bad = deepcopy(plans[SEED])
        expected = {key: value for key, value in plans[SEED].items() if key != "rows"}
        bad["rows"][0]["outgoing"]["RS"][:] = 0
        rejects(lambda: cube.decode_plan(bad, rows, expected), "does not replay")
        bad = deepcopy(plans[SEED])
        bad["rows"].reverse()
        rejects(lambda: cube.decode_plan(bad, rows, expected), "altered an article")
        canary_dir = root / f"cube-canary-{SEED}"
        cube.publish(canary_dir, identity, 2)
        assert not (canary_dir / "cube-scores.private.json").exists()
        args.phase = "cube"
        args.canary_sha256 = digest(canary_dir / "execution.safe.json")
        cases, full = cube.read_stage(args, "901")
        assert len(cases) == len(rows)
    return full


def native_hook_round_trip():
    model = Toy(torch.bfloat16).eval()
    tiny_receiver = 2
    problem = {"id": DIGEST, "target": [5], "receiver": tiny_receiver,
               "views": {"removed": [1, 2, 3, 4, 5], "sham": [2, 7, 3, 4, 5]}}
    prompts = {tuple(value): offset for offset, value in enumerate(problem["views"].values())}
    cutoff = 3

    def mock_answer(adapter, stack, prompt_ids, target_ids, mixed):
        offset = prompts[tuple(prompt_ids)]
        residual = torch.zeros((1, len(prompt_ids) + len(target_ids) - 1, 4), dtype=torch.bfloat16)
        residual[0, tiny_receiver] = torch.tensor([.75 + offset, -.25 - offset, .5, .125], dtype=torch.bfloat16)
        residual[0, cutoff:] = sum(target_ids) / 32.
        result = adapter(residual)[0, tiny_receiver, :].float()
        return NativeLikelihood((-2. + .09 * result[0] - .12 * result[1]).repeat(len(target_ids)))

    stack = SimpleNamespace(modules=[None, model])
    exchange = OutgoingRowExchange(model, tiny_receiver)
    with patch.object(cube, "answer_likelihood", mock_answer):
        hosts = {}
        for host in HOSTS:
            scores, original, _ = cube.observe(exchange, model, stack, None, problem, host)
            hosts[host] = SimpleNamespace(write=original, scores=tuple(scores.summaries()[name] for name in cube.old.METRICS))
        case = cube.CubeCase(problem, hosts, recombine({k: v.write for k, v in hosts.items()}))
        observed = cube.native_case(model, stack, None, case, 0, canary=True, device="cpu")
        rotated = cube.native_case(model, stack, None, case, 3, canary=False, device="cpu")
        assert observed == rotated and len({score["mean"] for score in observed["hosts"]["removed"].values()}) == 4
        assert all(set(cells) == set(CORNERS) for cells in observed["hosts"].values())
        assert not model._forward_hooks and not model._forward_pre_hooks and not model.up._forward_hooks
    return observed


@torch.inference_mode()
def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        identity = custody(root)
        example = native_hook_round_trip()
        result = root / f"cube-{SEED}"
        cube.publish(result, identity, 3, [example] * 3)
        proof = result / "execution.safe.json"
        receipt = cube.native.read_json(proof, digest(proof), private=True)
        assert receipt["cases_evaluated"] == 3 and receipt["all_edit_words_exact"]
        scored = cube.native.read_json(result / "cube-scores.private.json", receipt["score_tape_sha256"], private=True)
        assert scored["rows"] == [example] * 3
    print("invented full 12-state preflight, authorization, both host canaries and sealed native cube ABI passed")


if __name__ == "__main__":
    main()
