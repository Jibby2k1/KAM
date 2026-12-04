"""Generated checks for routing, derivatives, loss, fits and paired decisions."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

import topk_core as core
import topk_metrics as metrics


INVENTED = 9981207


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def panel_parity():
    bank = core.draw_bank(INVENTED, "invented-operands", 64)
    require(core.exact_oracle(bank), "the two-cue teacher must resolve every generated address")
    require(torch.equal(bank.names.sort(dim=1).values, torch.arange(core.G).expand_as(bank.names)),
            "per-family payload classes were not unique")
    require(len({bank.sha(), core.draw_bank(INVENTED, "invented-second-role", 64).sha()}) == 2,
            "generated role names must separate source banks")
    weights = core.init_matrix(INVENTED)
    dense_query = core.one_hot_queries(bank)
    dense_keys = F.one_hot(bank.keys, core.D).sum(dim=2).double()
    actual = core.key_scores(weights, bank)
    ref = torch.einsum("bi,ij,bnj->bn", dense_query, weights, dense_keys)
    torch.testing.assert_close(actual, ref, rtol=1.e-14, atol=1.e-15)
    mean = []
    for condition in ("id", "gold_heavy", "foil_heavy", "singleton"):
        outputs = []
        for mirror in (False, True):
            lay = core.make_layout(bank, condition, mirror)
            require(torch.equal(lay.slots.sort(1).values, core.make_layout(bank, condition).slots.sort(1).values), "mirror lost slots")
            replica_values = bank.values.gather(1, lay.slots[..., None].expand(-1, -1, core.G))
            replica_scores = actual.gather(1, lay.slots)
            arm_reads = [core.sparse_read(actual, bank.values, lay, arm) for arm in core.ARMS]
            for replicate, policy in zip(arm_reads[1:], core.ARMS[1:], strict=True):
                reference = core.literal_group_read(replica_scores, replica_values, lay.slots, lay.priority, policy == "group_mean")
                torch.testing.assert_close(replicate.logits, reference.logits, rtol=1.e-14, atol=2.e-15)
                require(torch.equal(replicate.groups, reference.groups), "closed-form clone group choice differs from literal reference")
            if condition == "singleton":
                require(all(torch.equal(arm_reads[0].logits, item.logits) and torch.equal(arm_reads[0].groups, item.groups)
                            for item in arm_reads[1:]), "all singleton policies must replay bitwise")
            outputs.append(arm_reads)
        require(all(torch.equal(a.logits, b.logits) for a, b in zip(*outputs, strict=True)), "physical mirror changed a presentation")
        mean.append(outputs[0][-1].logits)
    require(all(torch.equal(mean[0], logits) for logits in mean[1:]), "clone repetition changed mean group logits")


def raw_counterexamples():
    bank = core.draw_bank(INVENTED, "invented-counterexample", 1)
    values = bank.values
    layout = core.make_layout(bank, "foil_heavy")
    # The singleton gold tops the key scores, but 3 foil copies outweigh it.
    direction = torch.tensor([[0., 1., .25, .15, .45, -.7, .7, 1.]], dtype=torch.float64)
    matrix_scores = torch.tensor([[.5, 0., -4., -5., -6., -7., -8., -9.]], dtype=torch.float64)
    lone, margin = core.failure_events(matrix_scores)
    require(not lone.item() and margin.item(), "margin event does not hold in its proposed fixture")
    reads = [core.sparse_read(matrix_scores, values, layout, arm) for arm in core.ARMS]
    correct = [core.strict_result(read, bank.target)[0].item() for read in reads]
    require(correct == [False, False, True], "moderate target score lead should test the mean-only rescue")
    close = matrix_scores.clone()
    close[0, 1] = .7
    require(core.failure_events(close)[0].item(), "wrong top group must occupy all slots")
    raw = core.sparse_read(close, values, layout, "slot")
    other = core.sparse_read(close, values, layout, "group_mean")
    require((raw.groups == 1).all().item(), "the native read did not spend all positions on its top foil")
    raw_rank, _, _, raw_fisher = core.read_geometry(raw, direction)
    active_rank, _, _, active_fisher = core.read_geometry(other, direction)
    require(raw_rank.item() == 0 and raw_fisher.item() == 0. and active_rank.item() == 3 and active_fisher.item() > 0.,
            "predicted gradient blind spot or distinct support covariance rank did not appear")
    with torch.enable_grad():
        tangent = direction.clone()
        fn = lambda s: core.sparse_read(s, values, layout, "group_mean").logits
        _, derivative = torch.autograd.functional.jvp(fn, close, tangent, strict=True)
        probability = other.logits.softmax(1)
        ref = (probability * (derivative - (probability * derivative).sum(1, keepdim=True)).square()).sum(1)
        torch.testing.assert_close(ref, active_fisher, rtol=1.e-13, atol=1.e-16)
        zscore = close.clone().requires_grad_(True)
        loss = core.nll(core.sparse_read(zscore, values, layout, "slot"), bank.target).mean()
        gradient, = torch.autograd.grad(loss, zscore)
        require(float(gradient.abs().max()) < 1.e-14, "constant selected raw write produced a nonzero numeric training gradient")



def gate_tie_census():
    bank = core.draw_bank(INVENTED, "invented-crossing-tie-block", 1)
    levels = torch.tensor([[.75, .75, .4, .25, .15, .1, .05, 0.]], dtype=torch.float64)
    for order, group_one_inside in (([0, 1, 2, 3, 4, 5, 6, 7], False), ([1, 0, 2, 3, 4, 5, 6, 7], True)):
        authored = replace(bank, priority=torch.tensor([order], dtype=torch.int64))
        for mirrored in (False, True):
            layout = core.make_layout(authored, "gold_heavy", mirrored)
            candidates = layout.slots.gather(1, layout.presorted_slots)
            _, tied, neighbors = core.ordered_prefix(levels.gather(1, candidates))
            boundary = candidates.gather(1, neighbors)
            require(tied.item() and boundary.tolist() == [[0, 0]], "fixture boundary neighbors must both be replicas of one source")
            output = core.sparse_read(levels, authored.values, layout, "slot")
            require(output.cross_group_kth_tie.item() and ((output.groups == 1).any().item() == group_one_inside),
                    "a distinct source elsewhere in the cutoff block was missed")
    same_source = levels.clone()
    same_source[0, 1] = .7
    outcome = core.sparse_read(same_source, bank.values, core.make_layout(bank, "gold_heavy"), "slot")
    require(outcome.kth_tie.item() and not outcome.cross_group_kth_tie.item(), "same-source copies alone cannot cross the source gate")

def negative_controls():
    directional = core.init_matrix(INVENTED)
    repeats = metrics.panel(INVENTED, "invented-heterogeneous", metrics.CLONES, 16)
    report = metrics.heterogeneous(directional, repeats, "group_mean")
    require(report["fine_observed_source_ids"]["twin_mean_squared_logit_change"] == 0.
            and report["misused_coarse_document_tag"]["twin_mean_squared_logit_change"] > .05,
            "heterogeneous coarse grouping did not expose a count-dependent read")
    separately_distinct = metrics.panel(INVENTED, "invented-corroborating", ("id",), 16)
    teacher = torch.eye(core.D, dtype=torch.float64)
    positive = metrics.corroboration(teacher, separately_distinct, "group_mean")
    require(positive["both_independent_equal_payload_sources_retained"] == 1.,
            "independent same-payload rows must not be collapsed by value")
    prepared = {"clone": repeats, "id": separately_distinct,
                "singleton": metrics.panel(INVENTED, "invented-singleton", ("singleton",), 16)}
    refs = metrics.teacher_report(prepared, core.direction(INVENTED))
    require(refs["analytic_address_oracle_strict"] == 1. and refs["count_only_oracle"]["strict_twins"] == 0.,
            "teacher and count-only oracle controls failed")


def adam_and_bootstrap():
    import run_trial as runner

    moments = {}

    def receive(seed, arm, age, value, adam):
        if age == 64:
            tape = deepcopy(adam.state_dict())
            runner.verify_adam(tape)
            moments[arm] = {"matrix": value.detach().clone(), "optimizer": tape}

    runner.train_seed(INVENTED, (0, 16, 64), 8, receive)
    update = metrics.panel(INVENTED, "invented-update", metrics.CLONES, 32)
    clean = metrics.panel(INVENTED, "invented-step-target", ("singleton",), 32)
    report = metrics.one_step(moments["group_mean"], "group_mean", update, clean)
    require(report["twins_step_words_equal"] and report["actual_between_twin_step_norm"] == 0.
            and report["gold_minus_zero_step_norm"] > 0., "age 64 exact duplicate training step or real moments failed")
    raw = metrics.one_step(moments["slot"], "slot", update, clean)
    require(raw["actual_between_twin_step_norm"] > 0., "altering only physical counts should affect the invented raw continuation")
    paired = []
    for _ in range(12):
        positive = np.array([True] * 256 + [False] * 256)
        negative = np.array([False] * 512)
        paired.append({"slot": (negative, positive), "group_sum": (negative, positive), "group_mean": (positive, positive)})
    a, b = (metrics.primary_intervals(paired, 500) for _ in range(2))
    require(a == b and a["advance"] and a["contrasts"]["id_group_mean_minus_slot"]["gain"] == 0.
            and a["contrasts"]["shift_group_mean_minus_slot"]["gain"] == .5, "paired exact bootstrap decision drifted")
    with TemporaryDirectory() as directory:
        file = Path(directory) / "proof.json"
        expected = runner.write_once(file, b"generated stage bytes\n")
        require(runner.read_pinned(file, expected) == b"generated stage bytes\n", "checksum replay failed")
        try:
            runner.read_pinned(file, "a" * 64)
        except ValueError:
            pass
        else:
            raise AssertionError("incorrect fit authority SHA was accepted")


def guards():
    groups = {"generated_oracle_and_exact_clone_mirror_parity": panel_parity, "score_gradient_and_mass_counterexamples": raw_counterexamples,
              "full_cutoff_tie_block_classification": gate_tie_census,
              "singleton_corroboration_and_heterogeneous_controls": negative_controls, "actual_adamw_and_paired_bootstrap_guards": adam_and_bootstrap}
    for check in groups.values():
        check()
    return dict.fromkeys(groups, True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(guards())
