"""Generated CPU fixture for the fixed-batch CE, forward KL and replay gate."""

import math

import torch

from run_fit_probe import (
    AGES, ARMS, BATCHES_PER_ROLE, DOMAINS, REPEAT, ROLES, ROWS, STATES, WIDTH,
    domain_means, evaluate_roles, exact_loss_replay, log_probs_at_probe_positions, token_losses,
)


def scalar_oracle(teacher, student, targets, columns):
    def log_probs(row):
        normalizer = math.log(math.fsum(math.exp(x) for x in row))
        return [value - normalizer for value in row]

    teacher_log = [log_probs(row) for row in teacher.tolist()]
    student_log = [log_probs(row) for row in student.tolist()]
    ce = [-row[target] for row, target in zip(student_log, targets.tolist(), strict=True)]
    kl = [math.fsum(math.exp(p) * (p - q) for p, q in zip(teacher_log[i], student_log[i], strict=True))
          for i in columns]
    return torch.tensor(ce, dtype=torch.float64), torch.tensor(kl, dtype=torch.float64)


def check_native_metric_math():
    gen = torch.Generator().manual_seed(9712)
    teacher = torch.randn((sum(ROWS), 10, 7), generator=gen).to(torch.bfloat16)
    student = torch.randn(teacher.shape, generator=gen).to(torch.bfloat16)
    targets = torch.randint(teacher.shape[-1], teacher.shape[:2], generator=gen)
    teacher_log_p = log_probs_at_probe_positions(teacher)
    ce, kl = token_losses(student, targets, teacher_log_p)
    assert ce.shape == (sum(ROWS), 10) and kl.shape == (sum(ROWS), 3)
    assert ce.dtype == kl.dtype == torch.float32
    for i in range(sum(ROWS)):
        ref_ce, ref_kl = scalar_oracle(teacher[i], student[i], targets[i], (0, 4, 8))
        torch.testing.assert_close(ce[i].double(), ref_ce, atol=3e-7, rtol=3e-7)
        torch.testing.assert_close(kl[i].double(), ref_kl, atol=3e-7, rtol=3e-7)
    assert (kl > 0).all()
    _, reverse_kl = token_losses(teacher, targets, log_probs_at_probe_positions(student))
    assert not torch.allclose(kl, reverse_kl)
    _, self_kl = token_losses(teacher, targets, teacher_log_p)
    assert torch.count_nonzero(self_kl) == 0
    _, origin_kl = token_losses(teacher, targets, None)
    assert torch.equal(origin_kl, self_kl)
    had = domain_means((ce, kl))
    assert tuple(had) == DOMAINS
    for domain, expected_ce, expected_kl in zip(DOMAINS, ce.split(ROWS), kl.split(ROWS), strict=True):
        torch.testing.assert_close(had[domain]["ce"], float(expected_ce.double().mean()), atol=1e-15, rtol=1e-15)
        torch.testing.assert_close(had[domain]["kl"], float(expected_kl.double().mean()), atol=1e-15, rtol=1e-15)


def expect_replay_failure(action):
    try:
        action()
    except ValueError as exc:
        assert "FP32 words" in str(exc)
    else:
        raise AssertionError("oracle must reject repeated loss words that drift")


def check_schedule_and_replay():
    base = torch.arange(BATCHES_PER_ROLE, dtype=torch.int64).view(-1, 1, 1)
    roles = {role: (base + offset * BATCHES_PER_ROLE).expand(-1, sum(ROWS), WIDTH + 1)
             for offset, role in enumerate(ROLES)}
    seen = []

    def score(batch):
        id_number = int(batch[0, 0])
        seen.append(id_number)
        return {state: (torch.full((sum(ROWS), 3), float(id_number + i)),
                        torch.full((sum(ROWS), 2), float(i))) for i, state in enumerate(STATES)}

    full = evaluate_roles(roles, score, canary=False)
    assert seen == [*range(BATCHES_PER_ROLE), *REPEAT, *range(BATCHES_PER_ROLE, BATCHES_PER_ROLE * 2),
                    *(i + BATCHES_PER_ROLE for i in REPEAT)]
    assert full["choose"][9]["pretrained"]["wiki"] == {"ce": 9.0, "kl": 0.0}
    assert full["verify"][4][ARMS[-1]][str(AGES[-1])]["math"] == {"ce": 28.0, "kl": 8.0}
    seen.clear()
    assert evaluate_roles(roles, score, canary=True) is None
    verify_repeat = [i + BATCHES_PER_ROLE for i in REPEAT]
    assert seen == [*REPEAT, *REPEAT, *verify_repeat, *verify_repeat]

    first = score(roles["choose"][0])
    repeat = score(roles["choose"][0])
    exact_loss_replay(first, repeat)
    repeat[STATES[0]][1][0, 0] = -0.0
    expect_replay_failure(lambda: exact_loss_replay(first, repeat))


if __name__ == "__main__":
    check_native_metric_math()
    check_schedule_and_replay()
    print("generated fixed-probe CE, forward KL, batched domain means and replay gates pass")
