"""Exact-rational examples for cutoff choices and clock-grid separation."""

from fractions import Fraction
from itertools import product


def score(penalty, cutoff, issued):
    return issued - penalty * max(0, issued - cutoff)


def exact(cutoff, earlier, later):
    eligible = [time for time in (earlier, later) if time <= cutoff]
    return max(eligible) if eligible else None


def continuous_rank(cutoff, earlier, later, margin):
    if cutoff < earlier:
        return None
    if cutoff == earlier:
        return earlier
    return later if margin(cutoff) >= 0 else earlier


def check_continuous_examples():
    earlier, later = Fraction(0), Fraction(1)

    def margin(q):
        return later if q == earlier else q - later

    distances = tuple(Fraction(1, n) for n in (2, 5, 10, 100, 1000))
    cutoffs = (earlier - 1, earlier, later, *(later + d for d in distances),
               *(later - d for d in distances))
    assert all(continuous_rank(q, earlier, later, margin) == exact(q, earlier, later) for q in cutoffs)
    assert margin(earlier) > 0 and margin(later) == 0
    assert all(-2 * d < margin(later - d) < 0 < margin(later + d) < 2 * d for d in distances)

    for penalty in (-100, -1, 0, 1, 2, 100, 1000):
        cutoff = later - (later - earlier) / (2 * (abs(penalty) + 1))
        assert earlier < cutoff < later and exact(cutoff, earlier, later) == earlier
        assert score(penalty, cutoff, later) > score(penalty, cutoff, earlier)


def check_grid():
    deltas = tuple(map(Fraction, ("1/5", "1/2", "2/3", "1", "2", "3", "11/4")))
    examples = 0
    for step, ticks, excess in product(deltas, range(1, 13), (Fraction(1, 2), 1, 2)):
        horizon = ticks * step
        penalty = ticks + excess
        grid = tuple(i * step for i in range(ticks + 1))
        guaranteed = min(step, penalty * step - horizon)
        error = guaranteed / 3
        for cutoff, current, rival in product(grid, repeat=3):
            if current > cutoff or not (rival < current or rival > cutoff):
                continue
            a, b = score(penalty, cutoff, current), score(penalty, cutoff, rival)
            assert guaranteed <= a - b and b + error < a - error
            if rival <= cutoff:
                assert a - b == current - rival
            examples += 1

    for step in deltas:
        bound = 2 * step
        assert score(2, step, bound) == score(2, step, 0)
        assert score(Fraction(199, 100), step, bound) > score(Fraction(199, 100), step, 0)
        assert score(Fraction(5, 2), step, 0) - score(Fraction(5, 2), step, bound) == step / 2
    return examples


if __name__ == "__main__":
    check_continuous_examples()
    comparisons = check_grid()
    # At query tick j, count prior eligible rivals and all future rivals
    # separately, across seven step sizes and three penalties.
    counted = 21 * sum(j * (j + 1) // 2 + (j + 1) * (n - j)
                       for n in range(1, 13) for j in range(n + 1))
    assert comparisons == counted == 57330
    print(f"Checked {comparisons:,} exact-rational grid comparisons, boundary ties, "
          "adversarial score errors and continuous-cutoff counterexamples.")
