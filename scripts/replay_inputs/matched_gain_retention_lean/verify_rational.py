"""Exact rational checks of the adjustment formula and selected witnesses."""
from fractions import Fraction as Q
from itertools import product

TARGET = Q(3, 200)


def adjust(loss, slope, gain):
    return loss - slope * (gain - TARGET)


def arm(offset, slope, estimated, gain, curvature):
    deviation = gain - TARGET
    residual = curvature * deviation ** 2
    observation = offset + slope * deviation + residual
    return offset, adjust(observation, estimated, gain), abs(slope - estimated) * abs(deviation) + abs(residual)


def check():
    fixed_time = TARGET
    matched_time_a, matched_time_b = TARGET, TARGET / 4
    assert (matched_time_a, 4 * matched_time_b) == (TARGET, TARGET)
    assert 2 * fixed_time < 3 * fixed_time
    assert 3 * matched_time_b < 2 * matched_time_a

    both_equal = Q(1, 40)
    assert Q(1, 200) <= both_equal <= Q(1, 40)
    assert abs(both_equal - TARGET) == Q(1, 100) > Q(1, 250)

    arm_a = arm(Q(1, 10), Q(2), Q(3, 2), Q(1, 40), Q(1))
    arm_b = arm(Q(0), Q(2), Q(3, 2), Q(1, 200), Q(-1))
    assert abs((arm_a[1] - arm_b[1]) - (arm_a[0] - arm_b[0])) == arm_a[2] + arm_b[2]
    at_boundary = arm(Q(1, 200), Q(0), Q(1, 2), Q(1, 40), Q(0))
    assert at_boundary == (Q(1, 200), Q(0), Q(1, 200))

    shapes = product((Q(-1, 100), Q(0), Q(1, 100)), (Q(1, 2), Q(2)), (Q(1, 2), Q(2)),
                     (Q(1, 200), TARGET, Q(1, 40)), (Q(-1), Q(0), Q(1)))
    arms = [arm(*case) for case in shapes]
    qualified = 0
    for (truth_a, estimated_a, bound_a), (truth_b, estimated_b, bound_b) in product(arms, repeat=2):
        truth = truth_a - truth_b
        estimate = estimated_a - estimated_b
        budget = bound_a + bound_b
        assert abs(estimate - truth) <= budget
        if budget < abs(truth):
            assert truth * estimate > 0
            qualified += 1
    assert qualified > 0
    print(f'Exact rational witnesses and {len(arms) ** 2} gap cases passed, including {qualified} sign-separated cases.')


if __name__ == '__main__':
    check()
