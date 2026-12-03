"""Exact and high-precision replay for the local effect of fixed-key refitting."""
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import json
import random


def weighted(p, x, y=None):
    if y is None:
        return sum(a * b for a, b in zip(p, x, strict=True))
    return sum(a * b * c for a, b, c in zip(p, x, y, strict=True))


def center(p, x):
    mean = weighted(p, x)
    return tuple(a - mean for a in x)


def solve(matrix, rhs):
    size = len(rhs)
    rows = [list(row) + [value] for row, value in zip(matrix, rhs, strict=True)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(rows[row][col]))
        if rows[pivot][col] == 0:
            raise ArithmeticError("singular linear system")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        value = rows[col][col]
        rows[col] = [entry / value for entry in rows[col]]
        for row in range(size):
            if row == col:
                continue
            scale = rows[row][col]
            rows[row] = [a - scale * b for a, b in zip(rows[row], rows[col], strict=True)]
    return tuple(row[-1] for row in rows)


def gram(p, columns):
    return tuple(tuple(weighted(p, x, y) for y in columns) for x in columns)


def basis(p, columns):
    selected = []
    for column in columns:
        options = selected + [center(p, column)]
        try:
            solve(gram(p, options), [Fraction(0)] * len(options))
        except ArithmeticError:
            continue
        selected = options
    return tuple(selected)


def project(p, columns, h):
    independent = basis(p, columns)
    z = center(p, h)
    coefficients = solve(gram(p, independent), [weighted(p, x, z) for x in independent])
    fitted = tuple(
        sum(weight * x for weight, x in zip(coefficients, row, strict=True))
        for row in zip(*independent, strict=True)
    ) if independent else (Fraction(0),) * len(p)
    return independent, fitted, tuple(a - b for a, b in zip(z, fitted, strict=True))


def make_banks():
    rng = random.Random(694013)
    for _ in range(256):
        count = rng.randrange(8, 13)
        dimensions = rng.randrange(2, 5)
        integer_weights = [rng.randrange(1, 10) for _ in range(count)]
        p = tuple(Fraction(v, sum(integer_weights)) for v in integer_weights)
        keys = [tuple(rng.randrange(-4, 5) for _ in range(dimensions)) for _ in p]
        metric = [rng.randrange(1, 6) for _ in range(dimensions)]
        columns = tuple(tuple(values) for values in zip(*keys, strict=True))
        energy = tuple(-Fraction(sum(m*k*k for m, k in zip(metric, row, strict=True)), 2)
                       for row in keys)
        values = tuple(rng.randrange(-6, 7) for _ in p)
        yield p, columns, energy, values


def exact_check(p, columns, h, values):
    independent, fitted, residual = project(p, columns, h)
    z = center(p, h)
    slope = tuple(weight * r for weight, r in zip(p, residual, strict=True))
    variance = weighted(p, residual, residual)
    visible = weighted(p, values, residual)
    assert sum(slope) == 0
    assert all(weighted(p, key, residual) == 0 for key in columns)
    assert weighted(p, fitted, residual) == 0
    assert weighted(p, z, z) == weighted(p, fitted, fitted) + variance
    assert weighted(p, h, residual) == variance
    assert weighted(p, [-x for x in h], residual) == -variance
    assert sum(a*a / weight for a, weight in zip(slope, p, strict=True)) == variance
    pairwise_read = sum(
        p[i] * p[j] * (values[i] - values[j]) * (residual[i] - residual[j]) / 2
        for i, j in product(range(len(p)), repeat=2)
    )
    assert pairwise_read == visible
    sheared = (tuple(a + 2*b for a, b in zip(columns[0], columns[1], strict=True)), *columns[1:])
    assert project(p, sheared, h)[2] == residual
    assert project(p, (*columns,columns[0]), h)[2] == residual
    span_direction = [x + 7 for x in columns[0]]
    assert all(r == 0 for r in project(p, columns, span_direction)[2])
    return independent, slope, visible, variance


def decimal(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def probability(base, scores):
    maximum = max(scores)
    raw = [prior * (score - maximum).exp() for prior, score in zip(base, scores, strict=True)]
    total = sum(raw)
    return tuple(x / total for x in raw)


def moments(p, columns):
    return tuple(weighted(p, x) for x in columns)


def moment_fit(base, keys, target):
    columns = tuple(zip(*keys, strict=True))
    target_means = moments(target, columns)
    theta = (Decimal(0),) * len(columns)
    tolerance = Decimal('1e-48')

    def evaluate(candidate):
        scores = [sum(a * b for a, b in zip(row, candidate, strict=True)) for row in keys]
        estimate = probability(base, scores)
        means = moments(estimate, columns)
        gradient = tuple(a - b for a, b in zip(means, target_means, strict=True))
        return estimate, gradient

    for _ in range(60):
        estimate, gradient = evaluate(theta)
        max_residual = max(map(abs, gradient), default=Decimal(0))
        if max_residual < tolerance:
            return estimate, max_residual
        hessian = gram(estimate, [center(estimate, x) for x in columns])
        step = solve(hessian, gradient)
        for shrink in range(40):
            scale = Decimal(2)**(-shrink)
            proposal = tuple(a - scale * b for a, b in zip(theta, step, strict=True))
            _, new_gradient = evaluate(proposal)
            if max(map(abs, new_gradient)) < max_residual:
                theta = proposal
                break
        else:
            raise ArithmeticError("no residual-decreasing moment step")
    raise ArithmeticError("moment tolerance not reached")


def kl(p, q):
    return sum(x * (x / y).ln() for x, y in zip(p, q, strict=True))


def measure(case, analytical, t):
    p, _, h, values = case
    independent, slope, read, variance = analytical
    base = tuple(map(decimal, p))
    keys = tuple(zip(*(tuple(map(decimal, col)) for col in independent), strict=True))
    target_plus = probability(base, [t * decimal(x) for x in h])
    target_minus = probability(base, [-t * decimal(x) for x in h])
    fit_plus, error_plus = moment_fit(base, keys, target_plus)
    fit_minus, error_minus = moment_fit(base, keys, target_minus)
    residual_plus = tuple(x-y for x,y in zip(target_plus, fit_plus, strict=True))
    residual_minus = tuple(x-y for x,y in zip(target_minus, fit_minus, strict=True))
    difference = tuple((x-y)/(2*t) for x,y in zip(residual_plus, residual_minus, strict=True))
    read_difference = sum(x*y for x,y in zip(difference, values, strict=True))
    curvature = (kl(target_plus, fit_plus) + kl(target_minus, fit_minus)) / t**2
    err_p = max(abs(x-decimal(y)) for x,y in zip(difference,slope,strict=True))
    return (err_p,abs(read_difference-decimal(read)),abs(curvature-decimal(variance)),
            max(error_plus,error_minus))


def matched_null():
    p = (Fraction(1,4),) * 4
    k = (-1,0,1,2)
    h = tuple(-Fraction(x*x,2) for x in k)
    v = (-1,3,-3,1)
    _, _, value_slope, _ = exact_check(p, (k, (2,0,-2,-4)), h, v)
    assert weighted(p, v) == weighted(p,k,v) == weighted(p,[x*x for x in k],v) == 0
    assert value_slope == 0
    second = weighted(p,[x*x for x in h],v)
    assert second == Fraction(3,4)
    t = Decimal('0.0001')
    base = tuple(map(decimal,p))
    target = probability(base,[t*decimal(x) for x in h])
    fit,_ = moment_fit(base,[(Decimal(x),) for x in k],target)
    gap = sum((x-y)*value for x,y,value in zip(target,fit,v,strict=True))
    assert gap > 0
    return {"value_read_first_derivative":str(value_slope),
            "value_read_second_derivative":str(second),
            "nonzero_positive_value_gap_at_1e-4":format(gap,'.12E')}


def main():
    with localcontext() as ctx:
        ctx.prec = 70
        doses = tuple(map(Decimal,('0.01','0.005','0.0025')))
        names = ("probability_derivative_max_abs", "value_derivative_abs", "kl_second_derivative_abs",
                 "moment_fit_residual_max_abs")
        peak = [[Decimal(0)]*len(names) for _ in doses]
        ranks = {d:0 for d in range(1,5)}
        nonzero = 0
        for index, case in enumerate(make_banks()):
            analytical = exact_check(*case)
            ranks[len(analytical[0])] += 1
            nonzero += analytical[-1] > 0
            if index < 16:
                for i,t in enumerate(doses):
                    err = measure(case,analytical,t)
                    peak[i] = [max(a,b) for a,b in zip(peak[i],err,strict=True)]
        measured = {str(t):{name:format(value,'.12E') for name,value in zip(names,row,strict=True)}
                    for t,row in zip(doses,peak,strict=True)}
        result = {"exact_generated_only":True,"base_seed":694013,"rational_banks":sum(ranks.values()),
                  "independent_centered_dimensions":ranks,"nonzero_score_residual_banks":nonzero,
                  "numerically_measured_banks":16,"decimal_precision":ctx.prec,
                  "worst_absolute_error_across_banks":measured,
                  "orthogonal_value_control":matched_null()}
        print(json.dumps(result,sort_keys=True,separators=(',',':')))


if __name__ == '__main__':
    main()
