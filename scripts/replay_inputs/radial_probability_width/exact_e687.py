"""Exact radial probability-width witness and architecture-independent sanity checks."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def row_gram(matrix):
    return [[sum(a*b for a,b in zip(x,y,strict=True)) for y in matrix] for x in matrix]


def row_center(matrix):
    return [[entry - sum(row)/len(row) for entry in row] for row in matrix]


def rank_det(matrix):
    """Return rank and, for a square matrix, exact determinant."""
    m = [list(map(F,row)) for row in matrix]
    rows, columns = len(m), len(m[0])
    pivot_index = 0
    determinant = F(1)
    for column in range(columns):
        pivot = next((i for i in range(pivot_index, rows) if m[i][column]), None)
        if pivot is None:
            continue
        if pivot != pivot_index:
            m[pivot], m[pivot_index] = m[pivot_index], m[pivot]
            determinant = -determinant
        pivot_value = m[pivot_index][column]
        determinant *= pivot_value
        for i in range(pivot_index+1, rows):
            factor = m[i][column]/pivot_value
            m[i] = [a-factor*b for a,b in zip(m[i],m[pivot_index],strict=True)]
        pivot_index += 1
        if pivot_index == rows:
            break
    return pivot_index, (determinant if pivot_index==rows else F(0)) if rows==columns else None


def distance_fields(queries, keys, metric, scale=F(1)):
    dots, energies = [], [sum(m*k*k for m,k in zip(metric,key,strict=True)) for key in keys]
    for query in queries:
        dots.append([scale*sum(x*y*m for x,y,m in zip(query,key,metric,strict=True)) for key in keys])
    radial = [[value - scale*e/2 for value,e in zip(row,energies,strict=True)] for row in dots]
    return radial, dots, energies


def anchored(matrix):
    return [[value - row[0] for value in row[1:]] for row in matrix]


def compare_all_orders(a, b):
    return all(((u[i]>u[j])-(u[i]<u[j])) == ((v[i]>v[j])-(v[i]<v[j]))
               for u,v in zip(a,b,strict=True) for i,j in combinations(range(len(u)),2))


def strict_gram_floor(gram, floor):
    shifted = [[a - (floor if i==j else 0) for j,a in enumerate(row)] for i,row in enumerate(gram)]
    return all(rank_det([row[:k] for row in shifted[:k]])[1] > 0 for k in range(1,len(shifted)+1))


def exponential_upper(x, terms):
    numerator = F(1)
    total = F(1)
    for i in range(1,terms+1):
        numerator *= x/i
        total += numerator
    return total + (numerator*x/(terms+1))/(1-x/(terms+2))


def main():
    keys = tuple(tuple(map(F,row)) for row in ((1,0),(-1,0),(0,1),(0,-1)))
    queries = keys[:3]
    anisotropic = (F(1),F(2))
    isotropic = (F(1),F(1))
    radial,dot,_ = distance_fields(queries,keys,anisotropic)
    a = anchored(radial)
    assert a == [[-2,F(-3,2),F(-3,2)],[2,F(1,2),F(1,2)],[0,F(3,2),F(-5,2)]]
    rank, det = rank_det(a)
    assert (rank,det) == (3,-8)
    assert compare_all_orders(radial,dot)
    centered = row_center(radial)
    gram = row_gram(centered)
    assert rank_det(gram) == (3,F(16))
    floor = F(1,3)
    assert strict_gram_floor(gram,floor)
    assert max(max(row)-min(row) for row in radial) == 4
    assert exponential_upper(F(4),24) < 55
    probability_floor = F(1,220)
    probability_error_sq_floor = (probability_floor/2)**2 * min(F(1),floor)
    # Known relative bias is the same on both systems. Opposite per-query
    # constants and extra visible keys cannot enter odds within this rectangle.
    time_queries=(9,11,13)
    time_keys=(2,3,4,5)
    bias = [[F((i-j)**2,64) for j in time_keys] for i in time_queries]
    masked_grid = [[value+prior+(i-1)*3 for value,prior in zip(r,b,strict=True)]
                   for i,(r,b) in enumerate(zip(radial,bias,strict=True))]
    odds, bias_odds = anchored(masked_grid),anchored(bias)
    assert [[x-y for x,y in zip(r,b,strict=True)] for r,b in zip(odds,bias_odds,strict=True)] == a
    # With only one pair visible per row, separate freely embedded scalar
    # queries can match any differences on one fixed scalar key inventory.
    edge_visibility = ((0,1),(1,2),(2,3))
    arbitrary_keys = (0,1,2,3)
    for i,(s,t) in enumerate(edge_visibility):
        target = radial[i][t]-radial[i][s]
        scalar_query = target/(arbitrary_keys[t]-arbitrary_keys[s])
        assert scalar_query*arbitrary_keys[t]-scalar_query*arbitrary_keys[s] == target

    iso,_dot,_e = distance_fields(queries,keys,isotropic)
    controls = {"isotropic_unit_keys_rank":rank_det(anchored(iso))[0],
                "affine_query_restriction_rank":rank_det(anchored(radial[:2]))[0],
                "co_spherical_three_key_rank":rank_det(anchored([r[:3] for r in radial]))[0]}
    assert set(controls.values()) == {2}

    # Compare generically without relying on the special coordinate witness.
    # At radius one, each rational parametrized circle point is exact.
    circle=[(F(1-t*t,1+t*t), F(2*t,1+t*t)) for t in (-3,-2,-1,0,1,2,3)]
    checks = 0
    for choice, metric in product(combinations(circle,4), (isotropic,anisotropic,(F(3),F(1)))):
        r, _, e = distance_fields(queries, choice, metric)
        delta = [[x-y for x,y in zip(point,choice[0],strict=True)] for point in choice[1:]]
        lifted = [row+[energy-e[0]] for row,energy in zip(delta,e[1:],strict=True)]
        expected_rank, _det = rank_det(lifted)
        actual_rank, _det = rank_det(anchored(r))
        assert actual_rank == expected_rank and (metric != isotropic or actual_rank == 2)
        checks += 1
    return {
        "exact_generated_only": True,
        "key_and_query_euclidean_unit": all(sum(v*v for v in p)==1 for p in keys+queries),
        "anchored_radial_determinant": str(det),
        "anchored_radial_score_rank": rank,
        "row_centered_gram": [[str(v) for v in row] for row in gram],
        "strict_gram_eigenvalue_lower": str(floor),
        "all_dot_orders_and_ties_match": compare_all_orders(radial,dot),
        "candidate_probability_floor": str(probability_floor),
        "unconditional_probability_l2_squared_lower": str(probability_error_sq_floor),
        "summed_forward_KL_lower": str(probability_error_sq_floor/2),
        "controls": controls,
        "exact_rational_circle_metric_cases": checks,
        "known_relative_lag_and_row_constants_cancel": True,
        "same_teacher_marginals_realized_rank_one_under_visibility": True,
    }


if __name__ == "__main__":
    print(json.dumps(main(),sort_keys=True,separators=(",", ":")))
