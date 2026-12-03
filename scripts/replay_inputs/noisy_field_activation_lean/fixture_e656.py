"""Independent exact replay of field counts, softmax means, and ridge sign witnesses."""

from fractions import Fraction as Q
from itertools import combinations, product
import json


def powerset(values):
    for width in range(len(values) + 1):
        yield from combinations(values, width)


def score(matrix, query, key):
    return sum(matrix[i][j] for i, j in zip(query, key, strict=True))


def count(query, key, cell):
    return sum(pair == cell for pair in zip(query, key, strict=True))


def probabilities(matrix, query, bank):
    scores = [score(matrix, query, key) for key in bank]
    # Matrix entries are measured in log(2)/2. The fixtures use equal parity scores.
    span = [value - scores[0] for value in scores]
    assert all(value % 2 == 0 for value in span)
    mass = [Q(2) ** (value // 2) for value in span]
    return tuple(value / sum(mass) for value in mass)


def numerator(matrix, query, bank, gold, cell):
    p = probabilities(matrix, query, bank)
    observed = count(query, gold, cell)
    return sum(m * (observed - count(query, key, cell)) for key, m in zip(bank, p, strict=True))


def exact_catalog():
    addresses = tuple(product(range(2), repeat=2))
    checks = {key: 0 for key in ('candidate_probability_floor', 'partition_derivative',
                                'decomposition', 'local_budget')}
    for m, q in product((((2,-2),(4,0)), ((-2,0),(0,2))), addresses):
        for extra in powerset(tuple(k for k in addresses if k != q)):
            bank = (q, *extra)
            observed_p = probabilities(m, q, bank)
            points = [score(m, q, k) for k in bank]
            lo, hi = min(points), max(points)
            floor = Q(2) ** ((lo-hi)//2) / len(bank)
            assert min(observed_p) >= floor
            checks['candidate_probability_floor'] += len(bank)
            absolute_mass = tuple(Q(2) ** (v//2) for v in points)
            for g, i, j in product(bank, range(2), range(2)):
                cells = [count(q, k, (i,j)) for k in bank]
                actual = -numerator(m, q, bank, g, (i,j))
                # Derivative of partition polynomial in the factor applied to one coordinate.
                poly = [sum(w for c, w in zip(cells, absolute_mass, strict=True) if c == d) for d in range(3)]
                slope = sum(i * p for i, p in enumerate(poly))
                assert actual == slope / sum(poly) - count(q,g,(i,j))
                checks['partition_derivative'] += 1
            for g, i, cross in product(bank, range(2), (False, True)):
                def feature(key):
                    return count(q,key,(i,i)) - cross * count(q,key,(i,1-i))
                clean = sum(p * (feature(q)-feature(k)) for p,k in zip(observed_p,bank,strict=True))
                dirty = sum(p * (feature(g)-feature(k)) for p,k in zip(observed_p,bank,strict=True))
                deficit = feature(q) - feature(g)
                assert dirty == clean - deficit
                checks['decomposition'] += 1
                activated = any(qpos == i != kpos for k in bank for qpos,kpos in zip(q,k,strict=True))
                expected = (floor if activated else 0) - ((4 if cross else 2) if g != q else 0)
                assert dirty >= expected
                checks['local_budget'] += 1
    return checks


def assert_stationary(matrix, train, ridge_in_log2):
    # matrix is in log(2)/2; the ridge coefficient has units 1/log(2).
    for cell in product(range(2), repeat=2):
        grad = sum(w * numerator(matrix,q,bank,g,cell) for q,bank,g,w in train)
        assert grad == ridge_in_log2 * Q(matrix[cell[0]][cell[1]],2)


def constructed_controls():
    q,b_decoy,a_decoy = (0,1),(0,0),(1,1)
    ordinary,rare=(q,b_decoy),(q,a_decoy)
    native_free=[]
    for bmargin in (1,3,5,9,17,33):
        common=Q(bmargin * (2**bmargin+1),3)
        assert common.denominator == 1
        matrix = ((-1,1),(-bmargin,bmargin))
        assert score(matrix,q,q)-score(matrix,q,a_decoy) == -2
        assert all(numerator(matrix,q,ordinary,q,(0,k)) == 0 for k in range(2))
        assert_stationary(matrix, [(q,ordinary,q,common),(q,rare,a_decoy,Q(1))], Q(2,3))
        native_free.append(str(1/(1+common)))
    robust=((1,-1),(-1,1))
    train=[(q,ordinary,q,Q(14)),(q,rare,q,Q(16)),(q,rare,a_decoy,Q(1))]
    assert_stationary(robust,train,Q(28,3))
    assert_stationary(((0,0),(-33,33)),[(q,ordinary,q,Q(33*(2**33+1),3))],Q(2,3))
    floor=probabilities(robust,q,rare)[1]
    assert floor == Q(1,3)
    assert (16*floor-4)/Q(28,3) == Q(1,7)
    assert (16*floor-2)/Q(28,3) == Q(5,14)
    z=((0,0),(0,0))
    duplicate_loss_grad=-numerator(z,q,(q,a_decoy,a_decoy),q,(0,0))
    unique_loss_grad=-numerator(z,q,rare,q,(0,0))
    assert duplicate_loss_grad == -Q(2,3) and unique_loss_grad == -Q(1,2)
    def at_zero(gold):
        return numerator(((0,0),(0,0)),q,rare,gold,(0,0)) - numerator(((0,0),(0,0)),q,rare,gold,(0,1))
    assert at_zero(q) == 1 and at_zero(a_decoy) == -1
    return {'stationary_negative_a_log2':-1,'stationary_forced_rare_corruption_fractions':native_free,
            'before_rare_case_a_log2':0,'positive_stationary_a_log2':1,'coarse_lower_log2':'1/7',
            'exact_penalty_lower_log2':'5/14','flipped_count_sign_at_zero':True,
            'duplicate_slots_derivative':str(duplicate_loss_grad),'deduplicated_derivative':str(unique_loss_grad)}


if __name__ == '__main__':
    print(json.dumps({'scope':'generated exact arithmetic','catalog':exact_catalog(),
                      'controls':constructed_controls()},sort_keys=True,separators=(',',':')))
