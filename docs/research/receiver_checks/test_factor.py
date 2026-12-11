from factor import CODES, components_gold
from itertools import product
import torch
def test_partitions():
    torch.manual_seed(47401)
    n = 7
    a, b = (torch.randn(n, dtype=torch.float64).softmax(0) for _ in range(2))
    for bits in product((False,True),repeat=n):
        hit=torch.tensor(bits)
        norm = 1.0000006
        masses = [p[hit].sum().clamp(max=1.).expand(n) for p in (a,b)]
        scores,err=components_gold(hit,b,norm*a,masses[1],norm*masses[0],norm*a[~hit].sum().expand(n))
        assert err<1e-12
        for code in CODES:
            m,j,k=map(int,code)
            q=torch.zeros_like(a)
            for flag,which in ((hit,j),(~hit,k)):
                if flag.any():
                    q[flag]=(a,b)[m][flag].sum()*(a,b)[which][flag]/(a,b)[which][flag].sum()
            torch.testing.assert_close((-scores[code]).exp(),q,atol=1e-14,rtol=1e-14)
            assert abs(q.sum()-1)<1e-14
if __name__=='__main__':
    test_partitions()
    print('128 supports × 8 recombinations checked')
