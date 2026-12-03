"""Check the exact score-family construction through the repository's pairwise head."""
import argparse
import json
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0,str(args.repository.resolve(strict=True)))
    from kam.attention import PairwiseAttentionScore

    queries=torch.tensor([[[[1,0],[-1,0],[0,1]]]],dtype=torch.float64)
    keys=torch.tensor([[[[1,0],[-1,0],[0,1],[0,-1]]]],dtype=torch.float64)
    target_metric=torch.tensor([[1.0,2.0]],dtype=torch.float64)
    with torch.inference_mode():
        radial=PairwiseAttentionScore(1,2,score_type="rbf",normalize_qk=True,
                                      bandwidth="fixed",radial_metric="diagonal").double()
        radial.raw_metric.copy_(torch.log(torch.expm1(target_metric-1e-6)))
        plain=PairwiseAttentionScore(1,2,score_type="dot",normalize_qk=True).double()
        lifted=PairwiseAttentionScore(1,3,score_type="dot",normalize_qk=False).double()
        energy=(keys.square()*radial.metric()).sum(-1,keepdim=True)
        lifted_query=torch.cat((queries*radial.metric(), torch.ones_like(queries[...,:1])),dim=-1)
        lifted_key=torch.cat((keys,-energy/2),dim=-1)
        r=radial(queries,keys)
        z=lifted(lifted_query*3**.5,lifted_key)
        d=plain(queries,keys)
        iso=PairwiseAttentionScore(1,2,score_type="rbf",normalize_qk=True,
                                    bandwidth="fixed",radial_metric="isotropic").double()
        iso.raw_metric.copy_(torch.log(torch.expm1(torch.ones_like(iso.raw_metric)-1e-6)))
        rz=(r-r[...,:1])[...,1:]
        ia=iso(queries,keys)
        iso_anchored=(ia-ia[...,:1])[...,1:]
        radial_order=torch.sign(r.unsqueeze(-1)-r.unsqueeze(-2))
        plain_order=torch.sign(d.unsqueeze(-1)-d.unsqueeze(-2))
        p,u,b=(torch.softmax(table,-1) for table in (r,z,d))
        torch.testing.assert_close(r,z,rtol=1e-14,atol=1e-14)
        assert torch.equal(radial_order,plain_order)
        assert torch.linalg.matrix_rank(rz).item()==3 and torch.linalg.matrix_rank(iso_anchored).item()==2
        result = {"generated_only":True,"torch_version":torch.__version__,"dtype":"float64","device":"cpu",
                  "stock_radial_anchored_rank":3,"isotropic_anchored_rank":2,
                  "max_probability_difference_augmented_dot":float((p-u).abs().max()),
                  "native_plain_dot_forward_KL_sum":float((p*(torch.log(p)-torch.log(b))).sum()),
                  "native_plain_dot_all_candidate_orders_match":True,
                  "floating_diagnostic_scope":"score-parity illustration; no fitting or performance claim"}
    print(json.dumps(result,sort_keys=True,separators=(",", ":")))


if __name__=="__main__":
    main()
