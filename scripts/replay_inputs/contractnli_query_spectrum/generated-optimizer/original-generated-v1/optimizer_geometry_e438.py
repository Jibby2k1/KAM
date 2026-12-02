"""Generated-only four-arm score/optimizer canary and staged coefficient maps."""
from argparse import ArgumentParser

import numpy as np
import torch

from spectrum_e438 import canonical, compare_geometry

ARMS=("direct", "lifted_table", "shared16", "shared17")
N_SEEDS=5
STEPS=16
SCALE=20.
EPS=3e-5


class GeometryHead(torch.nn.Module):
    """Canonical learned residual and unchanged role-native base dot score."""
    def __init__(self, mode, Q, Qplus, U17):
        super().__init__()
        if mode not in ARMS or Q.shape[0]!=17 or Qplus.shape!=Q.T.shape or U17.shape!=(Q.shape[1],17):
            raise ValueError("fixed_geometry_shape_or_arm")
        self.mode=mode
        self.register_buffer("canonical_query",Q)
        if mode in ("direct","lifted_table"):
            self.table=torch.nn.Parameter(torch.zeros_like(Q))
            if mode=="lifted_table":
                # Compose the two frozen linear maps once. The actual trainable
                # optimizer coordinates remain the same table in both arms.
                self.register_buffer("cast_selector",Q@Qplus)
        else:
            r=16 if mode=="shared16" else 17
            self.u=torch.nn.Parameter(U17[:,:r].clone())
            self.v=torch.nn.Parameter(torch.zeros_like(self.u))

    def coefficients(self):
        if self.mode=="direct":
            return self.table
        if self.mode=="lifted_table":
            return self.cast_selector@self.table
        return (self.canonical_query@self.u)@self.v.T

    def forward(self, q_native, keys, refs):
        unchanged=torch.bmm(keys,q_native.unsqueeze(-1)).squeeze(-1)
        effective=self.coefficients()
        new=torch.bmm(keys,effective[refs].unsqueeze(-1)).squeeze(-1)
        return SCALE*(unchanged+new),effective


def peak(x):
    return float(x.detach().abs().max().cpu())


def loss(logits, positives, live, beta):
    positive_count=positives.sum(dim=1)
    restricted=logits.masked_fill(~live,float("-inf"))
    mean=(logits*positives).sum(dim=1)/positive_count
    return (torch.logsumexp(restricted,dim=1)-mean).mean()+(.01/2)*beta.square().sum(dim=1).mean()


def synthetic(seed, dtype, device):
    stream=np.random.default_rng(seed)
    q=stream.standard_normal((17,23))
    q=(q/np.linalg.norm(q,axis=1,keepdims=True)).astype(np.float32)
    receipt,pinv=compare_geometry(q,q.copy())
    assert receipt["status"]=="admitted"
    ten=lambda x:torch.tensor(x,dtype=dtype,device=device)
    init=ten(stream.standard_normal((23,17))/np.sqrt(23.))
    Q,P=ten(q),ten(pinv)
    heads={a:GeometryHead(a,Q,P,init) for a in ARMS}
    states={a:torch.optim.AdamW(h.parameters(),lr=.01,weight_decay=0,betas=(.9,.98),eps=1e-8,
                               foreach=False,fused=False) for a,h in heads.items()}
    assert torch.equal(heads["shared16"].u,heads["shared17"].u[:,:16])
    assert sum(p.numel() for p in heads["direct"].parameters())==17*23
    assert sum(p.numel() for p in heads["shared16"].parameters())==2*16*23
    assert sum(p.numel() for p in heads["shared17"].parameters())==2*17*23
    largest=dict(logits=0.,effective_beta=0.,gradient=0.,coefficient=0.,moment=0.,square_moment=0.)
    def diff(name,a,b):
        largest[name]=max(largest[name],peak(a-b))
    for j in range(STEPS):
        refs=torch.tensor(stream.integers(0,17,size=13),dtype=torch.long,device=device)
        inp=Q[refs]
        K=stream.standard_normal((13,7,23))
        K=ten(K/np.linalg.norm(K,axis=2,keepdims=True))
        positions=np.arange(7)[None,:]
        mask=positions<stream.integers(3,8,size=(13,1))
        live=torch.tensor(mask,dtype=torch.bool,device=device)
        positives=torch.tensor((positions==0)|(((j%2)==0)&(positions==2)),dtype=torch.bool,device=device).expand(13,-1)
        assert bool((positives<=live).all())
        saved={}
        for a,head in heads.items():
            opt=states[a]
            opt.zero_grad(set_to_none=True)
            y,B=head(inp,K,refs)
            saved[a]=(y,B)
            if j==0:
                assert torch.equal(y,SCALE*torch.bmm(K,inp.unsqueeze(-1)).squeeze(-1))
            loss(y,positives,live,B).backward()
            opt.step()
        t,lt=heads["direct"],heads["lifted_table"]
        ofirst,osx=(states[k].state[heads[k].table] for k in ARMS[:2])
        diff("logits",saved["direct"][0],saved["lifted_table"][0])
        diff("effective_beta",saved["direct"][1],saved["lifted_table"][1])
        diff("gradient",t.table.grad,lt.table.grad)
        diff("coefficient",t.table,lt.table)
        diff("moment",ofirst["exp_avg"],osx["exp_avg"])
        diff("square_moment",ofirst["exp_avg_sq"],osx["exp_avg_sq"])
        assert int(ofirst["step"].item())==int(osx["step"].item())==j+1
    all_keys=ten(stream.standard_normal((25,23)))
    beta=t.table.detach()
    score_lift_error=peak((Q@(P@beta))@all_keys.T-beta@all_keys.T)
    # Test the distinct dense single-factor SGD map via a direct autograd step.
    w=torch.nn.Parameter(ten(stream.standard_normal((23,23))))
    cotangent=ten(stream.standard_normal((17,23)))
    prior=(Q@w).detach()
    ((Q@w)*cotangent).sum().backward()
    native_error=peak(Q@(w.detach()-.02*w.grad)-prior+.02*(Q@Q.T)@cotangent)
    mode_matched_error=peak(Q@(w.detach()-.02*P@cotangent)-prior+.02*cotangent)
    # Full observed rank can represent a 17-direction table, which width 16 cannot.
    full=ten(np.eye(17,23))
    rank=int(torch.linalg.matrix_rank(full).item())
    assert rank==17 and peak(Q@(P@full)-full)<EPS
    return {"paired_max_abs_by_quantity":largest,"offline_score_lift_max_abs":score_lift_error,
            "dense_native_sgd_gram_map_max_abs":native_error,
            "dense_pinv_sgd_coefficient_map_max_abs":mode_matched_error,
            "independent_17_direction_target_rank":rank,"all_zero_initial_residuals":True,
            "shared16_exact_prefix_of_17":True,
            "max_abs_gate_passes":max((*largest.values(),score_lift_error,native_error,mode_matched_error))<=EPS}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows={str(dtype).split(".")[-1]:[synthetic(seed,dtype,args.device) for seed in
                                   (438013,438031,438043,438057,438069)] for dtype in (torch.float64,torch.float32)}
    gate=all(x["max_abs_gate_passes"] for r in rows.values() for x in r)
    summary={name:{k:max(x["paired_max_abs_by_quantity"][k] for x in cells)
                   for k in cells[0]["paired_max_abs_by_quantity"]} for name,cells in rows.items()}
    print(canonical({"study":"kam-e438-generated-coefficient-optimizer-fixture-v1","source":"generated_only",
          "device":args.device,"torch":str(torch.__version__),"steps":STEPS,"seeds":N_SEEDS,
          "actual_optimizer":"AdamW_weight_decay_zero_no_fused_no_foreach","numeric_gate":EPS,
          "paired_max_abs_over_seeds":summary,"passes_all_gates":gate,"native_inputs_opened":0,
          "numerics":rows}).decode(),end="")
    if not gate:
        raise SystemExit(1)


if __name__=="__main__":
    main()
