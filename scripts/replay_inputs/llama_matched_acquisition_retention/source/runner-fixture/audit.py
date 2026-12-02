"""Independent CPU computation for the staged E176 code. No source rows, GPU or model weights."""
from hashlib import file_digest
from json import dump
from math import isclose
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

import acquisition as observed
from gauge import GaugeAdamW
import runner

OUT=Path(__file__).resolve().parent


def hash_file(p):
    with open(p,"rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def crafted_paths():
    paths={}
    for s in range(3):
        paths[str(s)]={}
        for ai,arm in enumerate(("kam","dot")):
            gain={age:(float(age)/64)**(1.+.4*ai)*(.023+.007*ai+s*.001) for age in observed.AGES}
            tref={age:age*(1.0+ai*.22+s*.02) for age in observed.AGES}
            slope=.6+ai*.7+s*.08
            paths[str(s)][arm]={
                "new_nll":{str(a):2.-gain[a] for a in gain},
                "wiki_nll":{str(a):2.2+slope*gain[a]+a*.00001 for a in gain},
                "code_nll":{str(a):2.5+(slope-.3)*gain[a] for a in gain},
                "fit_s":{str(a):v for a,v in tref.items()},
            }
    return paths


def selection():
    paths=crafted_paths()
    result=observed.select(paths)
    cap=min(paths[s][a]["fit_s"]["64"] for a in ("kam","dot") for s in paths)
    assert result["fit_time_budget_s"]==cap and result["matched_acquisition_available"]
    for s,p in paths.items():
        values={arm:{age:p[arm]["new_nll"]["0"]-p[arm]["new_nll"][str(age)] for age in observed.AGES}
                for arm in p}
        possibles=[]
        for ka,kg in values["kam"].items():
            for da,dg in values["dot"].items():
                pair=(abs(kg-.015),abs(dg-.015))
                if max(pair)<=.004 and abs(kg-dg)<=.003:
                    possibles.append(([max(pair),abs(kg-dg),max(ka,da),ka+da,ka,da],{"kam":ka,"dot":da}))
        assert result["matched_acquisition"][s]==sorted(possibles,key=lambda x:x[0])[0][1]
        for a in p:
            q=result["matched_fit_time"][s][a]
            assert q["age"]==max(int(age) for age,t in p[a]["fit_s"].items() if t<=cap)
    old_mutation={s:{a:{**p[a],"wiki_nll":{x:v+42.0*int(x) for x,v in p[a]["wiki_nll"].items()}}
                    for a in p} for s,p in paths.items()}
    new=observed.select(old_mutation)
    assert all(new[k]==result[k] for k in ("matched_acquisition","age64","matched_fit_time"))
    assert new["directional_calibration"]!=result["directional_calibration"]
    return result


def fixture_draws(domains, seed, draws):
    gen=np.random.default_rng(seed)
    targets=[]
    for _ in range(draws//128):
        pair=gen.integers(0,3,size=(128,3))
        panels=[gen.integers(0,x.shape[-1],size=(128,x.shape[-1])) for x in domains]
        for i in range(128):
            means=[]
            for data,panel in zip(domains,panels,strict=True):
                row=[]
                for arm in range(2):
                    picked=[data[s,arm,j] for s in pair[i] for j in panel[i]]
                    row.append(sum(picked)/len(picked))
                means.append(row)
            targets.append(means)
    return np.asarray(targets)


def bootstrap():
    seq=np.random.default_rng(1792)
    domain_mean=[(.016,.015),(.001,.013),(.003,.010)]
    domains=[seq.normal(0,.0006,(3,2,n))+np.asarray(center)[None,:,None]
             for n,center in zip((7,5,3),domain_mean,strict=True)]
    observed_means=observed.held_stats(*domains,[{"eligible":True,"beta":x,"observed_gain_range":[.005,.025]} for x in (.6,1.1)],bootstrap_seed=8357,draws=512)
    direct=fixture_draws(domains,8357,512)
    gains=direct[:,0,:]
    old=(direct[:,1,:]+direct[:,2,:])/2
    m=old-(gains-.015)*np.array([.6,1.1])[None,:]
    cases={
        "raw_retention":np.quantile(old[:,0]-old[:,1],(.025,.975)),
        "held_gain":np.quantile(gains[:,0]-gains[:,1],(.05,.95)),
        "slope_adjusted":np.quantile(m[:,0]-m[:,1],(.025,.975)),
    }
    assert np.allclose(cases["raw_retention"],observed_means["raw_retention_kam_minus_dot_95pct"],rtol=0,atol=1e-16)
    assert np.allclose(cases["held_gain"],observed_means["new_gain_kam_minus_dot_90pct"],rtol=0,atol=1e-16)
    assert np.allclose(cases["slope_adjusted"],observed_means["adjusted"]["kam_minus_dot_95pct"],rtol=0,atol=1e-16)
    assert observed_means["new_gain_equivalent"] and observed_means["matched_gain_retention_effect"]
    return {k:v.tolist() for k,v in cases.items()}


def old_fixture(model):
    return sum((p-0.1).square().mean() for p in model.parameters())


class MockSite(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.arm=kind
        self.down=nn.Linear(3,4,bias=False,dtype=torch.float64)
        self.up=nn.Linear(4,3,bias=False,dtype=torch.float64)
        if kind=="dot":
            self.out=nn.Linear(4,4,bias=False,dtype=torch.float64)
        else:
            self.experts=nn.Module()
            self.experts.values=nn.Parameter(torch.rand(6,4,dtype=torch.float64))


class Pack:
    def __init__(self,layers):
        self.modules=layers


def restore():
    torch.set_num_threads(1)
    torch.manual_seed(790)
    exact={}
    for arm in ("kam","dot"):
        original=nn.ModuleList([MockSite(arm),MockSite(arm)])
        optim=torch.optim.AdamW(original.parameters(),lr=.002,fused=False,foreach=False)
        for _ in range(256):
            optim.zero_grad(set_to_none=True)
            old_fixture(original).backward()
            optim.step()
        parent_state={k:v.detach().clone() for k,v in original.state_dict().items()}
        inherited=optim.state_dict()
        alt=nn.ModuleList([MockSite(arm),MockSite(arm)])
        alt.load_state_dict(parent_state,strict=True)
        wrap=GaugeAdamW(alt,inherited,"reference",native_fused=False,expected_step=256)
        nparams=sum(1 for _ in alt.parameters())
        assert all(torch.equal(value,original.state_dict()[name]) for name,value in alt.state_dict().items())
        for i,slot in enumerate(wrap.unscaled_moments()):
            expected=inherited["state"][i]
            assert all(torch.equal(a,expected[x]) for a,x in zip(slot,("step","exp_avg","exp_avg_sq"),strict=True))
        optim.zero_grad(set_to_none=True)
        wrap.zero_grad()
        old_fixture(original).backward()
        old_fixture(alt).backward()
        torch.nn.utils.clip_grad_norm_(original.parameters(),.02,foreach=False)
        optim.param_groups[0]["lr"]=.00001
        optim.step()
        wrap.step(.00001,max_norm=.02)
        for (a,b) in zip(original.parameters(),alt.parameters(),strict=True):
            assert torch.equal(a,b)
        with TemporaryDirectory() as folder:
            root=Path(folder)
            pin=runner.checkpoint_age(root,731201,arm,1,Pack(alt),wrap,{"parent_snapshot_step":256})
            name=root/f"{arm}-1.pt"
            from argparse import Namespace
            seed_dir=root/"seed-731201"
            seed_dir.mkdir()
            name.rename(seed_dir/name.name)
            restored=runner.load_checkpoint(Namespace(work=root),{"sha256_by_age":{"1":pin}},731201,arm,1)
            assert all(torch.equal(value,alt.state_dict()[key]) for key,value in restored.items())
        exact[arm]=nparams
    return exact


def test_support_bug():
    seed_paths={}
    for s in range(3):
        seed_paths[str(s)]={}
        for index,arm in enumerate(("kam","dot")):
            gains={a:0.0 if not a else (.013 if a<20 else .019) for a in observed.AGES}
            seed_paths[str(s)][arm]={
                "new_nll":{str(a):2-g for a,g in gains.items()},
                "wiki_nll":{str(a):2+(.3+index*.7)*g for a,g in gains.items()},
                "code_nll":{str(a):3+(.3+index*.7)*g for a,g in gains.items()},
                "fit_s":{str(a):float(a) for a in gains},
            }
    planned=observed.select(seed_paths)
    slopes=[planned["directional_calibration"][a] for a in ("kam","dot")]
    stats=observed.held_stats(np.tile(np.array([.0115,.012]).reshape(1,2,1),(3,1,4)),
                    np.tile(np.array([.001,.015]).reshape(1,2,1),(3,1,5)),
                    np.tile(np.array([.001,.015]).reshape(1,2,1),(3,1,6)),
                    slopes,bootstrap_seed=1173,draws=128)
    return {"synthetic_dev_support_both_arms":[.013,.019],"fake_held_endpoint_gains":stats["new_gain_by_arm"],
            "out_of_actual_dev_support_qualifies_in_sampled_code":stats["matched_gain_retention_effect"]}


def main():
    digests={p:hash_file(Path(observed.__file__).parent/p) for p in ("acquisition.py","runner.py","e160_core.py","gauge.py")}
    se=selection()
    ci=bootstrap()
    fit=restore()
    extra=test_support_bug()
    report={"source_sha256":digests,"independent_dev_selection_matches_all_clocks":True,
            "old_metrics_do_not_affect_selection":True,"independent_group_draw_bootstrap_matches":ci,
            "cpu_native_moment_restore_and_continuation_parameter_count":fit,
            "counterexample":extra,"protected_assets_or_hpg_opened":False}
    with (OUT/"audit-receipt.json").open("x") as handle:
        dump(report,handle,sort_keys=True,indent=2)
        handle.write("\n")
    print("E176 independent synthetic custody, paired bootstrap and optimizer tests completed.")


if __name__=="__main__":
    main()
