#!/usr/bin/env python3
"""Check exposure parity and replay exact-deletion versus native answerability."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import answerability, continuous_interval
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_musique_oracle_answerability import LAYOUTS
from prepare_kam_paired_sufficiency_fit import PROTOCOL
from summarize_kam_distant_ablation import margin_panel
from summarize_kam_native_sufficiency_fit import tie_diagnostics

OBJECTIVES = ("control","pointwise","paired")
READOUTS = ("bf16","float32","factored64")
MATCHED = ("source_checkpoint_sha256","warm_adapter_sha256","warm_parameter_sha256","fit_fixture_sha256",
           "fit_exposure_sha256","input_gate_sha256","teacher_sha256","exposure_sha256","training_manifest_sha256",
           "readout","paired_token_schedule")


def rank(margins):
    scores = margins.sum(axis=-1)
    return (scores>0)+.5*(scores==0)


def run_records(work, fixtures):
    paired = work/"paired-sufficiency-fit"
    spec, cert = (paired/n for n in ("manifest.json","eligibility.json"))
    certificate = read(cert)
    assert certificate["passed"] and certificate["paired_per_depth"]==27
    assert certificate["native_test_sha256"]==digest(fixtures["native"])
    assert certificate["exact_holdout_sha256"]==digest(fixtures["exact"])
    fitting = read(spec)
    identify = {key:{r[key] for r in fitting["cases"]} for key in ("id","family")}
    for name in ("native","exact"):
        for key, group in identify.items():
            assert group.isdisjoint(r[key] for r in read(fixtures[name])["cases"])
    recorded, raw, systems = {}, {}, {}
    for seed in SEEDS:
        control = None
        for obj in OBJECTIVES:
            mark = f"{seed}-{obj}"
            fit_path = work/f"paired-sufficiency-train-{mark}.json"
            eval_path = work/f"paired-sufficiency-eval-{mark}.json"
            fit, outcome = map(read,(fit_path,eval_path))
            assert (fit["protocol"],fit["seed"],fit["objective"])==(PROTOCOL,seed,obj)
            assert fit["sufficiency_weight"]==(.0 if obj=="control" else .25)
            assert fit["fit_fixture_sha256"]==digest(spec) and fit["input_gate_sha256"]==digest(cert)
            assert outcome["adapter_sha256"]==fit["adapter_sha256"] and outcome["fit_receipt_sha256"]==digest(fit_path)
            assert all(outcome[f"{name}_sha256"]==digest(path) for name,path in fixtures.items())
            keys = {k:fit[k] for k in MATCHED}
            assert all(outcome[k]==v for k,v in keys.items())
            assert [r["step"] for r in fit["history"]]==[1,3,8,16,32,64,96,128]
            assert {r["width"] for r in fit["history"]}=={4096,8192}
            if control is None:
                control = keys
            else:
                assert keys==control
            if seed==SEEDS[0]:
                pilot_path = work/f"paired-sufficiency-train-{mark}-pilot.json"
                pilot = read(pilot_path)
                assert all(pilot[k]==v for k,v in keys.items()) and [r["step"] for r in pilot["history"]]==[1,2,3]
                raw[pilot_path.stem]=digest(pilot_path)
            recorded[seed,obj] = outcome["outcomes"]
            raw.update({p.stem:digest(p) for p in (fit_path,eval_path)})
            systems[mark]={"peak_bytes":fit["peak_bytes"],"seconds":fit["history"][-1]["seconds"]}
    return recorded, systems, raw


def estimates(results, dataset, cohort):
    keep = np.asarray(cohort,dtype=bool)
    fam = np.array([r["family"] for r in dataset])[keep]
    matrices = {key:margins[:,keep] for key,margins in results.items()}
    subsets = {key:rank(margins) for key,margins in matrices.items()}
    outcomes = {}
    for precision in READOUTS:
        rows = {obj:answerability(matrices[obj,precision]) | tie_diagnostics(matrices[obj,precision])
                for obj in OBJECTIVES}
        paired = subsets["paired",precision]
        rows["rank_effects"] = {"paired_vs_chance":continuous_interval(paired-.5,fam)} | {
            f"paired_vs_{target}":continuous_interval(paired-subsets[target,precision],fam)
            for target in ("control","pointwise")}
        outcomes[precision] = rows
    return outcomes


def summarize(work):
    fixtures = {"native":work/"native-sufficiency-broad"/"test"/"manifest.json",
                "exact":work/"musique-oracle-answerability"/"manifest.json",
                "language":work/"transfer-manifest.json"}
    dossiers, runtime, raw = run_records(work,fixtures)
    books = [b["id"] for b in read(fixtures["language"])["pg19"]]
    groups = {"native":("4096","8192"),"exact":tuple(LAYOUTS)}
    data = {label:read(fixtures[label])["cases"] for label in groups}
    outcomes = {}
    for policy in ("protected","flash"):
        outcomes[policy] = {}
        for label, layouts in groups.items():
            rows=data[label]
            order=[(r["id"]+"@"+status,r["family"],o) for r in rows for status in CLASSES for o in (0,1)]
            alternatives = {"all":np.ones(len(rows),dtype=bool)}
            if label=="exact":
                alternatives["no_duplicate_witness"] = [not r["same_witness_elsewhere"] for r in rows]
            else:
                alternatives["terminal_retained"] = [not r["terminal_missing"] for r in rows]
            outcomes[policy][label] = {}
            for layout in layouts:
                matrices = {}
                for obj in OBJECTIVES:
                    for precision in READOUTS:
                        values = []
                        for seed in SEEDS:
                            letters=dossiers[seed,obj][policy][label][layout]
                            signed=[r | {"margin":r["margins"][precision]} for r in letters]
                            values.append(margin_panel(signed,order,exact=True).reshape(len(rows),2))
                        matrices[obj,precision]=np.stack(values)
                outcomes[policy][label][layout] = {name:estimates(matrices,rows,mask) for name,mask in alternatives.items()}
        language = {}
        for width in ("4096","8192"):
            language[width]={}
            for obj in OBJECTIVES:
                panels=[dossiers[s,obj][policy]["pg19"][width] for s in SEEDS]
                assert all([r["id"] for r in p]==books for p in panels)
                loss=np.asarray([[r["nll"] for r in p] for p in panels])
                assert np.isfinite(loss).all()
                language[width][obj]=float(np.exp(loss.mean()))
        outcomes[policy]["pg19_perplexity"]=language
    trial=outcomes["protected"]["exact"]["late"]["all"]["factored64"]["rank_effects"]
    chance=trial["paired_vs_chance"]
    passed=(chance["mean_delta"]>=.1 and sum(d>0 for d in chance["by_seed"])>=2
            and all(v["paired_family_bootstrap95_given_seeds"][0]>0 for v in trial.values()))
    return {"protocol":PROTOCOL,"outcomes":outcomes,"primary_pass":passed,"training_systems":runtime,"raw_sha256":raw}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
