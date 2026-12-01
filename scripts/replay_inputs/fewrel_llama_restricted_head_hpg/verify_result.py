"""Verify aggregate restricted-head results without model, prompt, or score rows."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE=Path(__file__).resolve().parent


def require(ok,message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def exact(cell, expected, hidden):
    require(cell["bf16_logit_values"]==expected and 0<=cell["bf16_bit_matches"]<=expected,
            "Unexpected A/B output coverage")
    require(cell.get("bf16_hidden_values") == hidden, "Unexpected hidden audit coverage")
    if hidden is not None:
        require(0<=cell["bf16_hidden_bit_matches"]<=hidden,"Unexpected hidden match count")
    return (cell["bf16_logit_values"]==cell["bf16_bit_matches"]
            and cell["view_decision_or_tie_changes"]==cell["view_tie_status_changes"]
            ==cell["pooled_decision_or_tie_changed"]==0
            and cell.get("bf16_hidden_values")==cell.get("bf16_hidden_bit_matches"))


def verify(work):
    paths={name:work/f"{name}.json" for name in ("input-seal","generated-fixture","fidelity","aggregate")}
    source, generated, fidelity, result = (load(paths[name]) for name in paths)
    plan=load(HERE/"protocol.json")
    require(digest(paths["input-seal"])==plan["pins"]["natural-selection-seal.json"]
            ==fidelity["natural_selection_sha256"]==result["input_seal_sha256"]
            and source["selected_quartets"]==36 and not result["natural_gold_or_prior_scores_opened"],
            "Exact E125 roster or blind scope differs")
    require(generated["full_route_vs_inherited_reader_raw_bits_exact"]
            and fidelity["generated_fixture_sha256"]==digest(paths["generated-fixture"])
            and result["fidelity_sha256"]==digest(paths["fidelity"])
            and result["protocol_sha256"]==digest(HERE/"protocol.json")
            and result["code_sha256"]==digest(HERE/"restricted_head.py"),"Sealed gate chain differs")
    allocation=result["projection_setup"]
    require(allocation["logical_weight_bytes"]>0 and allocation["logical_weight_bytes"]%4==0
            and allocation["resident_incremental_bytes"]>=allocation["logical_weight_bytes"]
            and allocation["setup_peak_incremental_bytes"]>=allocation["resident_incremental_bytes"],
            "Persistent BF16 projection footprint differs")
    hidden=allocation["logical_weight_bytes"]//4
    natural=result["natural"]
    require(fidelity["timed"]==natural["timed"] and fidelity["warmup"]==natural["warmup"]
            and natural["quartets"]==36 and len(generated["shapes"])==4,
            "Fidelity or timed geometry changed")
    generated_exact=exact(generated["end_to_end"],32,16*hidden)
    projection_exact=exact(generated["same_hidden_projection_only"],32,None)
    stages={
        "generated":generated_exact and projection_exact,
        "natural_warmup":exact(fidelity["warmup"],288,144*hidden),
        "natural_timed":exact(fidelity["timed"],864,None),
    }
    strict=all(stages.values())
    decision=result["decision"]
    require(stages==fidelity["strict_fidelity_by_stage"]==decision["strict_fidelity_by_stage"]
            and strict is fidelity["strict_fidelity_gate"] is decision["strict_fidelity_gate"]
            and decision["descriptive_only_for_fidelity"] is (not strict),"Raw bit gate differs")
    for route,row in natural["routes"].items():
        require(route in ("full","restricted") and row["observations"]==108
                and row["elapsed_ns"]["median"]>0 and row["elapsed_ns"]["p95"]>=row["elapsed_ns"]["median"],
                "Timed route exposure differs")
        increase=allocation["resident_incremental_bytes"] if route=="restricted" else 0
        for statistic in ("median","p95"):
            require(isclose(row["adjusted_peak_incremental_bytes"][statistic],
                            row["peak_incremental_bytes"][statistic]+increase,rel_tol=1e-10),
                    "Setup allocation was not charged exactly once")
    full, reduced = (natural["routes"][route] for route in ("full","restricted"))
    peaks={statistic:reduced["adjusted_peak_incremental_bytes"][statistic]/full["adjusted_peak_incremental_bytes"][statistic]
           for statistic in ("median","p95")}
    p95=reduced["elapsed_ns"]["p95"]/full["elapsed_ns"]["p95"]
    ratio=natural["paired_ratios"]["elapsed_ns"]
    gates={"paired_median_elapsed_at_most_0p98":ratio["median"]<=0.98,
           "paired_elapsed_upper95_under_1":ratio["conditional_95pct"][1]<1,
           "p95_elapsed_at_most_1p02":p95<=1.02,
           "adjusted_median_peak_at_most_1p01":peaks["median"]<=1.01,
           "adjusted_p95_peak_at_most_1p01":peaks["p95"]<=1.01}
    require(gates==decision["practical_subgates"] and peaks==decision["adjusted_peak_ratios"]
            and p95==decision["elapsed_p95_ratio"]
            and decision["registration_gate_passes"] is (strict and all(gates.values())),
            "Registered performance gate differs")
    print("Verified E125 roster, four generated shapes, 108 timed pairs and strict promotion decision.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    verify(parser.parse_args().work)
