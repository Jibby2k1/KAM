"""Verify safe E152 aggregates and exact source commitments."""
from hashlib import sha256
import json
from pathlib import Path

from parser import CATEGORIES,fixture

ROOT=Path(__file__).resolve().parent


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def main():
    manifest=read(ROOT/"publication-manifest.json")
    expected=manifest["sha256"]
    files={str(f.relative_to(ROOT)) for f in ROOT.rglob("*") if f.is_file()}
    assert files==set(expected)|{"publication-manifest.json"}
    assert all(sha(ROOT/p)==d for p,d in expected.items())
    locked=read(ROOT/"execution-lock.json")
    assert all(sha(ROOT/k)==v for k,v in locked.items())
    receipts=ROOT/"receipts"
    custody=read(receipts/"custody.json")
    aggregate=read(receipts/"aggregate.json")
    assert custody["matched_completion_files"]==len(custody["all_output_sha256"])==7
    assert custody["completed_output_and_gold_deserializations_at_seal"]==0
    assert custody["execution_lock_sha256"]==sha(ROOT/"execution-lock.json")
    assert sha(receipts/"custody.json")==aggregate["parser_custody_sha256"]
    assert sha(ROOT/"parser.py")==aggregate["parser_source_sha256"]
    assert aggregate["generated_parser_fixture"]==fixture()
    assert aggregate["all_original_per_checkpoint_em_and_f1_recomputed_exactly"]
    assert aggregate["per_item_output_fields_exported"]==aggregate["new_queries_or_model_forwards"]==0
    check=aggregate["checkpoints"]
    pooled=aggregate["pooled"]
    assert set(check)==set(custody["all_output_sha256"])
    fields=("examples","budget_cap","eos","official_em","official_f1_hundredths","strict_numeric_correct",
            "unique_numeric_correct","hindsight_any_numeric_value_matches","unique_gains_over_official",
            "official_hits_not_unique","strict_numeric_available","unique_numeric_available",
            "generated_tokens",*CATEGORIES)
    for row in [*check.values(),*pooled.values()]:
        x=row["whole"]
        s=row["by_original_stop"]
        assert set(s)=={"eos","budget"}
        assert x["examples"]==sum(x[c] for c in CATEGORIES)
        for k in fields:
            assert x.get(k,0)==sum(v.get(k,0) for v in s.values())
        assert x.get("budget_cap",0)+x.get("eos",0)==x["examples"]
        assert x["unique_numeric_available"]==x["exact_scalar"]+x["one_distinct_in_prose"]
        assert x.get("unique_numeric_correct",0)<=x["unique_numeric_available"]
        assert x.get("unique_numeric_correct",0)<=x.get("hindsight_any_numeric_value_matches",0)<=x["examples"]
    for a,v in pooled.items():
        components=[j for k,j in check.items() if k.endswith("-"+a)]
        for f in fields:
            assert v["whole"].get(f,0)==sum(c["whole"].get(f,0) for c in components)
    known={a:tuple(b["whole"].get(k,0) for k in ("examples","official_em","unique_numeric_correct",
                                               "hindsight_any_numeric_value_matches")) for a,b in pooled.items()}
    assert known=={"pretrained":(256,0,26,89),"kam":(768,2,87,314),"dot":(768,2,119,298)}
    safe_replay=read(receipts/"independent-replay.json")
    assert safe_replay["exact_repeat_sha256"]=={k:sha(receipts/k) for k in ("custody.json","aggregate.json")}
    assert aggregate["stop_config_audit"]["base_config_declared_eos"]==128001
    assert not aggregate["stop_config_audit"]["effective_generation_config_eos_ids_attested"]
    print("Verified E152 safe aggregates, provenance, count arithmetic and parser fixtures.")


if __name__=="__main__":
    main()
