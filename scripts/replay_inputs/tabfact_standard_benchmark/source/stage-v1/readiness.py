"""CPU-only audit of the TabFact stage and optional registered model assets."""
from argparse import ArgumentParser
import importlib.metadata as installed
from pathlib import Path

from common import ROOT,batches,digest,encode_panel,models,name,read,settings,write
from runner import load_plan


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path)
    p.add_argument("--local-tokenizer",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    assert bool(args.model_root)!=bool(args.local_tokenizer)
    plan=settings()
    assert not (ROOT/"gold.json").exists()
    versions={q:installed.version(q) for q in ("transformers","tokenizers")}
    assert all(v==plan["runtime"][n] for n,v in versions.items())
    if args.model_root:
        seal,pins,tokenizer=load_plan(args.model_root,plan)
        from inspect import getfile,unwrap
        from eval_kam_adapter_preservation import load_checkpoint
        from eval_kam_pretrained import next_logits,pad
        from kam_pretrained_adapters import mixed_precision
        from kam_adapter_preservation import model_identity
        assert model_identity(args.model_root)[:2]==(plan["model"]["id"],plan["model"]["revision"])
        for triple in models(plan):
            k=name(triple)
            if triple[-1]!="pretrained":
                assert digest(args.model_root/f"adapter-{k}.pt")==pins[k]["adapter_sha256"]
        originals={i.__name__:digest(Path(getfile(unwrap(i)))) for i in (load_checkpoint,mixed_precision,next_logits,pad)}
        assert all(Path(getfile(unwrap(i))).parent==ROOT for i in (load_checkpoint,mixed_precision,next_logits,pad))
        checked_models=6
    else:
        from transformers import AutoTokenizer
        seal=read(ROOT/"source-seal.json")
        assert all(digest(args.local_tokenizer/n)==v for n,v in seal["tokenizer_sha256"].items())
        tokenizer=AutoTokenizer.from_pretrained(args.local_tokenizer,local_files_only=True)
        assert [tokenizer(k,add_special_tokens=False)["input_ids"] for k in ("A","B")]==[[32],[33]]
        originals={}
        checked_models=0
    x=encode_panel(ROOT,tokenizer,seal,plan)
    groups=batches(x)
    assert len(groups)==999 and all(len(g)==4 for g in groups)
    assert all([(g[j][0],g[j][1]) for j in (0,1)]==[(g[0][0],0),(g[0][0],1)] and
               [(g[j][0],g[j][1]) for j in (2,3)]==[(g[2][0],0),(g[2][0],1)] for g in groups)
    write(args.output,{"paired_claims":len(x),"rendered_prompt_token_checks":2*len(x),
          "maximum_width":max(len(rows[0]) for rows in x.values()),"paired_b4_batches_per_model":len(groups),
          "runtime_versions":versions,"checkpoint_files_verified_on_hpg":checked_models,
          "historical_runtime_digest":originals,"gpu_forwards":0,"model_loading":False,"labels_in_stage":False})


if __name__=="__main__":
    main()
