"""CPU-only token/lineage verification prior to any E153 allocation."""
from argparse import ArgumentParser
import importlib.metadata as packages
from pathlib import Path
from common import ROOT,batch_order,encode_panel,ident,models,plan,read,sha,write
from runner import prepared


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path)
    p.add_argument("--local-tokenizer",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    assert bool(args.model_root)!=bool(args.local_tokenizer)
    spec=plan()
    versions={k:packages.version(k) for k in ("transformers","tokenizers")}
    assert all(v==spec["runtime"][k] for k,v in versions.items())
    assert not (ROOT/"gold.json").exists()
    if args.model_root:
        seal,pins,tok=prepared(args.model_root,spec)
        from kam_adapter_preservation import model_identity
        assert model_identity(args.model_root)[:2]==(spec["model"]["id"],spec["model"]["revision"])
        for triple in models(spec):
            if triple[-1]!="pretrained":
                key=ident(triple)
                assert sha(args.model_root/f"adapter-{key}.pt")==pins[key]["adapter_sha256"]
        adapter_n=6
    else:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(args.local_tokenizer,local_files_only=True)
        seal=read(ROOT/"source-seal.json")
        assert all(sha(args.local_tokenizer/n)==v for n,v in seal["tokenizer_sha256"].items())
        adapter_n=0
    evidence={}
    previous=set()
    for part in ("timing","benchmark"):
        rows, encoded=encode_panel(ROOT,part,tok,spec,seal)
        assert previous.isdisjoint({x["id"] for x in rows})
        previous.update(x["id"] for x in rows)
        evidence[part]={"sources":len(rows),"exact_token_sequences":sum(map(len,encoded.values())),
                "B8_batches":sum(len(batch_order(v,spec["batch"])) for v in encoded.values())}
    write(args.output,{"source_token_parity":evidence,"scope_to_Gold_absent":True,"runtime":versions,
                        "historical_checkpoint_file_count_verified_here":adapter_n,"gpu_forwards":0})
    print("Verified separate source stages and exact native tokens.",flush=True)


if __name__=="__main__":
    main()
