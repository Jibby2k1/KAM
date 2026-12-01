"""CPU-only private HiPerGator stage, token and checkpoint admission checks."""
from argparse import ArgumentParser
import importlib.metadata as pkg
from pathlib import Path

from common import HERE, checked_panel, model_id, model_runs, plan, sha, write
from runner import fixed_order, prepare_assigned


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    spec=plan()
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import CONTEXT, generate, next_logits
    from kam_adapter_preservation import model_identity
    from kam_pretrained_adapters import mixed_precision
    from inspect import getfile, unwrap
    assert CONTEXT==spec["context"]
    versions={name:pkg.version(name) for name in ("torch","transformers","tokenizers","numpy","scipy")}
    assert all(versions[k]==spec["runtime"][k] for k in ("torch","transformers","tokenizers"))
    assert model_identity(args.model_root)[:2]==(spec["model"]["id"],spec["model"]["revision"])
    seal,pins,tokenizer=prepare_assigned(args.model_root,spec)
    matched={}
    groups={}
    for part in ("timing","benchmark"):
        rows,data=checked_panel(HERE,part,tokenizer,spec,seal)
        matched[part]=len(data)
        groups[part]=len(fixed_order(data,spec["batch"]))
    for triple in model_runs(spec):
        ident=model_id(triple)
        if triple[-1]!="pretrained":
            assert sha(args.model_root/f"adapter-{ident}.pt")==pins[ident]["adapter_sha256"]
    inherited={obj.__name__:sha(Path(getfile(unwrap(obj)))) for obj in (load_checkpoint,generate,next_logits,mixed_precision)}
    assert inherited["generate"]==inherited["next_logits"]
    assert all(Path(getfile(unwrap(obj))).parent==HERE for obj in (load_checkpoint,generate,next_logits,mixed_precision))
    write(args.output,{"exact_prompt_token_parity":matched,"batch_groups":groups,"adapter_shas_attested":6,
          "runtimes":versions,"official_tokenizer":seal["tokenizer_sha256"],"inherited_helpers":inherited,
          "gold_present":False,"gpu_execution":False,"model_load_called":False})
    print("Private CPU readiness verified.",flush=True)


if __name__=="__main__":
    main()
