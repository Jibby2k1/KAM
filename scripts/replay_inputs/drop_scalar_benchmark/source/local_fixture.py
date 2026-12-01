"""Generated and count-only verification, never loads model weights."""
from argparse import ArgumentParser
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
ROOT=BASE/"stage-v1"
sys.path.insert(0,str(ROOT))
from common import checked_panel, plan, read, sha, write
from runner import assert_loaded, fixed_order, generated


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    from transformers import AutoTokenizer
    p=plan()
    s=read(ROOT/"source-seal.json")
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    widths={}
    ids=[]
    for name in ("timing","benchmark"):
        prompts,t=checked_panel(ROOT,name,tok,p,s)
        widths[name]=[min(map(len,t)),max(map(len,t))]
        assert len(fixed_order(t,p["batch"]))==len(t)//8
        ids.append({q["id"] for q in prompts})
    assert ids[0].isdisjoint(ids[1])
    scoring=read(BASE/"scorer-private-v1"/"gold.json")
    assert sha(BASE/"scorer-private-v1"/"gold.json")==s["scorer_gold_sha256"]
    assert set(scoring)==ids[1] and not (ROOT/"gold.json").exists()
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[1,2]))
    model.config=SimpleNamespace(model_type="llama",_attn_implementation="sdpa")
    model.dtype="torch.bfloat16"
    model.training=False
    fake_tokenizer=SimpleNamespace(pad_token_id=0)
    assert_loaded(model,fake_tokenizer,{"training":{"layers":(7,15,23,31)}},
                  {"training":{"layers":[7,15,23,31]},"selection_sha256":"ignored-runtime-field"},p)
    observed=[]
    cuda=SimpleNamespace(synchronize=lambda: observed.append("synchronize"))
    def reader(model,stack,tokenizer,rows,task,*,max_new_tokens,trace,numeric_stop_pattern):
        assert task=="gsm8k" and max_new_tokens==32
        assert numeric_stop_pattern.search("#### 123\n") is None
        stopped=bool(model.generation_config.eos_token_id)
        for _ in rows:
            trace.append(([42],"eos") if stopped else ([42]*32,"budget"))
        return ["42"]*len(rows)
    _,ordinary,_=generated(reader,SimpleNamespace(cuda=cuda),model,None,None,[[1],[2,3]],p)
    _,forced,_=generated(reader,SimpleNamespace(cuda=cuda),model,None,None,[[1],[2,3]],p,True)
    assert ordinary==[{"stop":"eos","generated":1}]*2 and forced==[{"stop":"budget","generated":32}]*2
    assert model.generation_config.eos_token_id==[1,2] and len(observed)==4
    def raise_reader(*args,**kwargs):
        raise RuntimeError("fixture")
    try:
        generated(raise_reader,SimpleNamespace(cuda=cuda),model,None,None,[[4]],p,True)
    except RuntimeError:
        assert model.generation_config.eos_token_id==[1,2]
    else:
        raise AssertionError("Fixture exception did not propagate")
    prefix=ast.parse((ROOT/"eval_kam_pretrained.py").read_text())
    funcs={f.name:ast.unparse(f) for f in prefix.body if isinstance(f,ast.FunctionDef)}
    assert "numeric_stop_pattern" in funcs["generate"] and "stack.context(mask, use_cache)" in funcs["next_logits"]
    assert "dtype=torch.bool" in funcs["pad"] and "cumsum(-1)" in funcs["next_logits"]
    write(args.output,{"exact_prompt_tokenization":{"timing":len(ids[0]),"benchmark":len(ids[1])},
         "prompt_width_min_max":widths,"gold_join_exact":256,"gold_on_gpu_stage":False,
         "historical_mask_and_fp32_logit_path_checked":True,"gpu_invocations":0,
         "EOS_only_and_forced_32_fixture":True,"forced_EOS_restored_on_exception":True})


if __name__=="__main__":
    main()
