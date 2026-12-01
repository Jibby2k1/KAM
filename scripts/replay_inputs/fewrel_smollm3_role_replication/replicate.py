"""Read the existing frozen FewRel wording panels with the verified larger checkpoint."""
import argparse
import importlib.util
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
REPAIR = HERE.parent / "native_prefix_reader" / "prompt_role_repair" / "repair.py"
mod = importlib.util.spec_from_file_location("fewrel_prompt_repair",REPAIR)
repair = importlib.util.module_from_spec(mod)
mod.loader.exec_module(repair)
native=repair.native
PROTOCOL=HERE/"reader-protocol.json"
MODEL_LOCK=HERE/"model-lock.json"


class Larger(native.Runner):
    def __init__(self, model_dir):
        from importlib.metadata import version
        import mlx.core as mx
        from mlx_lm import load
        spec = native.load(PROTOCOL)
        lock = native.load(MODEL_LOCK)
        receipt=native.load(model_dir.parent/"verified-assets.json")
        assert lock["model"]==spec["model"] and lock["commit"]==spec["revision"]
        assert receipt["asset_lock_sha256"]==native.digest(MODEL_LOCK) and receipt["commit"]==spec["revision"]
        for path, info in receipt["assets"].items():
            local = model_dir / path
            assert local.stat().st_size == info["bytes"]
            assert native.digest(local)==info["sha256"]
        self.mx = mx
        assert mx.metal.is_available()
        self.model,self.tokenizer = load(str(model_dir))
        self.model.eval()
        label_ids=[self.tokenizer.encode(a,add_special_tokens=False) for a in ("A","B")]
        assert all(len(ids)==1 for ids in label_ids) and label_ids[0]!=label_ids[1]
        self.labels=mx.array([ids[0] for ids in label_ids])
        self.eos=self.tokenizer.eos_token_id
        self.runtime={"mlx":version("mlx"), "mlx-lm":version("mlx-lm"),
                      "model_revision":spec["revision"],"device":"Apple Metal",
                      "verified_assets_sha256":native.digest(model_dir.parent/"verified-assets.json"),
                      "chat_enable_thinking":False}

    def view(self, row, arm):
        prompt, align = repair.edit_prompt(row,arm)
        text=self.tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                                 tokenize=False,add_generation_prompt=True,
                                                 enable_thinking=False)
        ids=self.tokenizer.encode(text,add_special_tokens=False)
        for key, idx in zip(("A","B"),self.labels.tolist(),strict=True):
            assert self.tokenizer.encode(text+key,add_special_tokens=False)==ids+[idx]
        return ids,align

    def deck(self, rows, arm):
        seq=[self.view(r,arm) for r in rows]
        ids=[item[0] for item in seq]
        values=self.score(ids,"full-batch")
        assert np.isfinite(values).all()
        gaps=values[:,0]-values[:,1]
        return {"rows":[{"id":r["id"],"a_minus_b":float(g),"aligned_sign":alignment}
                         for r,g,(_,alignment) in zip(rows,gaps,seq,strict=True)],
                "maximum_tokens":max(map(len,ids))}


def binding_lock(work):
    return {"protocol_sha256":native.digest(PROTOCOL),"model_lock_sha256":native.digest(MODEL_LOCK),
            "input_seal_sha256":native.digest(work/"input-seal.json"),"repair_sha256":native.digest(REPAIR),
            "candidate_code_sha256":native.digest(Path(__file__)),
            "source_generated_sha256":native.digest(REPAIR.with_name("contexts.json"))}


def canary(model, source_meta, work, result):
    fixture=repair.synthetic(source_meta)
    assert len(fixture)==10
    inputs=[item for relation in fixture.values() for item in relation["examples"]]
    targets=[q["true_earlier"] for q in inputs]
    tool=Larger(model)
    cells={}
    for arm in repair.ARMS:
        numbers=repair.cells([tool.deck(item["views"],arm) for item in inputs],targets)
        del numbers["pooled_flags"]
        cells[arm]=numbers
    passed=any(row["pooled_complete_pair_em"]>=.6 for row in cells.values())
    sample=[r[0] for r in (tool.view(v,"generic") for v in inputs[0]["views"])]
    ordinary=tool.read(sample,full_reference=True)
    reduced=tool.read(sample)
    parity=native.differences(ordinary,reduced)
    assert parity["decisions_changed"]==0
    payload={"lock":binding_lock(work),"outcomes":cells,"compound_gate_passes":passed,
             "runtime":tool.runtime,"last_hidden_projection_check":parity}
    native.write(result,payload)
    print({a:b["pooled_complete_pair_em"] for a,b in cells.items()},passed)


def natural_score(model, work, canary_path, output_dir):
    gate=native.load(canary_path)
    assert gate["compound_gate_passes"]
    assert gate["lock"]==binding_lock(work)
    private=work/"blind-natural.json"
    assert native.digest(private)==native.load(work/"input-seal.json")["case_sha256"]
    tool=Larger(model)
    assert tool.runtime==gate["runtime"]
    start=perf_counter()
    predictions={}
    for family,pairs in native.load(private).items():
        predictions[family]={arm:[tool.deck(views,arm) for p in pairs for views in p["groups"]] for arm in repair.ARMS}
        print("Scored larger reader",family,len(pairs),flush=True)
    output_dir.mkdir(parents=True)
    raw=output_dir/"sealed-natural-scores.json"
    native.write(raw,predictions)
    native.write(output_dir/"score-receipt.json",{"raw_sha256":native.digest(raw),
                        "gate_sha256":native.digest(canary_path),"wall_seconds":perf_counter()-start,
                        "preopened_natural_role_targets":False})
    # Keep the existing aggregate scorer's expected file names, with the new gate contents.
    (output_dir/"generated-gate.json").write_bytes(canary_path.read_bytes())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("canary","natural","summarize"))
    for name in ("source","model","meta","work","gate","result"):
        parser.add_argument(f"--{name}",type=Path)
    args=parser.parse_args()
    if args.stage=="canary":
        canary(args.model,args.meta,args.work,args.result)
    elif args.stage=="natural":
        natural_score(args.model,args.work,args.gate,args.result)
    else:
        repair.summarize(args.work,args.source,args.result)
