#!/usr/bin/env python3
"""Freeze and encode isolated queries and arrived-record descriptions on Llama."""

import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-revision-frozen-encoder-v1"
MODES = ("fit", "calibration")
COORDINATES = 256
PROJECTION_SEED = 461933
MAX_TOKENS = 128


def month_text(month):
    year, m = divmod(month, 12)
    return f"{year:04d}-{m+1:02d}"


def query_description(indicator, entity, observed, cutoff):
    return (f"Archive request. Indicator {indicator}. Address {entity}. Observation "
            f"{month_text(observed)}. Latest publication available at {date.fromordinal(cutoff).isoformat()}.")


def event_description(indicator, row):
    entity, observed, release, _, _payload = row
    return (f"Archive record. Indicator {indicator}. Address {entity}. Observation "
            f"{month_text(observed)}. Published {date.fromordinal(release).isoformat()}.")


def freeze(work, split):
    source = split/"revision-update-training-manifest.json"
    lock = read(source)
    assert lock["protocol"]=="kam-ld12-revision-matched-split-v1"
    assert lock["country_observation_publication_and_record_separation_verified"]
    lines, references = {}, {}
    for partition in MODES:
        p = split/f"{partition}-inputs.json"
        mark = lock["partitions"][partition]
        assert digest(p)==mark["inputs_sha256"]
        cases = read(p)
        assert len(cases) == mark["pairs"]
        references[partition] = {}
        for case in cases:
            indicator = case["indicator"]
            yr, m = map(int,case["observation"].split("-"))
            query = query_description(indicator,case["country"],yr*12+m-1,
                                      case["publication_and_knowledge_cutoff"])
            records = [event_description(indicator,row) for row in case["memory_events"]]
            indices = [lines.setdefault(text,len(lines)) for text in [query]+records]
            references[partition][case["id"]] = {"query":indices[0],"events":indices[1:]}
    assert len(references[MODES[0]])+len(references[MODES[1]]) == sum(
        lock["partitions"][m]["pairs"] for m in MODES)
    work.mkdir(parents=True,exist_ok=True)
    inputs = work/"revision-encoder-inputs.json"
    write_json(inputs,{"texts":list(lines),"references":references})
    write_json(work/"revision-encoder-manifest.json",{
        "protocol":PROTOCOL,"script_sha256":digest(Path(__file__)),
        "split_manifest_sha256":digest(source),"text_plan_sha256":digest(inputs),
        "unique_texts":len(lines),"partitions":MODES,"projection_seed":PROJECTION_SEED,
        "output_coordinates":COORDINATES,"max_tokens":MAX_TOKENS,
        "payloads_and_labels_used_for_encoding":False,"transfer_included":False,
    })


def run(work, model_root, batch):
    import torch
    from torch.nn import functional as F
    from eval_kam_pretrained import pad
    from kam_adapter_preservation import load_registered_model, model_identity

    manifest, inputs = work/"revision-encoder-manifest.json", work/"revision-encoder-inputs.json"
    e = read(manifest)
    assert e["protocol"]==PROTOCOL and e["script_sha256"]==digest(Path(__file__))
    assert digest(inputs)==e["text_plan_sha256"] and not e["transfer_included"]
    plan = read(inputs)
    texts = plan["texts"]
    assert len(texts)==len(set(texts))==e["unique_texts"]
    tick = perf_counter()
    model, tokenizer = load_registered_model(model_root)
    load_time = perf_counter()-tick
    tokens = tokenizer(texts,add_special_tokens=True)["input_ids"]
    assert max(map(len,tokens)) <= e["max_tokens"]
    n, d = len(tokens), model.config.hidden_size
    rng = torch.Generator().manual_seed(e["projection_seed"])
    signs = torch.randint(0,2,(d,e["output_coordinates"]),generator=rng,dtype=torch.int8)*2-1
    transform = signs.to("cuda",dtype=torch.float32) / d**0.5
    order = sorted(range(n),key=lambda j:(len(tokens[j]),j))
    states = torch.empty((n,e["output_coordinates"]),dtype=torch.float32)
    torch.cuda.synchronize()
    tick = perf_counter()
    with torch.inference_mode():
        for start in range(0,n,batch):
            indices = order[start:start+batch]
            x,mask = pad([tokens[i] for i in indices],tokenizer.pad_token_id)
            positions = (mask.long().cumsum(-1)-1).clamp_min(0)
            hidden = model.model(input_ids=x,attention_mask=mask,position_ids=positions,use_cache=False).last_hidden_state
            features = F.normalize(hidden[:,-1].float()@transform,dim=-1)
            states[indices] = features.cpu()
            if start%(batch*12)==0:
                print(start+len(indices),n,flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter()-tick
    assert torch.isfinite(states).all() and (states.norm(dim=-1)-1).abs().max().item()<1e-5
    f = work/"revision-encoder-features.pt"
    tmp = f.with_suffix(".pending")
    torch.save({"states":states,"references":plan["references"],"model":model_identity(model_root)[:2],
                "projection_signs":signs,"manifest_sha256":digest(manifest)},tmp)
    tmp.replace(f)
    write_json(work/"revision-encoder-receipt.json",{
        "protocol":PROTOCOL,"manifest_sha256":digest(manifest),"features_sha256":digest(f),
        "projection_sha256":sha256(signs.numpy().tobytes()).hexdigest(),"model":model_identity(model_root)[:2],
        "model_manifest_sha256":digest(model_root/"model-sha256.txt"),"device":torch.cuda.get_device_name(),
        "elapsed_seconds":elapsed,"loading_seconds":load_time,"unique_texts":n,"tokens":sum(map(len,tokens)),
        "estimated_peak_gpu_allocated_bytes":torch.cuda.max_memory_allocated(),"torch_version":str(torch.__version__),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("freeze","run"))
    ap.add_argument("work",type=Path)
    ap.add_argument("--split",type=Path)
    ap.add_argument("--model",type=Path)
    ap.add_argument("--batch",type=int,default=96)
    a=ap.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.split)
    else:
        run(a.work,a.model,a.batch)
