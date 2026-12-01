#!/usr/bin/env python3
"""Run the fixed matched memories on a new archive without opening its oracle."""

import argparse
from calendar import monthrange
from collections import defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from audit_kam_natural_data import digest
from encode_kam_revision_memory_archive import event_description, query_description
from fit_kam_revision_memory_heads import ARMS, SEEDS, VIEWS, pair_features
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from prepare_kam_vintage_revisions import read_series

PROTOCOL = "kam-ld12-revision-fed-transfer-v1"
VARIANTS = ("canonical", "alias", "calendar-shift")
N_DISTRACTORS = 12
TIME_SHIFT = 1461
MONTH_SHIFT = 48
INDICATOR = "archived macroeconomic series"
MAX_TOKENS = 128


def stable(*parts):
    return sha256(repr(parts).encode()).digest()


def last_month(q):
    year, quarter = divmod(q,4)
    return year*12+quarter*3+2


def calendar_day(q):
    year, month = divmod(last_month(q),12)
    month += 1
    return date(year,month,monthrange(year,month)[1]).toordinal()


def alias(code):
    return "Q"+stable(PROTOCOL,"alias",code).hex()[:9]


def adapt(row, variant):
    entity, observed, publication, arrival, _payload = row
    dt = TIME_SHIFT if variant=="calendar-shift" else 0
    dm = MONTH_SHIFT if variant=="calendar-shift" else 0
    return (alias(entity) if variant=="alias" else entity, last_month(observed)+dm,
            calendar_day(publication)+dt, calendar_day(arrival)+dt, None)


def freeze(work, candidates, candidate_manifest, eligibility, sources, heads, encoder, calibration):
    source, course, proof = read(candidate_manifest), read(eligibility), read(calibration)
    assert source["eligibility_sha256"] == digest(eligibility)
    assert digest(candidates) == source["candidate_inputs_sha256"]
    assert proof["conditional_on_measured_fit_seeds"] and not proof["independent_transfer_opened"]
    fitted = {}
    for seed in SEEDS:
        receipt = heads/f"revision-memory-{seed}.json"
        assert digest(receipt)==proof["raw_sha256"][receipt.stem]
        fit = read(receipt)
        assert fit["calibration_only"] and fit["steps"]==650
        fitted[str(seed)] = {}
        for arm in ARMS:
            value = digest(heads/f"{arm}-{seed}.pt")
            assert fit["arms"][arm]["checkpoint_sha256"]==value
            fitted[str(seed)][arm]=value
    base = read(encoder/"revision-encoder-receipt.json")
    assert len({alias(s) for s in course["series"]})==source["series"]
    table = []
    for code, data in sorted(course["series"].items()):
        p = sources/data["source"]["file"]
        assert digest(p)==data["source"]["sha256"]
        obs = read_series(p,code)
        table.extend((code,m,t,t,v) for m,h in obs.items() if m//4>=2010 for t,v in h.items())
    items = read(candidates)
    assert len(items)==source["cases"]==613
    texts = {}
    rows = {v:[] for v in VARIANTS}
    controls = []
    for case in items:
        cid, country, q, cutoff = (case[key] for key in ("id","series","observation","cutoff"))
        old = case["events"]
        existing = {tuple(r[:3]) for r in old}
        others = defaultdict(list)
        for record in table:
            entity, observed, published, _, _ = record
            if (entity,observed)!=(country,q) and cutoff-4 <= published <= cutoff and record[:3] not in existing:
                others[record[:2]].append(record)

        def rank(record):
            return (record[0]!=country and record[1]!=q,abs(record[1]-q),cutoff-record[2],
                    stable(PROTOCOL,cid,record[:3]))

        noise = sorted((min(v,key=rank) for v in others.values()),key=rank)[:N_DISTRACTORS]
        assert len(noise)==N_DISTRACTORS
        original = old+noise
        assert len({tuple(r[:3]) for r in original})==len(original)
        # Labels and payloads are absent from the learning-model input artifact.
        m = len(old)
        order = sorted(range(len(original)),key=lambda j:stable(PROTOCOL,cid,original[j][:3]))
        controls.append({"id":cid,"row_identities":[list(r[:3]) for r in original]})
        for variant in VARIANTS:
            entity, observed, day, _, _ = adapt((country,q,cutoff,cutoff,None),variant)
            query = query_description(INDICATOR,entity,observed,day)
            qid = texts.setdefault(query,len(texts))
            records, relatives, allowed = [], [], {view:[] for view in VIEWS}
            for j in order:
                rec = adapt(original[j],variant)
                prompt = event_description(INDICATOR,rec)
                index = texts.setdefault(prompt,len(texts))
                records.append([j+1,index])
                per_view={}
                for view in VIEWS:
                    edits = dict(case["arrival_edits"]["before" if view=="unknown" else view])
                    alternative = (original[j][0],original[j][1],original[j][2],
                                   edits.get(j,original[j][3]) if j<m else original[j][3],None)
                    changed = adapt(alternative,variant)
                    valid = max(changed[2:4])<=day and not (view=="unknown" and changed[:2]==(entity,observed))
                    per_view[view] = pair_features(changed,entity,observed,day) if valid else (0.,)*8
                    allowed[view].append(valid)
                relatives.append(per_view)
            rows[variant].append({"id":cid,"query":qid,"records":records,"relations":relatives,"visible":allowed})
    for left,right in zip(rows["canonical"],rows["calendar-shift"],strict=True):
        assert left["visible"]==right["visible"] and left["relations"]==right["relations"]
    for left,right in zip(rows["canonical"],rows["alias"],strict=True):
        assert left["visible"]==right["visible"] and left["relations"]==right["relations"]
    work.mkdir(parents=True,exist_ok=True)
    p = work/"revision-fed-transfer-inputs.json"
    a = work/"revision-fed-transfer-addresses.json"
    write_json(p,{"texts":list(texts),"variants":rows})
    write_json(a,controls)
    write_json(work/"revision-fed-transfer-manifest.json",{
        "protocol":PROTOCOL,"script_sha256":digest(Path(__file__)),"candidate_manifest_sha256":digest(candidate_manifest),
        "calibration_summary_sha256":digest(calibration),"test_inputs_sha256":digest(p),
        "score_mapping_sha256":digest(a),"locked_oracle_sha256":source["sealed_oracle_sha256"],
        "encoder_features_sha256":base["features_sha256"],"projection_sha256":base["projection_sha256"],
        "model_manifest_sha256":base["model_manifest_sha256"],"head_checkpoints":fitted,
        "primary":"canonical","variants":VARIANTS,"cases":source["cases"],"unique_texts":len(texts),
        "observation_blocks":source["observation_blocks"],"series":source["series"],
        "practical_advancement_points":5.0,"sham_noninferiority_points":2.0,
        "distractors_per_case":N_DISTRACTORS,"calendar_representation":"quarter ends as ordinal dates",
        "inference_uses_no_numeric_payloads_or_outcomes":True,
    })


def frozen_features(texts, model_root, parent, lock, batch):
    import torch
    from torch.nn.functional import normalize
    from eval_kam_pretrained import pad
    from kam_adapter_preservation import load_registered_model

    old = parent/"revision-encoder-features.pt"
    assert digest(old)==lock["encoder_features_sha256"]
    x = torch.load(old,map_location="cpu",weights_only=True)
    signs = x["projection_signs"]
    assert sha256(signs.numpy().tobytes()).hexdigest()==lock["projection_sha256"]
    assert digest(model_root/"model-sha256.txt")==lock["model_manifest_sha256"]
    model, tokenizer = load_registered_model(model_root)
    tokens = tokenizer(texts,add_special_tokens=True)["input_ids"]
    assert max(map(len,tokens)) <= MAX_TOKENS
    order = sorted(range(len(tokens)),key=lambda j:(len(tokens[j]),j))
    projected = torch.empty(len(texts),signs.size(-1),dtype=torch.float32)
    matrix = signs.to("cuda",dtype=torch.float32)/signs.size(0)**0.5
    start = perf_counter()
    with torch.inference_mode():
        for s in range(0,len(order),batch):
            indices = order[s:s+batch]
            enc, mask = pad([tokens[i] for i in indices],tokenizer.pad_token_id)
            pos = (mask.long().cumsum(-1)-1).clamp_min(0)
            last = model.model(input_ids=enc,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
            projected[indices] = normalize(last[:,-1].float()@matrix,dim=-1).cpu()
            if s%(batch*24)==0:
                print(s+len(indices),len(order),flush=True)
    assert torch.isfinite(projected).all()
    return projected,perf_counter()-start,torch.cuda.get_device_name()


def pack_rows(cases, coordinates):
    import torch

    n = 1+max(len(c["records"]) for c in cases)
    features, records, masks, relations, stable_ids, metadata = [], [], [], [], [], []
    for case in cases:
        refs = [0]+[j for _,j in case["records"]]
        storage = torch.zeros(n,coordinates.size(-1))
        storage[1:len(refs)] = coordinates[refs[1:]]
        identities = torch.zeros(n,dtype=torch.long)
        identities[1:len(refs)] = torch.tensor([j for j,_ in case["records"]])
        for view in VIEWS:
            mask = torch.zeros(n,dtype=torch.bool)
            mask[:len(refs)] = torch.tensor([True]+case["visible"][view],dtype=torch.bool)
            rel = torch.zeros(n,8)
            rel[0,-1] = 1.
            rel[1:len(refs)] = torch.tensor([x[view] for x in case["relations"]])
            records.append(storage)
            features.append(coordinates[case["query"]])
            masks.append(mask)
            relations.append(rel)
            stable_ids.append(identities)
            metadata.append((case["id"],view))
    return (*(torch.stack(a) for a in (features,records,masks,relations,stable_ids)), metadata)


def run(work, model_root, parent, heads, batch):
    import torch
    from fit_kam_revision_memory_heads import MemoryHead

    torch.set_num_threads(1)
    lockfile, p = work/"revision-fed-transfer-manifest.json", work/"revision-fed-transfer-inputs.json"
    lock, plan = read(lockfile), read(p)
    assert lock["protocol"]==PROTOCOL and lock["script_sha256"]==digest(Path(__file__))
    assert lock["test_inputs_sha256"]==digest(p) and len(plan["texts"])==lock["unique_texts"]
    feat,seconds,gpu = frozen_features(plan["texts"],model_root,parent,lock,batch)
    out = {}
    for v in VARIANTS:
        q,e,m,rel,refs,order = pack_rows(plan["variants"][v],feat)
        out[v] = {}
        for seed in SEEDS:
            for arm in ARMS:
                pointer = heads/f"{arm}-{seed}.pt"
                assert digest(pointer)==lock["head_checkpoints"][str(seed)][arm]
                head = MemoryHead(feat.size(-1))
                head.load_state_dict(torch.load(pointer,map_location="cpu",weights_only=True))
                head.eval()
                chosen, margins = [], []
                with torch.inference_mode():
                    for start in range(0,len(q),128):
                        p = slice(start,start+128)
                        values = head(q[p],e[p],m[p],rel[p],arm)
                        best = values.topk(2,dim=-1)
                        chosen.extend(refs[p].gather(1,best.indices[:,:1])[:,0].tolist())
                        margins.extend((best.values[:,0]-best.values[:,1]).tolist())
                out[v][f"{arm}-{seed}"] = {"chosen_record":chosen,"margin":margins}
        out[v]["order"] = order
    write_json(work/"revision-fed-transfer-predictions.json",{
        "protocol":PROTOCOL,"manifest_sha256":digest(lockfile),"gpu":gpu,"encoding_seconds":seconds,
        "raw_outputs":out,"calibration_selection_reopened":False,"oracle_loaded":False,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("freeze","run"))
    ap.add_argument("work",type=Path)
    for field in ("candidates","candidate_manifest","eligibility","sources","heads","encoder","calibration","model"):
        ap.add_argument(f"--{field.replace('_','-')}",type=Path)
    ap.add_argument("--batch",type=int,default=96)
    a = ap.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.candidates,a.candidate_manifest,a.eligibility,a.sources,a.heads,a.encoder,a.calibration)
    else:
        run(a.work,a.model,a.encoder,a.heads,a.batch)
