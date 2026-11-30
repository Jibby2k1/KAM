#!/usr/bin/env python3
"""Compare witness and equal-count placebo key gaps in dense response rows."""

import argparse
from itertools import accumulate
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_evidence_state_swaps import CORPORA, experiment_cases
from eval_kam_multilayer_evidence_probe import VIEWS
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, read

PROTOCOL = "kam-evidence-direct-access-v1"
TAIL = 8
BANDS = {"early": range(16), "late": range(16, 32), "all": range(32)}
OMISSIONS = ("removed", "sham")
ARMS = ("open", *((band, omitted) for band in BANDS for omitted in OMISSIONS))
READOUTS = ("original-margin", "full-width")


def selection(length, gaps):
    cursor, chunks = 0, []
    for low, high in sorted(gaps):
        assert cursor <= low < high <= length - TAIL
        chunks.append(range(cursor, low))
        cursor = high
    chunks.append(range(cursor, length))
    result = [i for chunk in chunks for i in chunk]
    assert result[-TAIL:] == list(range(length - TAIL, length))
    assert len(result) == length - sum(b-a for a,b in gaps)
    return result


def arm_name(arm):
    return arm if arm == "open" else "-".join(arm)


def bounds(rows, mode, lengths, width):
    import torch

    positions = [selection(n, [record[mode] for record in row["edit_ranges"]] if mode else [])
                 for row, n in zip(rows, lengths, strict=True)]
    counts = [len(choices) for choices in positions]
    indices = [j*width + i for j, choices in enumerate(positions) for i in choices]
    return (torch.tensor(indices, dtype=torch.long, device="cuda"),
            torch.tensor([0, *accumulate(counts)], dtype=torch.int32, device="cuda"), max(counts)), counts


def device_audit(reader, make_plan):
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    torch.manual_seed(251169)
    width = 1024
    lengths = (481, 671, 803, 1021)
    rows = [{"edit_ranges": [{"removed": [5+j, 21+j], "sham": [n//2, n//2+16]},
                             {"removed": [n//3, n//3+3], "sham": [n-35, n-32]}]}
            for j,n in enumerate(lengths)]
    q,k,v = [torch.randn((BATCH, width, h, 128), device="cuda", dtype=torch.bfloat16).transpose(1,2)
             for h in (32,8,8)]
    open_plan, gaps, _ = make_plan(rows, lengths, width)
    reader.plan = open_plan
    reference = reader.read(q,k,v)
    compared, maximum = 0, 0.
    for gap in OMISSIONS:
        reader.plan = gaps[gap]
        actual = reader.read(q,k,v)
        for j,n in enumerate(lengths):
            cut = n-TAIL
            query_positions = torch.arange(cut,n,device="cuda")
            allowed = torch.arange(n,device="cuda")[None,:] <= query_positions[:,None]
            for record in rows[j]["edit_ranges"]:
                a,b = record[gap]
                allowed[:, a:b] = False
            other = scaled_dot_product_attention(q[j:j+1,:,cut:n], k[j:j+1,:,:n], v[j:j+1,:,:n],
                                                  attn_mask=allowed, enable_gqa=True)[0].transpose(0,1)
            assert torch.equal(actual[j,:cut], reference[j,:cut])
            torch.testing.assert_close(actual[j,cut:n], other, atol=.016, rtol=.04)
            maximum = max(maximum, float((actual[j,cut:n]-other).abs().max()))
            compared += other.numel()
    return {"compared_dense_outputs": compared, "max_abs_reference_delta": maximum,
            "protected_prefix_exact": True}


def run(work, qasper, natural, root, source, checkpoints, corpus, seed):
    from dataclasses import replace

    import torch
    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import BatchAttention, RaggedAttention, batch_tokens, packing
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from prepare_kam_long_sparse import load_locked_tokenizer

    def make_plan(rows, lengths, width):
        starts = [n-TAIL for n in lengths]
        lower = torch.tensor(list(zip(starts,lengths,strict=True)),dtype=torch.int32,device="cuda")
        queries = packing(width, starts, lengths)
        keys = packing(width, [0]*len(rows), lengths)
        reference = BatchAttention(tuple(lengths), width, keys, {"tail": queries}, {"tail": lower})
        gap_plans, counts = {}, {}
        for mode in OMISSIONS:
            packed, retained = bounds(rows, mode, lengths, width)
            gap_plans[mode] = replace(reference, keys=packed)
            counts[mode] = retained
        assert counts["removed"] == counts["sham"]
        return reference, gap_plans, [a-b for a,b in zip(lengths, counts["removed"], strict=True)]

    class DirectAttention(RaggedAttention):
        mode = "tail"
        arm = "open"

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            self.plan = self.open
            if self.arm != "open":
                band, omitted = self.arm
                if module.layer_idx in BANDS[band]:
                    self.plan = self.gap[omitted]
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)

    path = work / "multilayer-evidence-manifest.json"
    cases = experiment_cases(work, qasper, natural, corpus)
    probe = natural / "qasper-full-width-lock.json"
    fixed = read(probe)
    choice = read(qasper / "choice.json")
    assert fixed["checkpoint_sha256"] == choice["adapter_sha256"] and torch.cuda.get_device_name() == GPU
    with torch.inference_mode():
        _,model,stack,_,receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert receipt["adapter_sha256"] == choice["adapter_sha256"][str(seed)]
        stack.context(None, False)
        wide = torch.tensor(fixed["weights"],dtype=torch.float32,device="cuda")
        token, token_path = load_locked_tokenizer(root)
        assert digest(token_path) == read(qasper / "manifest.json")["source_inputs"]["tokenizer_sha256"]
        marker = token.encode("INSUFFICIENT",add_special_tokens=False)[0]
        reader = DirectAttention(model)
        audit = device_audit(reader,make_plan)
        previous = RaggedAttention(model)
        previous.mode = "tail-32"

        def forward(data, indices, positions):
            with mixed_precision():
                hidden = model.model(input_ids=data,use_cache=False).last_hidden_state[indices,positions]
            logits = unembed(model,hidden)
            values = torch.stack((canonical_margin(logits,marker), hidden.float() @ wide),dim=1)
            assert torch.isfinite(values).all()
            return logits, values

        results, parity = [], []
        for start in range(0,len(cases),BATCH):
            rows = cases[start:start+BATCH]
            assert len(rows)==BATCH
            by_view = {}
            for view_index,view in enumerate(VIEWS):
                data,indices,cursor,lengths = batch_tokens(previous,[{"ids":r["views"][view]} for r in rows])
                pos = cursor-1
                began = perf_counter()
                reader.open,reader.gap,dropped = make_plan(rows,lengths,data.size(1))
                torch.cuda.synchronize()
                packing_seconds = perf_counter()-began
                if start==0:
                    reader.arm="open"
                    with previous.installed():
                        before,_ = forward(data,indices,pos)
                    with reader.installed():
                        after,_ = forward(data,indices,pos)
                    parity.append({"same_top":int((before.argmax(-1)==after.argmax(-1)).sum()),
                                   "equal_logits":int((before==after).sum()),"total_logits":before.numel(),
                                   "max_error":float((before-after).abs().max())})
                rotation = (start//BATCH + view_index + SEEDS.index(seed)) % len(ARMS)
                arms = {}
                with reader.installed():
                    for arm in ARMS[rotation:]+ARMS[:rotation]:
                        reader.arm = arm
                        if start==0:
                            forward(data,indices,pos)
                        torch.cuda.synchronize()
                        tick=perf_counter()
                        _,values=forward(data,indices,pos)
                        torch.cuda.synchronize()
                        arms[arm_name(arm)]={"seconds":perf_counter()-tick,"scores":values.tolist()}
                by_view[view] = {"packing_seconds_all_plans": packing_seconds, "arms":arms}
            results.append({"titles":[r["title_sha256"] for r in rows],"dropped":dropped,"views":by_view})
    write_json(work/f"direct-{corpus}-{seed}.json",
               {"protocol":PROTOCOL,"corpus":corpus,"seed":seed,"gpu":GPU,"source_sha256":digest(Path(__file__)),
                "manifest_sha256":digest(path),"wide_sha256":digest(probe),"checkpoint_sha256":receipt["adapter_sha256"],
                "causal_audit":audit,"uncompacted_parity":parity,"batches":results})


def summarize(work):
    source=work/"multilayer-evidence-manifest.json"
    info=read(source)
    probe=work/"qasper-full-width-lock.json"
    locked=read(probe)
    data,hashes={},{}
    for corpus in CORPORA:
        titles=np.array(info["cohorts"]["test"] if corpus=="qasper" else info["natural_titles"])
        batches,audits=[],[]
        for seed in SEEDS:
            path=work/f"direct-{corpus}-{seed}.json"
            packet=read(path)
            assert (packet["protocol"],packet["corpus"],packet["seed"])==(PROTOCOL,corpus,seed)
            assert packet["source_sha256"]==digest(Path(__file__)) and packet["manifest_sha256"]==digest(source)
            assert packet["wide_sha256"]==digest(probe) and packet["checkpoint_sha256"]==locked["checkpoint_sha256"][str(seed)]
            assert [t for b in packet["batches"] for t in b["titles"]]==titles.tolist()
            hashes[path.stem]=digest(path)
            batches.append(packet["batches"])
            audits.append({key:packet[key] for key in ("causal_audit","uncompacted_parity")})
        arm_stats,deltas={},{}
        for arm in map(arm_name,ARMS):
            values=np.array([[ [point for b in group for point in b["views"][view]["arms"][arm]["scores"]]
                               for group in batches] for view in VIEWS])
            assert values.shape==(2,len(SEEDS),len(titles),len(READOUTS))
            delta=values[0]-values[1]
            deltas[arm]=delta
            time=[b["views"][v]["arms"][arm]["seconds"] for group in batches for b in group for v in VIEWS]
            arm_stats[arm]={"metrics":{name:{"effect":article_ci(delta[...,i],titles),
                 "direction":article_ci((delta[...,i]>0)+.5*(delta[...,i]==0),titles)} for i,name in enumerate(READOUTS)},
                 "forward_s_p50_p95":np.quantile(time,(.5,.95)).tolist()}
        differences={}
        for band in BANDS:
            adjusted=deltas[f"{band}-sham"]-deltas[f"{band}-removed"]
            differences[band]={label:article_ci(adjusted[...,i],titles) for i,label in enumerate(READOUTS)}
        primary=differences["all"]["original-margin"]
        prep=[b["views"][v]["packing_seconds_all_plans"] for group in batches for b in group for v in VIEWS]
        data[corpus]={"arms":arm_stats,"placebo_minus_witness":differences,"audit":audits,
                      "packing_s_p50_p95_three_plans":np.quantile(prep,(.5,.95)).tolist(),
                      "passes":primary["article_mean"]>=.2 and primary["article_bootstrap95_given_seeds"][0]>0}
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"manifest_sha256":digest(source),"corpora":data}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="action",required=True)
    infer=modes.add_parser("run")
    for name in ("work","qasper","natural","root","source","checkpoints"):
        infer.add_argument(name,type=Path)
    infer.add_argument("corpus",choices=CORPORA)
    infer.add_argument("seed",type=int,choices=SEEDS)
    summarizer=modes.add_parser("summary")
    summarizer.add_argument("work",type=Path)
    summarizer.add_argument("output",type=Path)
    a=p.parse_args()
    if a.action=="run":
        run(a.work,a.qasper,a.natural,a.root,a.source,a.checkpoints,a.corpus,a.seed)
    else:
        write_json(a.output,summarize(a.work))
