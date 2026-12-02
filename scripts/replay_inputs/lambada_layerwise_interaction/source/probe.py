"""Independent exact float/causality canaries on generated old-locus cases."""
from common import require
from distal_geometry import MODE_PARTS, MODES, build, scalar_audit
from geometry import raw_equal
from legacy_runner import generated_rows


def factor_geometry(row,width,flip=False):
    n=len(row["context"])
    cutoff=n-32
    extent=width+6
    a,b=next((a,b) for a in range(4,cutoff-width-2) for b in range(a+extent,cutoff-width-2)
             if (n-a-width)//16==(n-b-width)//16)
    def center(x):
        return list(range(x,x+width))
    def around(x):
        return list(range(x-3,x))+list(range(x+width,x+width+3))
    row.update(center_a_key_positions=center(a),center_b_key_positions=center(b),
               neighbors_a_key_positions=around(b if flip else a),
               neighbors_b_key_positions=around(a if flip else b))
    return row


def full_fixture_rows(seed):
    rows=generated_rows([(52,1),(59,3),(49,4),(54,2)],seed)
    return [factor_geometry(row,1+i%2,i%2==0) for i,row in enumerate(rows)]


def timing_rows(lengths,seed):
    return [factor_geometry(row,2,i%2==0) for i,row in enumerate(generated_rows(lengths,seed))]


def audit(decoder,pad,device,cfg):
    torch=decoder.torch
    rows=full_fixture_rows(cfg["seed"])
    width=64
    with torch.inference_mode():
        batch=build(torch,rows,width,pad,device)
        scalar_audit(torch,batch)
        first_real=width-len(rows[0]["context"])-len(rows[0]["target"])+1
        require(not any(bool(bits[0,:first_real+1].any()) for bits in
                        [batch.local_keys,*batch.restored_keys.values()]),
                "Every generated restricted path needs an empty earliest real query")
        reference={}
        tests={}
        for mode in MODES:
            fast=decoder.logits(batch,mode)
            dense=decoder.logits(batch,mode,dense=True)
            hidden=decoder.hidden(batch,mode)
            require(bool(torch.isfinite(hidden).all()),"Generated empty/keyed branch had nonfinite hidden states")
            reference[mode]=fast
            nll,pred=decoder.reduce(fast,batch.gold)
            r=torch.arange(len(nll),device=nll.device)
            fast_ref=-torch.log_softmax(fast.float(),dim=1)[r,batch.gold]
            full_ref=-torch.log_softmax(dense.float(),dim=1)[r,batch.gold]
            one=float((nll-fast_ref).abs().max())
            two=float((nll-full_ref).abs().max())
            require(bool(torch.isfinite(full_ref).all()) and fast.dtype==dense.dtype and
                    torch.equal(pred,dense.argmax(1)) and one<=cfg["same_logits_fp32_token_nll_error_max"] and
                    two<=cfg["dense_projection_token_nll_error_max"],"Generated target-only projection mismatch")
            tests[mode]={"projection_dtype":str(fast.dtype),"dense_head_greedy_exact":True,
                        "independent_likelihood_max_delta":one,"dense_head_likelihood_max_delta":two}
        stock=decoder.logits(batch,"full",stock=True)
        full_ll,full_hit=decoder.reduce(reference["full"],batch.gold)
        stock_ll,stock_hit=decoder.reduce(stock,batch.gold)
        max_full=float((full_ll-stock_ll).abs().max())
        require(torch.equal(full_hit,stock_hit) and max_full<=cfg["dense_projection_token_nll_error_max"],
                "Frozen full mode differs from original stock causal control")
        for mode in MODES[1:]:
            live=batch.local_keys if mode=="local" else batch.restored_keys[mode]
            hidden_keys=batch.valid & ~live
            changed=batch.ids.clone()
            changed[hidden_keys]=(changed[hidden_keys]%37)+100
            require(torch.equal(batch.ids!=changed,hidden_keys),"Exact causal mutation touched additional loci")
            require(raw_equal(torch,reference[mode],decoder.logits(batch,mode,override=changed)),
                    "Masked locus can affect target-logit bits")
            require(not raw_equal(torch,reference["full"],decoder.logits(batch,"full",override=changed)),
                    "Masked locus mutation has no positive full-reader response")
            tests[mode].update(exact_mutation_invariance=True,unmasked_visible_positive=True)
        for mode,parts in MODE_PARTS.items():
            for index,part in enumerate(parts):
                other=part[:-1]+("b" if part.endswith("a") else "a")
                sibling_key=[*parts]
                sibling_key[index]=other
                sibling=next(m for m,pair in MODE_PARTS.items() if pair==tuple(sibling_key))
                add=batch.component_keys[part]
                changed=batch.ids.clone()
                changed[add]=(changed[add]%37)+100
                require(bool(add.any()) and torch.equal(batch.ids!=changed,add) and
                        not bool((add&batch.local_keys).any()) and
                        not bool((add&batch.restored_keys[sibling]).any()),
                        "Generated enabled-factor locus differs from its disabled sibling")
                require(raw_equal(torch,reference["local"],decoder.logits(batch,"local",override=changed)) and
                        raw_equal(torch,reference[sibling],decoder.logits(batch,sibling,override=changed)) and
                        not raw_equal(torch,reference[mode],decoder.logits(batch,mode,override=changed)),
                        "Enabled lexical or neighbor factor lacks exact positive and off-cell negative controls")
            tests[mode]["both_factors_positive_and_off_sibling_bit_exact"]=True
        padded=batch.ids.clone()
        padded[~batch.valid]=(padded[~batch.valid]%37)+100
        future=batch.ids.clone()
        future[:,-1]=(future[:,-1]%37)+100
        earlier=batch.target_positions<width-1
        require(bool(earlier.any()) and torch.equal(padded!=batch.ids,~batch.valid) and
                torch.equal(future!=batch.ids,(torch.arange(width,device=future.device)==width-1).expand_as(future)),
                "Generated pads or future earlier predictor controls are malformed")
        for mode in MODES:
            require(raw_equal(torch,reference[mode],decoder.logits(batch,mode,override=padded)) and
                    raw_equal(torch,reference[mode][earlier],decoder.logits(batch,mode,override=future)[earlier]),
                    "Padding/future gold reached an earlier real target predictor")
            tests[mode]["exact_pad_and_future_gold_isolation"]=True
    return {"branches":tests,"all_branches_finite":True,"scalar_key_mask_and_target_geometry":True,
            "stock_full_max_token_nll_delta":max_full}
