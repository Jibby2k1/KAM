"""Independent exact float/causality canaries on generated old-locus cases."""
from common import require
from distal_geometry import MODES, build, generated_examples, scalar_audit
from geometry import raw_equal
from legacy_runner import generated_rows


def full_fixture_rows(seed):
    return generated_examples(generated_rows([(52,1),(59,3),(45,4),(48,2)],seed))


def timing_rows(lengths,seed):
    rows=generated_rows(lengths,seed)
    for row in rows:
        n=len(row["context"])
        begins=range(0,n-33)
        a,b=next((i,i+2) for i in begins if i+3<n-32 and (n-i-2)//16==(n-i-4)//16)
        row.update(keep_a_key_positions=[a,a+1],keep_b_key_positions=[b,b+1])
    return rows


def audit(decoder,pad,device,cfg):
    torch=decoder.torch
    rows=full_fixture_rows(cfg["seed"])
    width=64
    with torch.inference_mode():
        batch=build(torch,rows,width,pad,device)
        scalar_audit(torch,batch)
        require(not bool(batch.local_keys[0,:13].any()) and
                not bool(batch.restored_keys["keep_b"][0,:13].any()),
                "Local and add-back probes must contain empty early causal queries")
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
        for mode in MODES[2:]:
            add=batch.restored_keys[mode] & ~batch.local_keys
            mutated=batch.ids.clone()
            mutated[add]=(mutated[add]%37)+100
            require(bool(add.any()) and torch.equal(batch.ids!=mutated,add),"Wrong restored-key intervention")
            require(raw_equal(torch,reference["local"],decoder.logits(batch,"local",override=mutated)) and
                    not raw_equal(torch,reference[mode],decoder.logits(batch,mode,override=mutated)),
                    "Restored keys must affect only the mode in which they are exposed")
            tests[mode]["restored_key_positive_and_local_bit_exact"]=True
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
