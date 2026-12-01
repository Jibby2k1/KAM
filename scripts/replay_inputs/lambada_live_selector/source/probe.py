"""Generated full and local numerical admission for exact E164 geometry."""
from common import require
from geometry import build, raw_equal, structural_fixture


def explicit_projection(decoder, batch, mode, cfg):
    torch = decoder.torch
    fast = decoder.logits(batch, mode)
    dense = decoder.logits(batch, mode, dense=True)
    nll, predictions = decoder.reduce(fast, batch.gold)
    index = torch.arange(len(nll), device=nll.device)
    ref = -torch.log_softmax(fast.float(), dim=1)[index, batch.gold]
    dense_ref = -torch.log_softmax(dense.float(), dim=1)[index, batch.gold]
    reduce_error = float((nll-ref).abs().max())
    dense_error = float((nll-dense_ref).abs().max())
    require(bool(torch.isfinite(nll).all() and torch.isfinite(dense_ref).all()) and
            reduce_error <= cfg["same_logits_fp32_token_nll_error_max"] and
            dense_error <= cfg["dense_projection_token_nll_error_max"] and
            fast.dtype == dense.dtype and torch.equal(predictions,dense.argmax(1)),
            "Generated gathered/raw full-vocabulary likelihood differs")
    return fast, {"logits_dtype": str(fast.dtype), "fp32_nll_max_error": reduce_error,
                  "dense_nll_max_error": dense_error, "dense_greedy_exact": True}


def audit(decoder, rows, pad, device, cfg):
    torch = decoder.torch
    with torch.inference_mode():
        width = 64
        batch = build(torch, rows, width, pad, device)
        structural_fixture(torch,batch,rows)
        local_hidden = batch.valid & ~batch.local_keys
        require(bool(local_hidden.any() and (~batch.valid).any()), "Generated keys missing local or pad exercise")
        pad_mutant = batch.ids.clone()
        hidden_mutant = batch.ids.clone()
        future_mutant = batch.ids.clone()
        pad_mutant[~batch.valid] = (pad_mutant[~batch.valid] % 29) + 100
        hidden_mutant[local_hidden] = (hidden_mutant[local_hidden] % 47) + 100
        future_mutant[:,-1] = (future_mutant[:,-1] % 47) + 100
        require(torch.equal(pad_mutant!=batch.ids,~batch.valid) and
                torch.equal(hidden_mutant!=batch.ids,local_hidden) and
                torch.equal(future_mutant[:,-1]!=batch.ids[:,-1],
                            torch.ones_like(batch.ids[:,-1],dtype=torch.bool)),
                "Generated substitutions are not exact")
        earlier = batch.target_positions < width-1
        require(bool(earlier.any()), "Generated future-gold exercise has no earlier target")
        full, info = explicit_projection(decoder,batch,"full",cfg)
        stock = decoder.logits(batch,"full",stock=True)
        f_loss, f_arg = decoder.reduce(full,batch.gold)
        s_loss, s_arg = decoder.reduce(stock,batch.gold)
        stock_error = float((f_loss-s_loss).abs().max())
        require(torch.equal(f_arg,s_arg) and stock_error <= cfg["dense_projection_token_nll_error_max"],
                "E164-shaped full scorer differs from stock left-padded full path")
        full_pad = decoder.logits(batch,"full",override=pad_mutant)
        full_future = decoder.logits(batch,"full",override=future_mutant)
        full_hidden = decoder.logits(batch,"full",override=hidden_mutant)
        require(raw_equal(torch,full,full_pad) and
                raw_equal(torch,full[earlier],full_future[earlier]) and
                not raw_equal(torch,full,full_hidden),
                "Full path padding/future isolation or visible positive control failed")
        checks = {"full_projection": info, "stock_full_token_nll_delta": stock_error,
                  "full_padding_and_future_bits_exact": True, "full_hidden_mutation_positive": True}
        try:
            local, info = explicit_projection(decoder,batch,"local",cfg)
            local_pad = decoder.logits(batch,"local",override=pad_mutant)
            local_future = decoder.logits(batch,"local",override=future_mutant)
            local_unseen = decoder.logits(batch,"local",override=hidden_mutant)
            require(raw_equal(torch,local,local_pad) and
                    raw_equal(torch,local[earlier],local_future[earlier]) and
                    raw_equal(torch,local,local_unseen),
                    "Local path padding, future gold or distant-prefix bits changed")
        except ValueError as exc:
            checks.update(local_passed=False, local_reason=str(exc))
        else:
            checks.update(local_passed=True, local_projection=info,
                          local_hidden_padding_future_bits_exact=True)
        return checks
