"""Matched full-reader generated controls with the BF16 BLAS flag as the only new factor."""
from math import fsum, isfinite
from statistics import median
from time import perf_counter

from common import require
from compact import build_compact, support_audit
from diagnose import WORD_NLL_GATE, differences, same_raw
from distal_geometry import build, scalar_audit
from geometry import mask
from reduction import reduction_flag
from run_compaction import score_rows

ARMS = {'physical_true': (False,True), 'compact_true': (True,True),
        'physical_false': (False,False), 'compact_false': (True,False)}
COMPARISONS = {'stock_compaction': ('physical_true','compact_true'),
               'disabled_compaction': ('physical_false','compact_false'),
               'deployment_vs_stock_physical': ('physical_true','compact_false'),
               'physical_flag_effect': ('physical_true','physical_false'),
               'compact_flag_effect': ('compact_true','compact_false')}
DECISIVE = ('stock_compaction','disabled_compaction','deployment_vs_stock_physical')
TAPS = ('input_norm','q_proj','k_proj','v_proj')
TIMING_ROUNDS = 8


def trace(torch, reader, batch, active, live):
    core = reader.model.model
    layer0 = core.layers[0]
    expected_attention = mask(torch, live)
    visible = live.nonzero(as_tuple=True)
    taps, handles, layer_checks = {}, [], []
    entry_checked = []

    def layer_inputs(_module, _args, kw):
        seen = kw['attention_mask']
        require(seen.dtype == torch.bool and torch.equal(seen, expected_attention)
                and torch.equal(kw['position_ids'], batch.positions), 'actual backbone layer mask or positions changed')
        layer_checks.append(True)

    def entry(module, args, kw):
        require(torch.equal(kw['input_ids'], batch.ids) and kw['use_cache'] is False,
                'reader changed carrier tokens or enabled cache')
        layer_inputs(module,args,kw)
        entry_checked.append(True)

    def value_hook(name):
        def receive(_module, _args, out):
            require(name not in taps and out.ndim == 3 and out.shape[:2] == live.shape,
                    'first-layer QKV tap not uniquely aligned')
            taps[name] = out[visible].detach().contiguous().cpu()
        return receive

    try:
        handles.append(core.register_forward_pre_hook(entry,with_kwargs=True))
        for layer in core.layers:
            handles.append(layer.register_forward_pre_hook(layer_inputs,with_kwargs=True))
        handles.append(layer0.input_layernorm.register_forward_hook(value_hook('input_norm')))
        for name in TAPS[1:]:
            handles.append(getattr(layer0.self_attn,name).register_forward_hook(value_hook(name)))
        logits = reader.logits(batch, active)
    finally:
        for handle in handles:
            handle.remove()
    require(set(taps) == set(TAPS) and len(entry_checked) == 1 and len(layer_checks) == len(core.layers)+1,
            'actual benchmark projection or all-layer mask hooks missing')
    return logits, taps, len(layer_checks)


def endpoint(torch, reader, batch, logits):
    require(logits.dtype == torch.bfloat16 and logits.ndim == 2 and logits.shape[0] == len(batch.gold)
            and logits.shape[1] >= 2 and bool(torch.isfinite(logits).all()), 'invalid BF16 target projection')
    nll, pred = reader.reduce(logits, batch.gold)
    require(bool(torch.isfinite(nll).all()), 'nonfinite FP32 metric')
    word = score_rows(batch.counts, nll, pred == batch.gold)
    top = logits.float().topk(2,dim=1).values
    return {'raw': logits.detach().contiguous().cpu(), 'words': word,
            'nll': nll.cpu(), 'pred': pred.cpu(), 'top2_gap': (top[:,0]-top[:,1]).cpu()}


def paired_metrics(torch, before, after, taps_before, taps_after):
    raw = differences(torch, before['raw'], after['raw'])
    a,b = before['words'],after['words']
    word_nll = [right[0]-left[0] for left,right in zip(a,b,strict=True)]
    worst = max(map(abs,word_nll))
    changed = before['pred'] != after['pred']
    greedy = int(changed.sum())
    checkpoint = {name:differences(torch,taps_before[name],taps_after[name]) for name in TAPS}
    checkpoint['target_logits'] = raw
    earliest = next((name for name in (*TAPS,'target_logits') if checkpoint[name]['changed_raw_bits']),None)
    def margins(end):
        gaps = end['top2_gap']
        return {'min_margin': float(gaps.min()), 'ties': int((gaps==0).sum()),
                'maximum_margin_at_argmax_change': float(gaps[changed].max()) if greedy else None}
    return {'target_vocabulary_logits': raw, 'n_targets': len(changed), 'n_words': len(word_nll),
            'mean_word_nll_change': fsum(word_nll)/len(word_nll), 'max_abs_word_nll_change': worst,
            'max_abs_token_nll_change': float((after['nll']-before['nll']).abs().max()),
            'argmax_disagreements': greedy, 'word_correctness_disagreements':sum(l[1]!=r[1] for l,r in zip(a,b,strict=True)),
            'before_word_correct': sum(x[1] for x in a), 'after_word_correct':sum(x[1] for x in b),
            'before_word_nll': fsum(x[0] for x in a)/len(a), 'after_word_nll': fsum(x[0] for x in b)/len(b),
            'before_top2_margin': margins(before), 'after_top2_margin': margins(after),
            'early_projection_taps': {k:checkpoint[k] for k in TAPS}, 'first_different_measured_site': earliest,
            'raw_bitwise_target_parity': raw['changed_raw_bits']==0, 'practical_gate_pass': worst<=WORD_NLL_GATE and greedy==0}


def run_case(torch, model, compact, rows, mode, pad, device, *, renumber_check):
    physical = build(torch,rows,64,pad,device)
    packed = build_compact(torch,rows,pad,device,mode)
    scalar_audit(torch,physical)
    support_audit(physical,packed,rows,mode)
    require(tuple(physical.ids.shape) == (4,64) and tuple(packed.ids.shape) == (4,40), 'locked carrier shapes changed')
    live = physical.local_keys if mode=='local' else physical.restored_keys[mode]
    hidden = physical.valid & ~live
    mutation = physical.ids.clone()
    mutation[hidden] = (mutation[hidden] % 37)+100
    require(bool(hidden.any()) and torch.equal(mutation != physical.ids,hidden), 'invalid inaccessible-token mutation')
    wrong = build_compact(torch,rows,pad,device,mode,renumber=True) if renumber_check else None
    operands, all_taps, repeats, masked_checks, wrong_rope, actual_checks = {}, {}, {}, {}, {}, {}
    for arm,(short,flag) in ARMS.items():
        reader, batch, active, keep = ((compact,packed,'full',packed.valid) if short else (model,physical,mode,live))
        with reduction_flag(torch,flag):
            logits,taps,n = trace(torch,reader,batch,active,keep)
            actual_checks[arm] = n
            repeats[arm] = same_raw(torch,logits,reader.logits(batch,active))
            if short and wrong is not None:
                wrong_rope[arm] = not same_raw(torch,logits,reader.logits(wrong,active))
            if not short:
                masked_checks[arm] = same_raw(torch,logits,reader.logits(batch,active,override=mutation))
            operands[arm] = endpoint(torch,reader,batch,logits)
            all_taps[arm] = taps
        del logits
    matched = {name: paired_metrics(torch,operands[a],operands[b],all_taps[a],all_taps[b])
               for name,(a,b) in COMPARISONS.items()}
    return {'comparisons':matched,'same_arm_repeats_raw_exact':repeats,'masked_mutation_exact':masked_checks,
            'renumbered_rope_changes_logits':wrong_rope, 'actual_mask_position_checks':actual_checks,
            'support_gold_and_positions_exact':True, 'physical_shape':[4,64], 'compact_shape':[4,40],
            'words': len(physical.counts), 'target_tokens':sum(physical.counts), 'aligned_retained_rows':int(live.sum())}


def decisions(cases):
    require(len(cases)==27, 'expected exactly 27 generated fidelity cases')
    common = (all(c['support_gold_and_positions_exact'] and all(c['same_arm_repeats_raw_exact'].values())
                  and all(c['masked_mutation_exact'].values()) and all(c['renumbered_rope_changes_logits'].values()) for c in cases))
    practical = {n:sum(c['comparisons'][n]['practical_gate_pass'] for c in cases) for n in COMPARISONS}
    bitwise = {n:sum(c['comparisons'][n]['raw_bitwise_target_parity'] for c in cases) for n in COMPARISONS}
    return {'matched_support_control_and_repeat_gate': bool(common), 'practical_pass_cases_by_contrast':practical,
            'raw_bitwise_pass_cases_by_contrast':bitwise,
            'timing_admitted': common and all(practical[k]==len(cases) for k in DECISIVE),
            'exact_deployment_bitwise_gate': common and bitwise['deployment_vs_stock_physical']==len(cases)}


def timed_order(initial_offset):
    """Williams square and its reversed orders, rotating first condition by matched setup."""
    names = tuple(ARMS)
    pattern = (0,1,3,2)
    rows = tuple(tuple(names[(j+initial_offset+offset)%len(names)] for j in pattern) for offset in range(len(names)))
    return rows + tuple(row[::-1] for row in rows)


def measure_case(torch,model,compact,rows,mode,pad,first,guard):
    def measure(arm):
        short,flag = ARMS[arm]
        with reduction_flag(torch,flag):
            torch.cuda.synchronize()
            start = perf_counter()
            if short:
                batch = build_compact(torch,rows,pad,'cuda',mode)
                compact.evaluate(batch,'full')
            else:
                batch = build(torch,rows,64,pad,'cuda')
                model.evaluate(batch,mode)
            torch.cuda.synchronize()
            return 1e3*(perf_counter()-start)
    order = timed_order(first)
    for condition in order[0]:
        measure(condition)
    samples = {arm: [] for arm in ARMS}
    for sequence in order:
        guard()
        for condition in sequence:
            samples[condition].append(measure(condition))
    require(all(len(v)==TIMING_ROUNDS and all(isfinite(x) and x>0 for x in v) for v in samples.values()), 'timing rounds incomplete')
    ratios = {name:[under/base for base,under in zip(samples[a],samples[b],strict=True)]
              for name,(a,b) in COMPARISONS.items()}
    return {'per_round_ms':samples,'same_round_ratio_compared_to_reference':ratios,
            'median_ms':{key:median(v) for key,v in samples.items()},
            'median_ratio':{key:median(v) for key,v in ratios.items()}}
