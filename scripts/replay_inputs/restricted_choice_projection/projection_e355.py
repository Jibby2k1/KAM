"""Fixed generated BF16 vocabulary projection panel and comparable device clocks."""

from math import fsum, isfinite
from statistics import median
from time import perf_counter

from head_e355 import require


CANDIDATE_IDS = (362, 426, 356, 423)
CANDIDATE_COUNTS = (2, 3, 4)
BATCHES = (1, 2, 8, 16)
SCALES = (0.125, 1.0, 2.0, 8.0)
LANES = ("stock_full", "contiguous_candidates", "zero_padded_128")
FAMILIES = tuple((f, s) for f in ("factorized", "random") for s in SCALES) + tuple(
    (f, 1.0) for f in ("zero", "signed_zero", "one_coordinate", "two_coordinate_cancellation", "dyadic_small_margin")
)
TILE = 128
SEED = 355071
CLOSE_MARGIN = 1 / 256
WARM_CALLS = 3
ROUND_CALLS = 16
AMORTIZE_CALLS = (1,16,128)
ORDERS = ("original", "reversed")
MAX_GPU_BYTES = 4 * 1024**3
MAX_RUN_S = 480


def poses(torch, weight, ids):
    require(len(set(ids)) == len(ids) and len(set(i%TILE for i in ids)) == len(ids)
            and min(ids) >= 0 and max(ids) < weight.shape[0],
            "candidate_ids_or_mod128_addresses_collide")
    device = weight.device
    return (torch.tensor(ids,dtype=torch.long,device=device),
            torch.tensor([i % TILE for i in ids],dtype=torch.long,device=device))


def pack(torch, weight, ids, *, synchronize=lambda: None):
    native, padded = poses(torch,weight,ids)
    synchronize()
    t0=perf_counter()
    small=weight.index_select(0,native).contiguous()
    synchronize()
    small_s=perf_counter()-t0
    synchronize()
    t0=perf_counter()
    tile=weight.new_zeros((TILE,weight.shape[1]))
    tile.index_copy_(0,padded,small)
    synchronize()
    # Count the full cost of constructing a standalone padded alternative,
    # including the same initial gather needed to construct its compact rows.
    tile_incremental_s=perf_counter()-t0
    excluded=torch.ones(TILE,dtype=torch.bool,device=weight.device)
    excluded[padded]=False
    require(small.is_contiguous() and tile.is_contiguous() and small.dtype == tile.dtype == torch.bfloat16
            and same_bits(torch,small,weight.index_select(0,native))
            and same_bits(torch,small,tile.index_select(0,padded))
            and bool((tile[excluded].contiguous().view(torch.int16) == 0).all().item()),
            "selected_output_head_weight_rows_or_tile_zeros_changed")
    return (small,tile,native,padded), {
        "original_token_ids":list(ids), "padded_mod128_rows":[i % TILE for i in ids],
        "prepacked_selected_weight_bit_identity":True, "other_padded_rows_positive_zero":True,
        "contiguous_candidates": {"persistent_weight_bytes":small.numel()*small.element_size(),
                                  "one_time_wall_s":small_s},
        "zero_padded_128": {"persistent_weight_bytes":tile.numel()*tile.element_size(),
                           "one_time_wall_s":small_s+tile_incremental_s,
                           "wall_s_additional_to_initial_row_gather":tile_incremental_s},
    }


def same_bits(torch, a, b):
    require(a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape, "BF16_comparison_shape_changed")
    return bool(torch.equal(a.contiguous().view(torch.int16),b.contiguous().view(torch.int16)))


def make_states(torch, batch, hidden, a_and_b):
    require(batch in BATCHES and hidden >= 8 and tuple(a_and_b.shape) == (2,hidden)
            and a_and_b.dtype == torch.bfloat16 and str(a_and_b.device) == "cpu",
            "generated_panel_source_geometry_changed")
    first,second=a_and_b.float()
    sets={}
    for index,(name,scale) in enumerate(FAMILIES):
        gen=torch.Generator(device="cpu")
        gen.manual_seed(SEED+8191*batch+131*index)
        if name == "factorized":
            basis=torch.randint(-16,17,(1,hidden),generator=gen).float() / 16
            factor=torch.randint(2,9,(batch,1),generator=gen).float() / 8
            sign=1.-2.*torch.randint(0,2,(batch,1),generator=gen).float()
            x=(factor*sign)*basis*scale
        elif name == "random":
            x=torch.randn((batch,hidden),generator=gen,dtype=torch.float32)*scale
        else:
            x=torch.zeros((batch,hidden),dtype=torch.float32)
            for row in range(batch):
                a=(97*row+19)%hidden
                b=(a+37)%hidden
                if a == b:
                    b=(a+1)%hidden
                if name == "signed_zero":
                    x[row,(row%2)::2]=-0.
                elif name == "one_coordinate":
                    x[row,a]=1. if row%2 == 0 else -1.
                elif name == "two_coordinate_cancellation":
                    x[row,a],x[row,b]=first[b],-first[a]
                elif name == "dyadic_small_margin":
                    # Algebraic A/B cancellation before BF16 rounding of the generated inputs.
                    x[row,a]=(first[b]-second[b])*(2.**-7)
                    x[row,b]=-(first[a]-second[a])*(2.**-7)
        tensor=x.to(torch.bfloat16).view(batch,1,hidden).contiguous()
        require(tensor.is_contiguous() and bool(torch.isfinite(tensor).all()), "bad_generated_BF16_states")
        sets[name,scale]=tensor
    return sets


def input_census(torch, x):
    raw=x.contiguous().view(torch.int16)
    return {"nonzero_entries":int(torch.count_nonzero(x).item()),
            "negative_zero_bits":int(torch.count_nonzero(raw == -32768).item())}


def ops(torch, x, weight, packs):
    small,tile,native,padded=packs
    linear=torch.nn.functional.linear
    return {
        "stock_full":lambda: linear(x,weight)[:,0,:].index_select(1,native).contiguous(),
        "contiguous_candidates":lambda: linear(x,small)[:,0,:].contiguous(),
        "zero_padded_128":lambda: linear(x,tile)[:,0,:].index_select(1,padded).contiguous(),
    }


def _output_guard(torch, out, shape):
    require(tuple(out.shape) == shape and out.dtype == torch.bfloat16 and out.is_contiguous()
            and bool(torch.isfinite(out).all().item()), "candidate_output_shape_dtype_or_finiteness")


def count(torch, mask):
    return int(torch.count_nonzero(mask).item())


def _margins(torch, logits):
    peaks=torch.topk(logits.float(),2,dim=-1,largest=True,sorted=True).values
    return peaks[:,0]-peaks[:,1]


def compare(torch, stock, test):
    require(stock.shape == test.shape, "comparison_lost_fixed_rows")
    truth=stock.contiguous().cpu()
    tested=test.contiguous().cpu()
    errors=tested.float()-truth.float()
    unequal=truth.view(torch.int16)!=tested.view(torch.int16)
    metrics={}
    for name,p in (("original",list(range(truth.shape[1]))),("reversed",list(reversed(range(truth.shape[1]))))):
        left,right=truth[:,p],tested[:,p]
        left_high=left == left.max(dim=1,keepdim=True).values
        right_high=right == right.max(dim=1,keepdim=True).values
        metrics[name]={
            "canonical_winner_changes":count(torch, left.argmax(dim=1)!=right.argmax(dim=1)),
            "top_tie_presence_changes":count(torch,(left_high.sum(dim=1)>1)!=(right_high.sum(dim=1)>1)),
            "top_argmax_set_changes":count(torch,(left_high!=right_high).any(dim=1)),
        }
    return {
        "compared_values":truth.numel(), "raw_BF16_bit_mismatch_count":count(torch,unequal),
        "numeric_mismatch_count":count(torch,errors!=0),
        "signed_zero_only_mismatch_count":count(torch,unequal & (truth == 0) & (tested == 0)),
        "positive_delta_count":count(torch,errors>0), "negative_delta_count":count(torch,errors<0),
        "maximum_absolute_delta":float(errors.abs().max().item()),
        "mean_signed_delta":float(errors.double().mean().item()),
        "minimum_signed_delta":float(errors.min().item()), "maximum_signed_delta":float(errors.max().item()),
        "orders":metrics,
    }


def check_case(torch, x, weight, packs, ids, family):
    op=ops(torch,x,weight,packs)
    refs=[op["stock_full"]()]
    lanes={}
    shape=(x.shape[0],len(ids))
    for name in LANES[1:]:
        candidate=op[name]()
        repeat=op[name]()
        baseline_after=op["stock_full"]()
        for y in (refs[-1],candidate,repeat,baseline_after):
            _output_guard(torch,y,shape)
        lanes[name]={**compare(torch,refs[-1],candidate),
                     "same_shape_alternative_repeat_exact":same_bits(torch,candidate,repeat),
                     "stock_before_and_after_exact":same_bits(torch,refs[-1],baseline_after)}
        refs.append(baseline_after)
    raw=refs[0].detach().cpu()
    margins=_margins(torch,raw)
    cancellation_rows=count(torch,raw[:,0] == 0) if family == "two_coordinate_cancellation" else None
    return {"lanes":lanes,
            "stock_candidate_values":raw.numel(), "stock_BF16_finite":True,
            "all_stock_repeats_exact":all(same_bits(torch,raw,value.cpu()) for value in refs[1:]),
            "stock_top_exact_tie_rows":count(torch,margins == 0),
            "stock_close_positive_margin_rows":count(torch,(margins > 0) & (margins <= CLOSE_MARGIN)),
            "stock_minimum_top2_margin":float(margins.min().item()),
            "cancellation_probe_zero_A_projection_rows":cancellation_rows,
            "input_bit_census":input_census(torch,x.cpu())}


def binary64_fixture(torch,x,weight,packs):
    small=packs[0].cpu().double().tolist()
    vx=x.cpu().view(x.shape[0],-1).double().tolist()
    exact=torch.tensor([[fsum(a*b for a,b in zip(row,token,strict=True)) for token in small]
                        for row in vx],dtype=torch.float64)
    stock=ops(torch,x,weight,packs)["stock_full"]().cpu()
    return {
        "measured_values":stock.numel(),
        "stock_max_absolute_error_vs_independent_binary64_sum":
            float((stock.double()-exact).abs().max().item()),
        "stock_bits_vs_independent_binary64_rounded_BF16":
            compare(torch,exact.to(torch.bfloat16),stock),
        "reference_sums_use_math_fsum_over_exact_BF16_operand_products":True,
    }


def timed(torch, weight, packs, states):
    """Matched rotation with one warmed block for each fixed generated family/scale."""
    names=LANES
    functions=[ops(torch,x,weight,packs) for x in states.values()]
    for name in names:
        for _ in range(WARM_CALLS):
            functions[0][name]()
    torch.cuda.synchronize()
    result={n:{"wall_us":[],"event_us":[],"round_indices":[]} for n in names}
    for round_id,op_by_name in enumerate(functions):
        offset=round_id%len(names)
        order=names[offset:]+names[:offset]
        for hn in order:
            fn=op_by_name[hn]
            before=torch.cuda.Event(enable_timing=True)
            after=torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start=perf_counter()
            before.record()
            for _ in range(ROUND_CALLS):
                fn()
            after.record()
            torch.cuda.synchronize()
            wall=(perf_counter()-start)*1.e6/ROUND_CALLS
            event=before.elapsed_time(after)*1.e3/ROUND_CALLS
            require(isfinite(wall) and isfinite(event) and wall>0 and event>0, "invalid_isolated_CUDA_clock")
            result[hn]["wall_us"].append(wall)
            result[hn]["event_us"].append(event)
            result[hn]["round_indices"].append(round_id)
    return result


def timing_summary(raw,pack_receipt):
    stock=raw["stock_full"]
    required_rounds=list(range(len(FAMILIES)))
    output={}
    for name,lane in raw.items():
        require(lane["round_indices"] == required_rounds and len(lane["wall_us"]) == len(FAMILIES)
                and len(lane["event_us"]) == len(FAMILIES)
                and all(x>0 and isfinite(x) for x in lane["wall_us"]+lane["event_us"]),
                "paired_timing_group_accounting_changed")
        ratios_wall=[t/s for s,t in zip(stock["wall_us"],lane["wall_us"],strict=True)]
        ratios_event=[t/s for s,t in zip(stock["event_us"],lane["event_us"],strict=True)]
        packing_us=pack_receipt.get(name,{}).get("one_time_wall_s",0.)*1.e6
        wall=median(lane["wall_us"])
        output[name] = {
            "wall_samples_us_per_call":lane["wall_us"],"event_samples_us_per_call":lane["event_us"],
            "matched_timing_rounds":len(FAMILIES),"calls_per_timed_round":ROUND_CALLS,
            "wall_median_us_per_call":wall,"event_median_us_per_call":median(lane["event_us"]),
            "median_paired_candidate_over_stock_wall_ratio":median(ratios_wall),
            "median_paired_wall_fraction_saved":1.-median(ratios_wall),
            "median_paired_CUDA_event_fraction_saved":1.-median(ratios_event),
            "wall_median_us_including_amortized_pack":
                {str(n):wall+packing_us/n for n in AMORTIZE_CALLS},
        }
    return output


def qualify(data):
    require(tuple(data) == CANDIDATE_COUNTS, "missing_candidate_count_roster")
    matrix={}
    for k in CANDIDATE_COUNTS:
        require(tuple(data[k]) == BATCHES, "missing_batch_roster")
        matrix[k]={}
        for arm in LANES[1:]:
            exact_by_b={}
            wall_by_b={}
            ratio_by_b={}
            for b, result in data[k].items():
                groups=result["numerics"]
                require(tuple((a["family"],a["scale"]) for a in groups) == FAMILIES,
                        "missing_generated_family_roster")
                exact_by_b[str(b)]=all(
                    g["all_stock_repeats_exact"] and g["lanes"][arm]["stock_before_and_after_exact"]
                    and g["lanes"][arm]["same_shape_alternative_repeat_exact"]
                    and g["lanes"][arm]["raw_BF16_bit_mismatch_count"] == 0
                    for g in groups)
                timing=result["timing"][arm]["median_paired_wall_fraction_saved"]
                ratio=result["timing"][arm]["median_paired_candidate_over_stock_wall_ratio"]
                require(isfinite(timing) and isfinite(ratio) and ratio > 0 and timing == 1.-ratio,
                        "invalid_paired_speed_fraction")
                wall_by_b[str(b)]=timing
                ratio_by_b[str(b)]=ratio
            faster=[b for b in BATCHES if ratio_by_b[str(b)] <= .90]
            passed=all(exact_by_b.values()) and len(faster)>=3 and 8 in faster
            matrix[k][arm] = {
                "all_generated_BF16_bits_exact":all(exact_by_b.values()), "bit_parity_by_batch":exact_by_b,
                "median_paired_synchronized_wall_fraction_saved_by_batch":wall_by_b,
                "at_least_10_percent_synchronized_wall_saved_batch_sizes":faster,
                "qualifies_for_separate_native_numerical_assessment_this_candidate_count":passed,
            }
    return {"by_candidate_count":{str(k):v for k,v in matrix.items()},
            "method_pass_at_all_registered_candidate_counts":{
                arm:all(v[arm]["qualifies_for_separate_native_numerical_assessment_this_candidate_count"]
                        for v in matrix.values()) for arm in LANES[1:]}}
