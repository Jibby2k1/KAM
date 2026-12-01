"""Independent blind checked-wire geometry; uses no model, CUDA, or role map."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARMS=("full","mask_a","mask_b")
PAYLOAD={"id","context","target","mask_a_key_positions","mask_b_key_positions"}


def with_sha(path,expected):
    with path.open("rb") as handle:
        actual=file_digest(handle,"sha256").hexdigest()
    if actual!=expected:
        raise ValueError("committed source or blinded wire differs")
    return json.loads(path.read_bytes())


def test(cond,message):
    if not cond:
        raise ValueError(message)


def verify(source,wire,cfg):
    test(len(wire)==source["rows"]==cfg["rows"] and isinstance(wire,list),"Wrong sealed row count")
    count_by_shape=Counter()
    longest_target=Counter()
    target_lengths=Counter()
    old_distance=Counter()
    mask_width=Counter()
    no_earlier_branch=Counter()
    total_preds=0
    for row_id,row in enumerate(wire):
        test(set(row)==PAYLOAD and type(row["id"]) is int and row["id"]==row_id,
             "Blinded wire retains no roles and exact original contiguous run IDs")
        left=tuple(row["context"])
        target=tuple(row["target"])
        test(left and target and all(type(token) is int and 0<=token<128256 for token in left+target),
             "Invalid old Llama vocabulary or empty source tokens")
        context_n=len(left)
        word_n=len(target)
        physical_n=context_n+word_n-1
        options=[w for w in cfg["bucket_ceilings"] if w>=physical_n]
        test(options and physical_n<=cfg["panel_max_physical_tokens"],"Blinded physical shape beyond registered ceiling")
        width=min(options)
        padding=width-physical_n
        carrier=[None]*padding+list(left+target[:-1])
        positions=[max(0,i-padding) for i in range(width)]
        full_keys=set(range(padding,width))
        scored=set(range(padding+context_n-1,width))
        test(len(scored)==word_n and positions[min(scored)]==context_n-1,"Physical target predecessor count changed")
        allowed={"full":full_keys}
        middles=[]
        by_branch={}
        for m in ARMS[1:]:
            original=list(row[m+"_key_positions"])
            test(len(original) in (1,2) and all(type(x) is int for x in original) and
                 original==list(range(original[0],original[0]+len(original))) and
                 0<=original[0]<=original[-1]<context_n-32,"Noncanonical or impermissible key removal")
            physical={padding+i for i in original}
            allowed[m]=full_keys-physical
            test(allowed[m]^full_keys==physical and scored<=allowed[m] and
                 set(range(padding+context_n-32,width))<=allowed[m],"Unexpected mask XOR or late access exclusion")
            middles.append((context_n-original[-1]-1)//16)
            by_branch[m]=physical
        a,b=(by_branch[m] for m in ARMS[1:])
        test(len(a)==len(b) and not (a&b) and middles[0]==middles[1],
             "Wrong matched old-distance bin or physical mask cardinality")
        for m in ARMS:
            eligible=allowed[m]
            test(all(carrier[k] is not None for k in eligible),"Padding escaped the key guard")
            for q in scored:
                active={k for k in eligible if k<=q}
                test(q in active and min(active)<=q and max(active)==q and
                     all(k<=q for k in active),"Scored query lost self, was all-masked, or received a future key")
            no_earlier_branch[m]+=int(padding not in eligible)
        count_by_shape[width]+=1
        longest_target[width]=max(longest_target[width],word_n)
        target_lengths[str(word_n)]+=1
        mask_width[str(len(a))]+=1
        old_distance[str(middles[0])]+=1
        total_preds+=word_n
    census=[{"ceiling":w,"rows":count_by_shape[w],"max_target_tokens":longest_target[w]} for w in sorted(count_by_shape)]
    test(census==source["width_buckets"] and dict(target_lengths)==source["target_token_histogram"] and
         total_preds==source["target_tokens"] and dict(mask_width)==source["mask_span_width_counts"],"Wire census differs from source seal")
    batch=cfg["batch"]
    return {"blinded_wire_sha256":source["held_wire_sha256"],"rows":len(wire),"targets":total_preds,
            "bucket_census_equal":True,"all_three_physical_shapes_and_tail_keys_exact":True,"causal_keys_exact":True,
            "only_old_keys_differ":True,"span_counts":dict(mask_width),"old_distance_bins":dict(old_distance),
            "first_real_key_masked_branch_counts":dict(no_earlier_branch),
            "batches_per_arm":sum((c+batch-1)//batch for c in count_by_shape.values()),
            "no_native_role_map_or_model_outcome_opened":True}


def main(args):
    cfg=json.loads((HERE/"plan.json").read_bytes())
    source=with_sha(HERE/"source-receipt.json",cfg["source_receipt_sha256"])
    wire=with_sha(args.blind_wire,source["held_wire_sha256"])
    report=verify(source,wire,cfg)
    with args.out.open("x") as handle:
        json.dump(report,handle,indent=2,sort_keys=True)
        handle.write("\n")
    print("E171 independent blinded physical geometry matched the complete held digest.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--blind-wire",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
