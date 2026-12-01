"""Independent token, locator and scored-query geometry audit of the E171 private wire."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from build_wire import PLAN, canonical, checked, digest, read, save


def distinct_spans(offsets, span):
    lo, hi = span
    result = [i for i, (a,b) in enumerate(offsets) if a < b and a < hi and b > lo]
    characters = {j for i in result for j in range(*offsets[i]) if lo <= j < hi}
    assert len(characters) == hi-lo
    return result


def replay(args):
    path=args.wire
    receipt=read(path/"inference/source-receipt.json")
    assert digest(path/"inference/source-receipt.json")==digest(path/"scorer/source-receipt.json")
    config=checked(PLAN,receipt["mask_protocol_sha256"])
    data=checked(path/"inference/private-held.json",receipt["held_wire_sha256"])
    roles=checked(path/"scorer/private-groups.json",receipt["group_map_sha256"])
    hashes=checked(path/"inference/private-allowlist.json",receipt["allowlist_sha256"])
    assert len(data)==len(roles)==len(hashes)==config["rows"]==384
    assert digest(args.e168_source)=="f2e2daf6ca74a10e45d6a88e39af02a42af28aab7e73cc61f4564dedbbcf9882"
    spec=spec_from_file_location("original_e168_lexical",args.e168_source)
    lexical=module_from_spec(spec)
    spec.loader.exec_module(lexical)
    assert digest(args.development)==receipt["author_source_pin_sha256"]
    assert digest(args.tokenizer/"tokenizer.json")==receipt["stack_tokenizer_file_pins"]["tokenizer.json"]
    codec=Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    corpus=pq.read_table(args.development,columns=["text"]).column("text").to_pylist()
    width_count,target_count,role_count=Counter(),Counter(),Counter()
    shape_max=Counter()
    pairs=predecessor_checks=0
    for i, row in enumerate(data):
        assert set(row)=={"id","context","target","mask_a_key_positions","mask_b_key_positions"}
        assert row["id"]==i and sha256(canonical(row)).hexdigest()==hashes[i]
        role=roles[str(i)]
        assert set(role)=={"group","target_mode"} and role["target_mode"] in ("mask_a","mask_b")
        original=corpus[role["group"]]
        head, gap, last=original.rpartition(" ")
        assert head and gap and last
        context=head.rstrip()
        target=original[len(context):]
        x=codec.encode(context)
        z=codec.encode(original)
        assert x.ids==row["context"] and z.ids==x.ids+row["target"]
        gold=lexical.supported_target(target)
        spans=lexical.word_spans(context)
        target_spans=[span for span in spans if lexical.norm(context[span[0]:span[1]])==gold]
        one,=target_spans
        a,b=row["mask_a_key_positions"],row["mask_b_key_positions"]
        actual,foil=(a,b) if role["target_mode"]=="mask_a" else (b,a)
        assert distinct_spans(x.offsets,one)==actual
        non_gold=[span for span in spans if lexical.norm(context[span[0]:span[1]])!=gold
                  and lexical.match_status(span,x.offsets,len(x.ids)-32)=="distal"]
        assert any(distinct_spans(x.offsets,other)==foil for other in non_gold)
        w=len(z.ids)-1
        c=len(x.ids)
        n=len(row["target"])
        bucket=min(wid for wid in config["width_ceilings"] if wid>=w)
        local_tag=[None]*(bucket-w)+list(range(w))
        assert len(local_tag)==bucket
        removed_lists=[[j for j,rel in enumerate(local_tag) if rel in selected] for selected in (a,b)]
        assert len(a)==len(b)==len(set(a))==len(set(b)) in (1,2)
        assert not set(a)&set(b) and max(a+b)<c-32
        assert (c-max(a)-1)//16==(c-max(b)-1)//16
        for selected, physical in zip((a,b),removed_lists,strict=True):
            assert [local_tag[j] for j in physical]==selected
            for target_subtoken in range(n):
                predictor=c+target_subtoken-1
                before_keys={j for j,rel in enumerate(local_tag) if rel is not None and rel<=predictor}
                after_keys={j for j,rel in enumerate(local_tag) if rel is not None and rel<=predictor and rel not in selected}
                assert before_keys-after_keys==set(physical)
                assert local_tag.index(predictor) in after_keys
                predecessor_checks+=1
        pairs+=1
        width_count[bucket]+=1
        shape_max[bucket]=max(shape_max[bucket],n)
        target_count[n]+=1
        role_count[role["target_mode"]]+=1
    assert len({row["group"] for row in roles.values()})==receipt["groups"]==pairs
    assert receipt["width_buckets"]==[{"ceiling":k,"rows":v,"max_target_tokens":shape_max[k]}
                                    for k,v in sorted(width_count.items())]
    assert receipt["target_token_histogram"]=={str(k):v for k,v in target_count.items()}
    assert receipt["source_assignments_by_blinded_mode"]==role_count
    return {"experiment":"E171-native-key-mask-v1","both_private_stage_commitments_verified":True,
            "same_original_tokens_by_direct_tokenizer_file":pairs,"exact_target_and_non_gold_sham_token_pairs":pairs,
            "padded_source_mask_roundtrips":2*pairs,"target_predecessor_positions_preserved":predecessor_checks,
            "source_receipt_sha256":digest(path/"inference/source-receipt.json"),
            "private_row_outputs_exported":0,"model_result_files_opened":0,"hpg_calls":0}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("wire","development","tokenizer","e168-source","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    a=p.parse_args()
    save(a.output,replay(a))
