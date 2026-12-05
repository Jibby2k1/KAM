"""Check both token and independently rendered geometry of whole-table rotations."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from tokenizers import Tokenizer

from native_contract import canon, owner_dir, read_json, require, signed, write_once
import propagation_wire

STUDY="kam-georgia-native-row-crossover-source-v1"
OLD="dcd512116cfc44a25b6369dbc9a0f4f348eb47d1c2aa7f0a2440e72117749dce"
TOKENIZER="c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONF="f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
ENDPOINT=re.compile(r"^13[0-9]{9} \| [1-9][0-9]*$",re.MULTILINE|re.ASCII)


def order(shift):
    return tuple((position-shift)%4 for position in range(4))


def token_rotation(tokens,spans,perm):
    chunks=[tokens[a:b] for a,b in spans]
    return tokens[:spans[0][0]]+[word for old in perm for word in chunks[old]]+tokens[spans[-1][1]:]


def independent_render(tokenizer,tokens,perm):
    text=tokenizer.decode(tokens,skip_special_tokens=False)
    found=list(ENDPOINT.finditer(text))
    require(len(found)==4 and all(found[i].end()+1==found[i+1].start() for i in range(3))
            and all(text[found[i].end()]==chr(10) for i in range(3)),
            "independent text renderer failed to identify the exact four table rows")
    start,end=found[0].start(),found[-1].end()
    replaced=text[:start]+"\n".join(found[old].group() for old in perm)+text[end:]
    return tokenizer.encode(replaced,add_special_tokens=False).ids


def rotate(payload,tokenizer,shift):
    perm=order(shift)
    prior_to_new={old:new for new,old in enumerate(perm)}
    cases,case_index=[],{}
    for old_case in payload["cases"]:
        spans=old_case["row_spans"]
        require(len(spans)==4 and all(b-a==9 for a,b in spans)
                and all(spans[i][1]==spans[i+1][0] for i in range(3)),
                "whole rows no longer have equal, contiguous support")
        values=[]
        for new,old in enumerate(perm):
            delta=spans[new][0]-spans[old][0]
            values.append([z+delta for z in old_case["value_spans"][old]])
        replacement=old_case|{"target_row":prior_to_new[old_case["target_row"]],"value_spans":values}
        replacement["pairs"]=[row|{"changed_rows":sorted(prior_to_new[i] for i in row["changed_rows"])}
                              for row in old_case["pairs"]]
        cases.append(replacement)
        case_index[old_case["id"]]=spans
    views=[]
    for row in payload["rows"]:
        spans=case_index[row["case_id"]]
        tokens=token_rotation(row["input_ids"],spans,perm)
        reference=independent_render(tokenizer,row["input_ids"],perm)
        require(tokens==reference and len(tokens)==len(row["input_ids"])==105,
                "whole-token rotation differs from independently rendered Llama input")
        require(tokens[:spans[0][0]]==row["input_ids"][:spans[0][0]]
                and tokens[spans[-1][1]:]==row["input_ids"][spans[-1][1]:],
                "a rotation affected the fixed prompt or answer fields")
        views.append(row|{"input_ids":tokens})
    returned=payload|{"cases":cases,"rows":views}
    validated=propagation_wire.validate_wire(returned|{"study":propagation_wire.WIRE_STUDY})
    require(len(validated)==24 and Counter(case.native.target_row for case in validated)==dict.fromkeys(range(4),6),
            "the original county and row-position balance changed")
    return returned


def run(args):
    owner_dir(args.wire.parent)
    owner_dir(args.out)
    payload=read_json(args.wire,OLD,private=True)
    require(payload["study"]=="kam-georgia-pl2020-cube-blind-wire-v1"
            and len(payload["rows"])==864 and len(payload["cases"])==24,
            "the full blind Georgia roster is required")
    signed(args.tokenizer/"tokenizer.json",TOKENIZER,bytes_out=False)
    signed(args.tokenizer/"tokenizer_config.json",CONF,bytes_out=False)
    tokenizer=Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    checked=[]
    for shift in range(4):
        changed=rotate(payload,tokenizer,shift)
        require(shift or changed==payload,"the zero shift does not reproduce the archived blind wire")
        fold={row["id"]:row for row in changed["cases"]}
        require(all(new["target_row"]==(old["target_row"]+shift)%4
                    for old in payload["cases"] for new in (fold[old["id"]],)),
                "a source position failed to follow its county rotation")
        checked.append(sha256(canon(changed)).hexdigest())
    output={"study":STUDY,"old_wire_sha256":OLD,"tokenizer_sha256":TOKENIZER,"tokenizer_config_sha256":CONF,
            "rotated_token_commitments":checked,"county_families":24,"row_rotations_per_county":4,
            "views":3456,"paired_cases_checked":24*54*4,"literal_rerender_parity":True,
            "native_pair_geometry_checked":True,"owner_labels_opened":False,"model_forwards":0}
    write_once(args.out/"row-rotation.safe.json",output)
    print(sha256(canon(output)).hexdigest())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--wire",type=Path,required=True)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    try:
        run(parser.parse_args())
    except (OSError,KeyError,ValueError,TypeError,RuntimeError) as error:
        raise SystemExit(f"Blind crossover geometry stopped ({type(error).__name__}).") from None
