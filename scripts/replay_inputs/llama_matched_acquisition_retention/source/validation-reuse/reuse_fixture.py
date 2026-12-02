"""Generated exact native scope binds bytes, family, positions, and EOS."""
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from prove_reuse import hash_bytes, normalized, rebuild, prove_domain, validate_strict
from check_anchor_tapes import field
from prove_reuse import STRICT_SHA

WIDTH=513


class ExactEncoder:
    eos_token_id=9999

    def __init__(self,assets):
        self.assets=assets

    def encode(self,text,*,add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Fixture forbids individual auto BOS/EOS")
        return self.assets.get(text,[])


def digest(text):
    return hash_bytes(text.encode())


def need_error(function):
    try:
        function()
    except ValueError:
        return True
    raise AssertionError("Invalid source-only exception was admitted")


def fixtures(out):
    counts={}
    with TemporaryDirectory() as name:
        root=Path(name)
        for domain in ("wiki","code"):
            docs=(" = Verified Source = \nFirst exact payload.", " = Separate Source = \nOther exact payload.")
            family="article:verified source" if domain=="wiki" else "repo:fixture/source"
            obj=root/(domain+".bin")
            obj.write_bytes(("\n\x00\n".join(docs)+"\n\x00\n").encode())
            texts={docs[0]:list(range(1,701)),docs[1]:list(range(2000,2800))}
            tok=ExactEncoder(texts)
            bits=np.array(texts[docs[0]]+[tok.eos_token_id]+texts[docs[1]][:744],dtype="<u4")
            archived=rebuild(domain,obj,tok,bits)
            assert len(archived)==2 and archived[-1].content_end==len(bits)
            broken=bits.copy()
            broken[700]=30000
            assert need_error(lambda:rebuild(domain,obj,tok,broken))

            first=bits[17:17+WIDTH]
            others=np.arange(11*513,dtype="<u4").reshape((11,513))+15000
            data=np.concatenate([first[None],others],axis=0)
            witness={"doc_raw_sha256":digest(docs[0]),"doc_normalized_sha256":digest(normalized(docs[0])),
                     "member_doc_family":family,"start_token":17,"window_sha256":hash_bytes(first.tobytes())}
            src={witness["doc_raw_sha256"]:{"normalized_sha256":witness["doc_normalized_sha256"],"families":[family]}}
            locks=[witness]+[{**witness,"window_sha256":hash_bytes(entry.tobytes())} for entry in others]
            assert prove_domain(domain,bits,archived,data,locks,src)==1
            assert need_error(lambda:prove_domain(domain,bits,archived,data,[{**witness,"start_token":18},*locks[1:]],src))
            ambiguity={witness["doc_raw_sha256"]:{**src[witness["doc_raw_sha256"]],"families":[family,"another"]}}
            assert need_error(lambda:prove_domain(domain,bits,archived,data,locks,ambiguity))
            fake=[replace(archived[0],raw_sha256=digest(docs[1])),archived[1]]
            assert need_error(lambda:prove_domain(domain,bits,fake,data,locks,src))
            cross=[replace(archived[0],content_end=512),archived[1]]
            assert need_error(lambda:prove_domain(domain,bits,cross,data,locks,src))
            dupe=bits.copy()
            begin=archived[1].start+17
            dupe[begin:begin+WIDTH]=first
            assert need_error(lambda:prove_domain(domain,dupe,archived,data,locks,src))
            counts[domain]={"supported_positive":1,"separate_negative_controls":6}
    actual=Path("/private/tmp/kam-dec01/native_matched_acquisition_e176/anchor-cpu-audit-53738637.json")
    validate_strict(field(actual,STRICT_SHA))
    import json
    with out.open("x") as f:
        json.dump({"generated_only":counts,"immutable_original_strict_receipt_authenticated":True,
                   "anchor_docs_or_tapes_opened_locally":False,"any_models_or_held_outcomes_opened":False},f,indent=2,sort_keys=True)
        f.write("\n")
    print("E176 old-development exact same-content source exception fixture passed.")


if __name__=="__main__":
    from argparse import ArgumentParser
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    fixtures(ap.parse_args().out)
