"""Generated exact proof-by-enumeration of the single removed E447 grammar branch."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import force_e452 as method
import grammar_e447 as g
from run_grammar_e447 import Restrict
import shape_e447 as source


def fixture(vocab, verify_cpu_mask):
    atoms = ("1","12","-3.5%","const_m1")
    old=g.Grammar(atoms,vocab.tokens)
    new=method.force(old)
    assert old.stages[0] is not new.stages[0] and old.stages[1:] == new.stages[1:]
    assert all(a is b for a,b in zip(old.stages[1:],new.stages[1:],strict=True))
    assert new.vocab is old.vocab and new.populated is old.populated and new.cache is not old.cache
    assert new.longest_path_bytes == old.longest_path_bytes
    menu={f'[["{op}","{a}","{b}"]]'.encode() for op,a,b in product(g.OPS,atoms,atoms)}
    prefix={b"":(g.START,g.START)}
    for surface in sorted(menu):
        state=(g.START,g.START)
        for i, byte in enumerate(surface,1):
            state=(old.next_byte(state[0],byte),new.next_byte(state[1],byte))
            assert all(s is not None for s in state)
            prefix[surface[:i]]=state
        chars = [vocab.single[b] for b in surface] + [g.EOS]
        assert old.validate(chars)==new.validate(chars)==surface.decode()
        rest, tokens = surface,[]
        pieces={word:tid for tid,word in vocab.tokens.pieces.items()}
        while rest:
            end=max(j for j in range(1,len(rest)+1) if rest[:j] in pieces)
            tokens.append(pieces[rest[:end]])
            rest=rest[end:]
        assert old.validate(tokens+[g.EOS])==new.validate(tokens+[g.EOS])==surface.decode()
    ids = {word:tid for tid,word in vocab.tokens.pieces.items()}
    for raw,(s,t) in prefix.items():
        older, new_tokens = set(old.transitions(s)), set(new.transitions(t))
        removed=older-new_tokens
        removed_expected={ids[b"[]"]} if raw==b"" else {ids[b"]"]} if raw==b"[" else set()
        assert new_tokens<=older and removed==removed_expected
    chars=[vocab.single[b] for b in b"[]"]+[g.EOS]
    assert old.validate(chars)=="[]"
    for route in (chars,[ids[b"[]"],g.EOS]):
        try:
            new.validate(route)
        except ValueError:
            pass
        else:
            raise AssertionError("forced grammar accepted empty")
    if verify_cpu_mask:
        import torch
        logits=torch.zeros((2,128256))
        logits[:,ids[b"[]"]]=100.
        logits[:,ids[b"["]]=10.
        out=Restrict(torch,(old,new),1)(torch.tensor([[g.PAD],[g.PAD]]),logits)
        assert out.argmax(dim=1).tolist()==[ids[b"[]"],ids[b"["]]
        assert out[0,ids[b"[]"]].isfinite() and not out[1,ids[b"[]"]].isfinite()
    return {"generated_only":True,"nonempty_surfaces_same_under_single_and_merged_paths":len(menu),
            "nonempty_byte_prefixes_same_except_two_empty_branches":len(prefix),
            "complete_empty_array_rejected_in_two_tokenizations":True,
            "shared_downstream_trie_objects_token_vocabulary_and_cap":True,
            "generated_torch_logits_mask_checked":verify_cpu_mask,"passed":True}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer-file",type=Path,required=True)
    p.add_argument("--tokenizer-config",type=Path,required=True)
    p.add_argument("--verify-cpu-mask",action="store_true")
    args=p.parse_args()
    v=g.Vocabulary(args.tokenizer_file,args.tokenizer_config)
    print(source.canonical(fixture(v,args.verify_cpu_mask)).decode(),end="")
