"""Compare all generated real-tokenizer predicate pairs, including boundary mutations."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

from geometry_e264 import geometry
from geometry_precheck import equal_geometry


class Observed:
    def __init__(self, tokenizer):
        self.raw=tokenizer
        self.calls=0

    def encode(self, *args, **kwargs):
        self.calls += 1
        return self.raw.encode(*args, **kwargs)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', type=Path, required=True)
    args=p.parse_args()
    import tokenizers
    assert sha256(args.tokenizer.read_bytes()).hexdigest() == 'c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78'
    raw=tokenizers.Tokenizer.from_file(str(args.tokenizer))
    staged,precheck=Observed(raw),Observed(raw)
    origins=('Clouds form when air cools.', 'A bird can see moving objects.', 'Une matière s’écoule sans bruit.',
             '3.5 Newtons is a scaled value.')
    extras=('',' Birds.',' A nearby location has some weather.',' À l’aube.','\u2009','\n',' ...','\t',' ∆ units?',' 你好。')
    prompts=('Question: What might move?\nA. A cloud\nB. A hill\nC. A stone\nD. A roof\nAnswer:',
             'Question: Évaluez la situation.\nA. un\nB. deux\nC. trois\nD. quatre\nAnswer:')
    labels=tuple('ABCD')
    checks=matches=0
    for source,prompt in product(origins,prompts):
        ref=geometry(raw,source,prompt,labels)
        assert ref is not None
        for donor,append in product(origins,extras):
            fact=donor+append
            a=geometry(staged,fact,prompt,labels)==ref
            b=equal_geometry(precheck,fact,prompt,labels,ref)
            assert a==b
            checks+=1
            matches+=a
    class BrokenContinuation:
        def encode(self,text,add_special_tokens):
            if text.endswith(' B'):
                parsed=raw.encode(text,add_special_tokens=add_special_tokens)
                return SimpleNamespace(ids=parsed.ids[:-1]+[parsed.ids[-1]+1],offsets=parsed.offsets)
            return raw.encode(text,add_special_tokens=add_special_tokens)
    assert not equal_geometry(BrokenContinuation(),origins[0],prompts[0],labels,geometry(raw,origins[0],prompts[0],labels))
    print(json.dumps({'status':'generated_equivalence_only','cases':checks,'exact_matches':matches,
                      'original_encode_calls':staged.calls,'precheck_encode_calls':precheck.calls,
                      'changed_continuation_rejected':True,'native_inputs_opened':0},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
