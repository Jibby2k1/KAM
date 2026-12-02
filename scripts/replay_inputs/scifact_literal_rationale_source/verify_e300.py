"""Independent arithmetic, graph and exact aligned-token checks for E300."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from audit_e300 import TOKENIZER, canon, digest, line_ok, native, source_signatures
from fixture_e300 import independent_groups


def count_geometry(docs, development, tokenize, clean):
    counters={key:Counter() for key in ('all','clean')}

    def render(row, article, omitted=None, edit=None):
        spans={}
        prompt='Claim: '+row['claim']+'\nTitle: '+article['title']
        for i,sentence in enumerate(article['abstract']):
            if omitted==i:
                continue
            prompt+=f'\nSentence {i+1}: '
            begin=len(prompt)
            prompt+=edit[1] if edit is not None and edit[0]==i else sentence
            spans[i]=(begin,len(prompt))
        prompt+='\nVerdict:'
        got=tokenize(prompt)
        ids=got.ids
        offsets=got.offsets
        ranges={}
        for i,(a,b) in spans.items():
            inside=lambda off: set(range(*off))&set(range(a,b))
            matching=[j for j,off in enumerate(offsets) if inside(off)]
            if not matching or max(matching)-min(matching)+1!=len(matching):
                continue
            touching_prefix=prompt[offsets[matching[0]][0]:a]
            touching_suffix=prompt[b:offsets[matching[-1]][1]]
            if touching_prefix in ('',' ') and touching_suffix in ('','\n'):
                ranges[i]=(min(matching),max(matching)+1)
        return ids,ranges

    def exact(base,new,j):
        old_ids,old_span=base
        new_ids,new_span=new
        if old_span!=new_span or len(old_ids)!=len(new_ids) or j not in old_span:
            return False
        changed={n for n,(a,b) in enumerate(zip(old_ids,new_ids,strict=True)) if a!=b}
        return changed and changed<=set(range(*old_span[j]))

    def spanlen(ranges,j):
        a,b=ranges[j]
        return b-a

    for k,row in enumerate(development):
        for doc_id,rationales in row['evidence'].items():
            if len(rationales)!=1 or len(rationales[0]['sentences'])>2:
                continue
            article=docs[int(doc_id)]
            abstract=article['abstract']
            if not all(line_ok(text) for text in [row['claim'],article['title'],*abstract]):
                continue
            proof=rationales[0]['sentences']
            normalized=[canon(x) for x in abstract]
            controls={j for j,value in enumerate(normalized) if j not in proof and value not in {normalized[i] for i in proof}}
            reference,spans=render(row,article)
            matches={(i,j) for i,j in product(proof,controls) if i in spans and j in spans and spanlen(spans,i)==spanlen(spans,j)}
            nearby={(i,j) for i,j in matches if abs(i-j)<=2}
            exact_triples=set()
            for (i,j),donor in product(nearby,controls):
                if j==donor or normalized.count(normalized[donor])!=1:
                    continue
                original=render(row,article,donor)
                if i not in original[1] or j not in original[1] or spanlen(original[1],i)!=spanlen(original[1],j):
                    continue
                variants=[render(row,article,donor,(slot,abstract[donor])) for slot in (i,j)]
                if all(exact(original,new,slot) for new,slot in zip(variants,(i,j),strict=True)):
                    exact_triples.add((i,j,donor))
            for group in ('all','clean') if k in clean else ('all',):
                counters[group]['pair_common_width']+=bool(matches)
                counters[group]['pair_ordinal_gap_le_2']+=bool(nearby)
                counters[group]['matched_literal_replacement']+=bool(exact_triples)
                counters[group]['pair_orders']+=len(matches)
                counters[group]['triples']+=len(exact_triples)
    return counters


def main():
    parser=ArgumentParser(description=__doc__)
    for arg in ('archive','tokenizer','aggregate'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    assert digest(args.tokenizer.read_bytes())==TOKENIZER
    import tokenizers
    assert tokenizers.__version__=='0.22.2'
    t=tokenizers.Tokenizer.from_file(str(args.tokenizer))

    @lru_cache(maxsize=8192)
    def tokenize(text):
        return t.encode(text,add_special_tokens=False)

    docs,train,dev=native(args.archive)
    signature=[source_signatures(row,docs) for row in train+dev]
    agg=json.loads(args.aggregate.read_text())
    n=len(train)
    for i,name in enumerate(('doc_and_exact_claim','include_long_exact_sentence')):
        independent=independent_groups([basic|extended if i else basic for basic,extended in signature])
        dev_groups=[g for g in independent if max(g)>=n]
        only_dev=[g for g in dev_groups if min(g)>=n]
        stats=agg['claim_denominator'][name]
        assert len(dev_groups)==stats['all_development']['source_components']
        assert len(only_dev)==stats['train_clean']['source_components']
        assert sum(map(len,only_dev))==stats['train_clean']['claims']
        if i==0:
            clean={index-n for component in only_dev for index in component}
    geometry=count_geometry(docs,dev,tokenize,clean)
    base=agg['panels']['doc_and_exact_claim']
    names=('pair_common_width','pair_ordinal_gap_le_2','matched_literal_replacement')
    for which,panel in [('all','all_development'),('clean','train_clean')]:
        for name in names:
            assert geometry[which][name]==base[panel][name]['claim_document_pairs']
    assert geometry['all']['pair_orders']==agg['geometry_inputs']['common_width_target_sham_choices']
    assert geometry['all']['triples']==agg['geometry_inputs']['strict_matched_donor_assignment_choices']
    print(json.dumps({'status':'verified','count_checks':14,'uses_native_records_only_in_local_custody':True},sort_keys=True))


if __name__=='__main__':
    main()
