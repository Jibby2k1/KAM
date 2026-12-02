"""Check exact input projection, candidate mirroring, and duplicate-witness rejection on generated text."""
from argparse import ArgumentParser
from pathlib import Path

from audit_geometry import CAPTURE, TOKENIZER, OUTCOMES, census, parse
from freeze_roster import exact, write


def body(after, extra=''):
    before=' '.join(['Later','each','old','flower','grew']*40+['.'])
    sent='Alex waited , Sam said , “ Yes . ”'+(' '+' '.join(['flowers']*after) if after else '')
    rows={'carrier':f'{before}\n{sent}\n{extra}'.strip().encode(),
          'quotes':b'QUOTE\tQ0\t1\t6\t1\t9\t\xe2\x80\x9c Yes . \xe2\x80\x9d\nATTRIB\tQ0\tdirect-speaker\n',
          'coreference':b'MENTION\tT0\t1\t0\t1\t0\tAlex\tPER\tPROP\nMENTION\tT1\t1\t3\t1\t3\tSam\tPER\tPROP\n'
                        b'COREF\tT0\tseparate-person\nCOREF\tT1\tdirect-speaker\n'}
    return rows


def check(tok):
    hit=None
    for n in range(32):
        carrier,quote,mentions,native=parse(body(n))
        counts,hit,_=census(tok,carrier,quote,mentions)
        if hit:
            break
    assert hit and counts[OUTCOMES[-1]]==native['quotes']==1
    _,(first,mirrored),_=hit
    assert first['candidates']==mirrored['candidates'][::-1] and (first['answer_slot'],mirrored['answer_slot'])==(0,1)
    assert first['target']==mirrored['target'] and first['true_keys']==mirrored['true_keys'] and first['sham_keys']==mirrored['sham_keys']
    assert len(first['true_keys'])==len(first['sham_keys']) and not set(first['true_keys'])&set(first['sham_keys'])
    for mode in (first,mirrored):
        v=mode['carrier']
        ids=tok.encode(v,add_special_tokens=False).ids
        assert len(ids)+1==mode['physical_tokens_with_choice'] and 128<=len(ids)+1<=512
        for kind,target in (('true','Sam'),('sham','Alex')):
            payload=tok.decode([ids[k] for k in mode[kind+'_keys']],skip_special_tokens=False)
            assert payload.strip()==target
    contaminated=body(n)
    contaminated['carrier']=contaminated['carrier'].replace(b'Alex waited , Sam said',b'AleX waited , Sam said',1)
    try:
        parse(contaminated)
    except ValueError:
        pass
    else:
        raise AssertionError('Changed literal span admitted')
    changed=body(n)
    line=changed['carrier'].rsplit(b'\n',1)[-1]
    j=len(line.split())
    changed['carrier']+=b' Sam'
    changed['coreference']+=f'MENTION\tT2\t1\t{j}\t1\t{j}\tSam\tPER\tPROP\nCOREF\tT2\tdirect-speaker\n'.encode()
    carrier,quote,mentions,_=parse(changed)
    rows,group,_=census(tok,carrier,quote,mentions)
    assert group is None and rows[OUTCOMES[-1]]==0
    return {'fixture_positive_same_position_paired_keys':True,'fixture_independent_token_payload_identity':True,
            'fixture_wrong_literal_alignment_rejected':True,'fixture_duplicate_named_witness_rejected':True,
            'source_payload_read':False,'registered_source_capture_sha256_for_reference_only':CAPTURE}


if __name__=='__main__':
    from tokenizers import Tokenizer
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tokenizer',type=Path,required=True)
    args=parser.parse_args()
    exact(args.tokenizer,TOKENIZER)
    print(write(args.output,check(Tokenizer.from_file(str(args.tokenizer)))))
