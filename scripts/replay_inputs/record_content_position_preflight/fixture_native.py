"""Fixed local renderer and private projection fixtures using invented text only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from native_census import historical_query_hash,without_answers
from native_render import materialize
from source_geometry import terms
from source_identity import article_identity

HERE=Path(__file__).resolve().parent


def run(tokenizer):
    from tokenizers import Tokenizer, __version__

    spec=json.loads((HERE/'SOURCE_LOCK.json').read_bytes())
    assert sha256(tokenizer.read_bytes()).hexdigest()==spec['render']['tokenizer_sha256']
    t=Tokenizer.from_file(str(tokenizer))
    d=('The riverside market attracted traders from nearby hills. During a quiet autumn night, Lucía moved the silver vial before the chamber closed. '
       'Several of the local traders patiently counted empty bottles and kept moving along the street. Families conversed while the shop bell rang, '
       'and Lucía simply smiled once at the visitors. The baker quietly returned to a small kitchen down the road to finish recipes. '
       +'Most residents waited in line inside the stone market hall before buying bread and cheese. '*22+
       'Meanwhile, Rosa looked across the street and Tomas prepared a wooden box beside the vacant green table.')
    words=['Lucía','Lucía','Rosa','Tomas']
    starts=[d.index(words[0]),d.rindex(words[1]),d.index(words[2]),d.index(words[3])]
    e=[{'start':i,'end':i+len(w)-1} for i,w in zip(starts,words)]
    q={'idx':17,'query':'Before the chamber closed, @placeholder moved the silver vial.','answers':[{**e[0],'text':'Lucía'}]}
    a={'source':'fixture','idx':9,'passage':{'text':d,'entities':e},'qas':[q]}
    encoded=json.dumps(a,ensure_ascii=False).encode()
    assert article_identity(encoded)==(9,'fixture',1)
    assert without_answers(encoded,1)['qas']==[{**q,'answers':[]}]
    nested=b'{"source": "site", "passage":{"idx": 79,"text": "literal \\"answers\\": []"},"qas":[{"idx":1,"answers":[{"text":"contains ] and } markers"}]}],"idx":18}'
    assert article_identity(nested)==(18,'site',1)
    assert without_answers(nested,1)['qas'][0]['answers']==[]
    stage,item=materialize(a,q,t,spec['render'])
    assert stage=='admitted' and item['gold_exact']=='Lucía' and len(item['texts'])==6
    texts=item['texts']
    assert texts['noop/far']==texts['noop/near']
    lengths={len(t.encode(v,add_special_tokens=False).ids) for v in texts.values()}
    assert len(lengths)==1
    assert terms(item['cue']).count('lucía')==terms(item['matched_mention']).count('lucía')==1
    assert 'lucía' not in terms(item['carrier'])
    assert materialize(a,{**q,'query':'Lucía said @placeholder.'},t,spec['render'])[0]=='strict_native_answer_or_candidate'
    assert historical_query_hash('Decoy [Matched] # 5')==sha256(b'decoy matched 5').hexdigest()
    return {'passed':True,'fixed_original_tokenizer_sha256':spec['render']['tokenizer_sha256'],'tokenizer_runtime':__version__,
            'portable_uint_native_like_mechanical_happy_path':True,'six_exact_prompt_shapes_and_noop':True,
            'same_literal_entity_in_witness_and_sham':True,'answerless_structural_graph_projection':True,
            'false_nested_identity_and_answer_keys_ignored':True,'genuine_literal_leak_control_rejected':True,
            'generated_fixtures_only':True}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    x=run(a.tokenizer)
    with a.out.open('x') as f:
        json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
