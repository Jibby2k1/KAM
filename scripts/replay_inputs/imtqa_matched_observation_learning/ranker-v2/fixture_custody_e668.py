"""Generated full role packets exercising sealing and key-blind reader custody."""

import io
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import run_e668 as run
import numpy as np

from fixture_e668 import unit_vectors

LOCK={'repository':'generated-encoder','revision':'generated-only','dimension':384,'cpu_threads':4,
      'batch_size':16,'padded_widths':[32,64,128,256,512]}


def key(namespace,index):
    return f'{namespace*100000+index:064x}'


def generated_role(role):
    k,n,total,g=run.SOURCE_GEOMETRY[role]
    namespace=dict(fit=1,tune=2,assessment=3)[role]
    if role=='fit':
        refs=np.repeat(np.concatenate((np.arange(119),np.arange(5))),2)
        widths=np.full(119,40)
        widths[:76]+=1
    elif role=='tune':
        refs=np.repeat(np.arange(34),2)
        widths=np.full(34,34)
        widths[:19]+=1
    else:
        refs=np.concatenate((np.arange(74),np.arange(74),np.arange(4)))
        widths=np.full(74,44)
        # Two passages are added to nine banks with two occurrences apiece.
        widths[4:13]+=1
    assert len(refs)==n and len(widths)==k and sum(widths[i] for i in refs)==total
    banks=[{'bank':key(namespace,a),'passages':[f'passage: generated {namespace}-{a}-{min(b,width-2)}'
                                               for b in range(width)]} for a,width in enumerate(widths)]
    requests=[{'request':key(namespace+3,i),'bank':key(namespace,int(a)),
               'query':f'query: generated {namespace} request {i}'} for i,a in enumerate(refs)]
    payload={'banks':banks,'requests':requests}
    if role=='assessment':
        return payload,None
    gadgets=[]
    endpoints=[]
    for i in range(g):
        lane='row' if i<g//2 else 'column'
        gadgets.append({'requests':[2*i,2*i+1],'gold':[0,1],'row_rivals':[2,3],
                        'column_rivals':[3,2],'mixed_lane':lane})
        endpoints.extend([{'target':0,'row_rivals':[2,4],'column_rivals':[3,5]},
                          {'target':1,'row_rivals':[3,4],'column_rivals':[2,5]}])
    return payload,{'gadgets':gadgets,'endpoints':endpoints}


class FeatureStub:
    def __init__(self,assets,lock):
        self.assets={'generation-only':{'bytes':7,'sha256':'2'*64,'git_blob_sha1':'3'*40}}
        self.versions={'generated-stub':'1'}
        self.dim=lock['dimension']

    @staticmethod
    def canary():
        return {'fixed_shape_repeat_exact':True,'duplicate_token_row_exact':True,
                'distinct_generated_row_differs':True}

    @staticmethod
    def tokens(texts):
        return {s:tuple(s.encode('ascii')) for s in texts}

    def encode(self,rows):
        unique=sorted(set(rows))
        registry={}
        for seq in unique:
            seed=int.from_bytes(sha256(bytes(seq)).digest()[:8],'little')
            registry[seq]=tuple(unit_vectors(np.random.Generator(np.random.PCG64(seed)),1,self.dim)[0].tolist())
        return registry,{'32':sum(len(row)<=32 for row in unique),
                        **({'64':sum(len(row)>32 for row in unique)} if any(len(row)>32 for row in unique) else {})}


class SourceStub:
    def __init__(self):
        self.calls=[]

    def load_worker(self,path,receipt_sha256,*,role,source_stage_sha256,protocol_sha256):
        assert source_stage_sha256==run.SOURCE and protocol_sha256==run.PROTOCOL
        self.calls.append(role)
        packet,supervision=generated_role(role)
        expected=dict(zip(('banks','requests','candidate_occurrences','gadgets'),run.SOURCE_GEOMETRY[role],strict=True))
        status={'study':run.SOURCE_STUDY,'role':role,'authorization_sha256':'8'*64,
                'geometry':expected,'e665_stage_sha256':run.E665,'owner_key_in_worker':False,
                'held_truth_in_worker':False,
                'candidates':{'sha256':sha256(run.wire(packet)).hexdigest()}}
        return status,packet,supervision

    @staticmethod
    def supervision_edges(candidates,supervised):
        output={key:[] for key in run.rank.ARMS}
        for cell in supervised['gadgets']:
            for i in (0,1):
                observe=cell['requests'][i],cell['gold'][i]
                for arm,lane in zip(run.rank.ARMS,('row','column',cell['mixed_lane']),strict=True):
                    output[arm].append([*observe,cell[lane+'_rivals'][i]])
        return output


def fixture(root):
    source=SourceStub()
    e665=SimpleNamespace(FrozenE5=FeatureStub)
    fit=root/'fit'
    fit.mkdir(mode=0o700)
    data=SimpleNamespace(fit_worker=root/'abstract-fit',fit_role_receipt_sha256='1'*64,
                         tune_worker=root/'abstract-tune',tune_role_receipt_sha256='2'*64,
                         output=fit,assets=None,stage_sha256='5'*64)
    seal=run.fit_stage(data,source,e665,LOCK)
    assert source.calls==['fit','tune']
    opened=json.loads((fit/run.FIT_LOCK).read_bytes())
    assert opened['status']=='fit-tune-locked' and opened['held_owner_key_opened'] is False
    assert opened['tune_report']['selection_performed'] is False
    assert opened['fit_report']['admitted'] is True
    held=root/'assess'
    held.mkdir()
    propose=SimpleNamespace(fit_dir=fit,fit_lock_sha256='0'*64,stage_sha256=data.stage_sha256,
                            assessment_worker=root/'abstract-held',assessment_role_receipt_sha256='3'*64,
                            assets=None,output=held)
    try:
        run.assessment_stage(propose,source,e665,LOCK)
    except ValueError as exc:
        assert str(exc)=='e668-durable-exact-artifact-replay'
    else:
        raise AssertionError('changed fit lock entered held')
    assert source.calls==['fit','tune'] and not tuple(held.iterdir())
    propose.fit_lock_sha256=seal['sha256']
    result=run.assessment_stage(propose,source,e665,LOCK)
    assert source.calls==['fit','tune','assessment']
    receipt=json.loads((held/run.RANK_LOCK).read_bytes())
    assert receipt['compact']['bytes']<=run.MAX_SCORES and receipt['held_owner_key_opened'] is False
    assert result['sha256']==sha256((held/run.RANK_LOCK).read_bytes()).hexdigest()
    with np.load(io.BytesIO((held/run.SCORES).read_bytes()),allow_pickle=False) as packet:
        assert packet.files==['scores','ranked_ordinals','candidate_indptr','atom_ref']
        scores,refs=packet['scores'],packet['atom_ref']
        assert scores.shape==(4,6706) and len(refs)==6706
        assert run.rank.numeric_pin(scores[0])==receipt['feature_receipt']['base_sha256']
        matches=0
        for p,q in zip(packet['candidate_indptr'][:-1],packet['candidate_indptr'][1:],strict=True):
            assert refs[q-1]==refs[q-2]
            assert scores[:,q-2:q-1].tobytes()==scores[:,q-1:q].tobytes()
            matches+=1
    return {'only_generated_features_and_carriers':True,'actual_e5_loaded':False,'protected_data_reads':0,
            'bad_fit_pin_prevented_held_role_loader':True,'paired_fit_and_tune_feature_and_weight_locks':True,
            'held_ragged_requests':152,'held_full_candidate_occurrences':6706,'exact_per_bank_token_alias_replays':matches}


if __name__=='__main__':
    with TemporaryDirectory(prefix='e668-generated-custody-') as temporary:
        result=fixture(Path(temporary).resolve())
    print(json.dumps(result,sort_keys=True,separators=(',',':')))
