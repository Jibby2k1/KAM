"""Full generated E433-to-E445 score replay, using the exact production scorer ABI."""
from importlib import import_module
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from geometry_e445 import WIDTHS, parity
from score_e445 import ROOT, digest, inherited, numeric_parent, seal


def reset_file(path, contents, encode, write):
    path.unlink(missing_ok=True)
    return write(path, encode(contents))


def exhaustive_reference(beta, active, qref, kref, offsets, templates, q_coords, k_coords):
    raw = []
    for i, (a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True)):
        p=templates[i]
        for key in kref[a:b]:
            coord=k_coords[key]
            dot=int(coord==q_coords[qref[i]])
            v=float(beta[p,coord]) if p<active else 0.
            raw.append(20.*(dot+v))
    return np.asarray(raw,dtype=np.float64)


def run(home, generated, previous, original, metrics):
    spec,_,_,meta=generated.make_source(home)
    bindings=generated.make_tokens(home,spec,meta)
    fit_pin,fit_npz,_,_,known,_,offs=bindings
    with np.load(home/'held.npz',allow_pickle=False) as old:
        numeric={k:old[k] for k in old.files}
    # Replace the generated deliberately unknown query with the last known training query.
    numeric['query_tokens'][numeric['query_tokens']==5017]=5016
    heldfile=home/'held.npz'
    heldfile.unlink()
    held_sha=generated.write_npz(heldfile,**numeric)
    tokenfile=home/'held-token.json'
    token=original.stable_json(tokenfile.read_bytes())
    token['tokens_sha256']=held_sha
    token_pin=reset_file(tokenfile,token,previous.encode,generated.write_new)
    _,encoded_row=previous.template_keys(heldfile.read_bytes(),token)
    assert set(encoded_row)<=set(known)
    bindings=(fit_pin,fit_npz,token_pin,held_sha,known,encoded_row,offs)
    initial=generated.make_seals(home,bindings,known)
    fitdir=home/'direct-fit'
    fitfile=fitdir/'selection.safe.json'
    fit=original.stable_json(fitfile.read_bytes())
    coefficients=[]
    for i,ck in enumerate(fit['checkpoints']):
        beta=np.zeros((17,384),dtype=np.float32)
        beta[:,:17]=np.diag(np.arange(17+i,i,-1,dtype=np.float32))
        coefficients.append(beta)
        path=fitdir/'checkpoints'/ck['filename']
        path.unlink()
        ck['sha256']=generated.write_npz(path,beta=beta)
    fit_sha=reset_file(fitfile,fit,previous.encode,generated.write_new)
    fits=(initial[0],fit_sha,initial[2])
    orig_pin,orig_npz,*_=generated.make_scores(home,spec,bindings,fits)
    parent_rank=home/'e433-rank.json'
    origdirect=home/'e433-rank.npz'
    rank_doc=original.stable_json(parent_rank.read_bytes())
    q_coords=(2,10,16)
    k_coords=(0,1,2,3,4,16)
    query,key=np.eye(384,dtype=np.float32)[list(q_coords)],np.eye(384,dtype=np.float32)[list(k_coords)]
    refs=numeric['query_reference'],numeric['candidate_reference']
    table_rows=[known.index(r) for r in encoded_row]
    prediction=np.stack([exhaustive_reference(b,17,*refs,offs,table_rows,q_coords,k_coords) for b in coefficients])
    independent_orders=np.array([[j for a,b in zip(offs[:-1],offs[1:],strict=True)
                                    for j in sorted(range(b-a),key=lambda j:(-s[a+j],j))] for s in prediction],dtype=np.int32)
    origdirect.unlink()
    rank_doc['ranking_sha256']=generated.write_npz(origdirect,scores=prediction,ranked_ordinals=independent_orders,
                                                  candidate_indptr=offs)
    rank_doc['unknown_distinct_token_templates']=0
    direct_pin=reset_file(parent_rank,rank_doc,previous.encode,generated.write_new)
    encdir=home/'cpu-encoding'
    encdir.mkdir(mode=0o700)
    encsha=generated.write_npz(encdir/'features.private.npz',query=query,passage=key)
    enc={'study':'kam-finqa-frozen-e5-encoded-e419-v2','role':'official-test','source_receipt_sha256':token_pin,
         'input_token_sha256':held_sha,'encoder_revision':original.E5_REVISION,'dimension':384,'dtype':'FP32',
         'cuda_device':None,'max_vram_bytes':None,'native_ranked_or_any_labels_opened':False,
         'canary':{'same_shape_repeat_exact':True,'duplicate_exact':True},
         'query':{'logical_sequences':3},'passage':{'logical_sequences':6},'features_sha256':encsha}
    encfile=encdir/'encoding.safe.json'
    encpin=reset_file(encfile,enc,previous.encode,generated.write_new)
    args=SimpleNamespace(role='test',stage_sha256=generated.BINDING,source_aggregate=home/'source.json',
        source_verifier=home/'verifier.json',e430_selection=home/'e430-selection.json',e430_rank_receipt=home/'e430-rank.json',
        e430_rank_data=home/'e430-rank.npz',e433_selection_dir=fitdir,e433_selection_sha256=fit_sha,
        e433_rank_receipt=parent_rank,e433_rank_sha256=direct_pin,e433_rank_data=origdirect,fit_token_receipt=home/'fit-token.json',
        fit_tokens=home/'fit.npz',held_token_receipt=tokenfile,held_tokens=heldfile,encoding=encdir,encoding_sha256=encpin)
    orig_read=original.read
    read_names=[]
    def track(path,*x,**kw):
        assert path.name not in {'owner-key.json','offsets.json'}
        read_names.append(path.name)
        return orig_read(path,*x,**kw)
    with patch.dict(original.SOURCE,{'test':spec}),patch.dict(previous.PARENT_SCORE,{'test':(orig_pin,orig_npz)}), \
         patch.object(previous,'PARENT_SELECTION',fits[0]),patch.object(original,'read',track):
        scores,ranks,offsets,header=numeric_parent(args,previous,original,metrics)
        assert header['role']=='official-test' and header['known_endpoints']==header['endpoints']==8
        assert header['no_gold_opened'] and len(read_names)>12
        assert header['portability']=={'max_abs_score_error':0.,'query_seed_total':40,'exact_full_rank_lists':40,
                                       'exact_top5_rank_lists':40,'portable_rank_gate_passed':True}
        for idx,r in enumerate(WIDTHS):
            expect=np.stack([exhaustive_reference(b,r,*refs,offs,table_rows,q_coords,k_coords) for b in coefficients])
            assert np.array_equal(expect,scores[idx])
        assert np.array_equal(ranks[0],independent_orders) and np.array_equal(offsets,offs)
        assert not parity(scores[0]+.003,prediction,offs,independent_orders,ranks[0])['portable_rank_gate_passed']
        artifact=home/'output'
        returned=seal(artifact,scores,ranks,offsets,header,previous.encode)
        receipt=(artifact/'rank.safe.json').read_bytes()
        assert returned==digest(receipt)
        assert stat.S_IMODE(artifact.stat().st_mode)==0o700
        assert all(stat.S_IMODE(x.stat().st_mode)==0o600 for x in artifact.iterdir())
        hdr=original.stable_json(receipt)
        assert hdr['score_data_sha256']==digest((artifact/'ranking.private.npz').read_bytes())
        with np.load(artifact/'ranking.private.npz',allow_pickle=False) as saved:
            assert set(saved.files)=={'scores','ranked_ordinals','candidate_indptr'}
            assert np.array_equal(saved['scores'],scores)
        enc['cuda_device']='Generated wrong device'
        args.encoding_sha256=reset_file(encfile,enc,previous.encode,generated.write_new)
        try:
            numeric_parent(args,previous,original,metrics)
        except ValueError as err:
            assert 'exact-cpu-e419' in str(err)
        else:
            raise AssertionError('non-CPU carrier was accepted')
    return {'generated_only':True,'rank17_16_8_4_direct_arithmetic_matched_independent_diagonal_reference':True,
            'known_exact_template_identity_and_reencoded_token_binding':True,'parent_rank_and_exact_seed_state_accepted':True,
            'no_gold_or_owner_offsets_opened':True,'raw_score_parity_and_portability_failure_detected':True,
            'owner_only_output_and_hashes_replayed':True,'non_cpu_feature_release_rejected':True,'passed':True}


def main():
    previous,original,metrics=inherited()
    sys.path.insert(0,str(ROOT/'e433-verified'))
    generated=import_module('fixture_supplement_e433')
    with TemporaryDirectory() as temp:
        result=run(Path(temp).resolve(),generated,previous,original,metrics)
    print(previous.encode(result).decode().strip())


if __name__=='__main__':
    main()
