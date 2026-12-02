"""Generated source and geometry fixtures. Non-query NPZ members are deliberately unreadable."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import spectrum_e438 as geo


def write(path, data):
    return geo.write_new(path,data)


def encode_bundle(root, role, order, Q, *, duplicate=False):
    root.mkdir(mode=0o700)
    sizes=geo.ROLES[role]
    rows=geo.NATIVE_TEMPLATES
    tiny_tokens=np.asarray([[101,23032,1024,100+i,102] for i in order],np.int32)
    if duplicate:
        tiny_tokens[-1]=tiny_tokens[0]
    tok=root/"tokens.private.npz"
    # A load with allow_pickle=False would fail on every non-query payload.
    poisonous=np.asarray([object()],dtype=object)
    all_names={name:poisonous for name in geo.NUMERIC if not name.startswith("query_")}
    np.savez(tok,query_sequence_indptr=np.arange(rows+1,dtype=np.int64)*5,query_tokens=tiny_tokens.reshape(-1),
             query_reference=np.arange(sizes,dtype=np.int32)%rows,**all_names)
    tok.chmod(0o600)
    feature=root/"features.private.npz"
    np.savez(feature,query=Q[order],passage=poisonous)
    feature.chmod(0o600)
    PIN=sha256(tok.read_bytes()).hexdigest()
    FEATURE=sha256(feature.read_bytes()).hexdigest()
    SAFE="1"*64
    BLIND=("2" if role=="fit" else "3")*64
    head=dict(study="kam-contractnli-e430-centered-span-v1",role=role,questions=sizes,unique_query_tokens=rows,
              query_unique_token_total=rows*5,long_query_sequences=0,encoder_revision=geo.REVISION,tokenizer_sha256=geo.TOKENIZER,
              long_input_policy_sha256=geo.LONG,gold_or_model_scores_opened=False,no_truncation=True,
              source_safe_sha256=SAFE,blind_input_sha256=BLIND,tokens_sha256=PIN)
    token_receipt=write(root/"token-receipt.safe.json",geo.canonical(head))
    encoded=write(root/"encoding.safe.json",geo.canonical(dict(study="kam-finqa-frozen-e5-encoded-e419-v2",role=role,
           encoder_revision=geo.REVISION,input_token_sha256=PIN,features_sha256=FEATURE,dtype="FP32",dimension=384,
           source_receipt_sha256=token_receipt,native_ranked_or_any_labels_opened=False)))
    return dict(source_safe_sha256=SAFE,blind_input_sha256=BLIND,tokens_sha256=PIN,features_sha256=FEATURE,
                token_receipt_sha256=token_receipt,encoding_receipt_sha256=encoded)


def expect_stop(expected, call):
    try:
        call()
    except ValueError as err:
        assert str(err)==expected
    else:
        raise AssertionError(expected)


def main():
    rng=np.random.default_rng(438099)
    Q=np.eye(geo.NATIVE_TEMPLATES,geo.NATIVE_DIM,dtype=np.float32)
    eye=np.arange(geo.NATIVE_TEMPLATES)
    with TemporaryDirectory() as td:
        root=Path(td).resolve()
        roles={"fit":root/"fit","tuning":root/"tuning"}
        parent={role:encode_bundle(bundle,role,rng.permutation(eye),Q) for role,bundle in roles.items()}
        fit,tune,keys=geo.align(*(geo.source(role,bundle,parent) for role,bundle in roles.items()))
        assert np.array_equal(fit,tune) and len(keys)==17 and len(set(keys))==17
        runs,right=geo.compare_geometry(fit,tune)
        assert runs["status"]=="admitted" and np.array_equal(right,fit.T)
        assert runs["fit"]["minimum_own_centroid_vs_strongest_other"]==1
        assert runs["fit"]["numerical_rank"]==17 and runs["fit"]["retained_condition_number"]==1
        duplicate=root/"duplicate"
        dup_pins={"fit":encode_bundle(duplicate,"fit",eye,Q,duplicate=True)}
        expect_stop("duplicate_or_colliding_template_sequence",lambda:geo.source("fit",duplicate,dup_pins))
        feature=roles["tuning"]/"features.private.npz"
        with feature.open("ab") as stream:
            stream.write(b"x")
        expect_stop("sealed_input_bytes_changed",lambda:geo.source("tuning",roles["tuning"],parent))
    near=Q.copy()
    near[-1]=near[0]
    near[-1,16]=2e-11
    stop,_=geo.compare_geometry(near,near.copy())
    assert stop["status"]=="geometry-stop" and stop["fit"]["numerical_rank"]==16
    near[-1,16]=2e-8
    ill,_=geo.compare_geometry(near,near.copy())
    assert ill["status"]=="geometry-stop" and ill["fit"]["numerical_rank"]==17
    assert not ill["frozen_geometry_gates"]["fit_condition_within_cap"]
    dup=Q.copy()
    dup[-1]=dup[0]
    dupr,_=geo.inspect(dup)
    assert dupr["equal_embedding_row_pairs"]==1 and not dupr["strict_own_centroid_separable"]
    tune_shift=Q.copy()
    tune_shift[1,0]=2**-11
    shifted,_=geo.compare_geometry(Q,tune_shift)
    assert shifted["fit"]["numerical_rank"]==shifted["tuning"]["numerical_rank"]==17
    assert not shifted["frozen_geometry_gates"]["tune_amplification_within_cap"] and shifted["status"]=="geometry-stop"
    independent=rng.standard_normal((17,384))
    independent=(independent/np.linalg.norm(independent,axis=1,keepdims=True)).astype(np.float32)
    dense,p=geo.compare_geometry(independent,independent.copy())
    R=independent.astype(np.float64)
    alternate=R.T @ np.linalg.solve(R@R.T,np.eye(17))
    assert np.max(np.abs(p-alternate)) < 1e-12 and dense["status"]=="admitted"
    print(geo.canonical({"study":"kam-e438-generated-spectrum-fixture-v1","known_unit_rank_and_inverse":17,
           "exact_cross_role_token_reorder_preserved":True,"sealed_input_mutation_rejected":True,
           "poison_candidate_and_passage_archives_never_decoded":True,"duplicate_token_rejected":True,
           "duplicate_embedding_rows_reported":1,"below_tolerance_rank":16,"full_rank_condition_stop_rank":17,
           "full_rank_role_amplification_stop":True,"independent_QQt_solve_agrees":True,
           "native_inputs_opened":0}).decode(),end="")


if __name__=="__main__":
    main()
