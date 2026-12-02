"""Frozen E430 query spectrum and exact-lift diagnostic, without labels or passage arrays."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import stat

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = "kam-contractnli-query-geometry-e438-v1"
PARENT = "c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247"
PARENT_PROTOCOL = "a3f95b69267c009c918509b4844df0cff5b52d147de64aa4dd3d4e99fe0a47b9"
PARENT_STAGE = "5f9222b6fc1d9b78e104a9a6bef89e82ba24663247e6d4f945b84822f72284f7"
PROTOCOL = "e9e15a86317e7b92080cfbfee99cc3b3ca14293a14fc6f8ef88e03387daaaada"
REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
LONG = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
ROLES = {"fit":2814, "tuning":716}
BUNDLE = {"token-receipt.safe.json","encoding.safe.json","tokens.private.npz","features.private.npz"}
NUMERIC = {"query_sequence_indptr", "query_tokens", "query_reference", "candidate_sequence_indptr",
           "candidate_tokens", "candidate_reference", "candidate_kind", "candidate_indptr"}
NATIVE_TEMPLATES = 17
NATIVE_DIM = 384
REL = 1e-10
COND_CAP = 1e5
FIT_INV64 = 2e-10
FIT_INV32 = 2e-5
TUNE_DELTA_GAIN = 1e-4
GENERATED_SCORE_TOL = 3e-10


def require(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n").encode()


def pin(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


@contextmanager
def checked_file(path, expected, cap, *, private=False):
    require(pin(expected), "sealed_input_pin_required")
    mode=os.O_RDONLY | getattr(os,"O_NOFOLLOW",0)
    with os.fdopen(os.open(path,mode),"rb") as stream:
        status=os.fstat(stream.fileno())
        require(stat.S_ISREG(status.st_mode) and status.st_size<=cap,"input_type_or_byte_bound")
        require(not private or (status.st_uid==os.geteuid() and stat.S_IMODE(status.st_mode)==0o600),
                "native_numeric_owner_only")
        require(file_digest(stream,"sha256").hexdigest()==expected,"sealed_input_bytes_changed")
        stream.seek(0)
        yield stream


def safe_json(path, check):
    def no_duplicate(pairs):
        d={}
        for k,v in pairs:
            require(k not in d,"duplicate_safe_JSON_field")
            d[k]=v
        return d
    with checked_file(path,check,2*1024**2) as f:
        return json.loads(f.read(),object_pairs_hook=no_duplicate)


def require_bundle(path):
    p=path.stat(follow_symlinks=False)
    require(stat.S_ISDIR(p.st_mode) and stat.S_IMODE(p.st_mode)==0o700 and p.st_uid==os.geteuid()
            and path.resolve()==path and {i.name for i in path.iterdir()}==BUNDLE,"original_e430_owner_bundle")


def role_template_index(arr, n, count, size):
    # Deliberately request only query members from the frozen archive.
    indptr, flat, refs=(arr[n] for n in ("query_sequence_indptr","query_tokens","query_reference"))
    require(indptr.dtype==np.int64 and refs.dtype==flat.dtype==np.int32 and indptr.shape==(count+1,)
            and flat.shape==(size,) and refs.shape==(n,) and indptr[0]==0 and indptr[-1]==size
            and ((4<=np.diff(indptr)) & (np.diff(indptr)<=8192)).all()
            and ((0<flat) & (flat<30522)).all() and (flat[indptr[:-1]]==101).all()
            and (flat[indptr[1:]-1]==102).all() and np.array_equal(np.unique(refs),np.arange(count)),
            "exact_query_token_geometry")
    content=[flat[a:b].astype("<i4",copy=False).tobytes() for a,b in zip(indptr[:-1],indptr[1:],strict=True)]
    tokens={sha256(data).hexdigest():(i,data) for i,data in enumerate(content)}
    require(len(tokens)==count and len(set(content))==count,"duplicate_or_colliding_template_sequence")
    return tokens


def authenticate_parent(selection):
    parent=safe_json(selection,PARENT)
    require(parent["study"]=="kam-contractnli-frozen-ranker-e430-v1" and parent["stage_sha256"]==PARENT_STAGE
            and parent["protocol_sha256"]==PARENT_PROTOCOL and parent["native_development_or_test_opened"] is False,
            "e430_exact_fit_only_ancestor")
    return parent


def source(role, bundle, parent):
    require(role in ROLES,"fit_or_tuning_only")
    require_bundle(bundle)
    p=parent[role]
    token=safe_json(bundle/"token-receipt.safe.json",p["token_receipt_sha256"])
    enc=safe_json(bundle/"encoding.safe.json",p["encoding_receipt_sha256"])
    require(token["study"]=="kam-contractnli-e430-centered-span-v1" and token["role"]==enc["role"]==role
            and token["questions"]==ROLES[role] and token["unique_query_tokens"]==NATIVE_TEMPLATES
            and token["encoder_revision"]==enc["encoder_revision"]==REVISION
            and token["tokenizer_sha256"]==TOKENIZER and token["long_input_policy_sha256"]==LONG
            and token["gold_or_model_scores_opened"] is False and token["no_truncation"] is True
            and token["source_safe_sha256"]==p["source_safe_sha256"]
            and token["blind_input_sha256"]==p["blind_input_sha256"]
            and token["tokens_sha256"]==enc["input_token_sha256"]==p["tokens_sha256"]
            and enc["study"]=="kam-finqa-frozen-e5-encoded-e419-v2"
            and enc["features_sha256"]==p["features_sha256"] and enc["dtype"]=="FP32"
            and enc["dimension"]==NATIVE_DIM and enc["source_receipt_sha256"]==p["token_receipt_sha256"]
            and enc["native_ranked_or_any_labels_opened"] is False,"e430_query_only_role_bindings")
    cap=256*1024**2
    with checked_file(bundle/"tokens.private.npz",p["tokens_sha256"],cap,private=True) as f:
        with np.load(f,allow_pickle=False) as a:
            require(len(a.files)==len(NUMERIC) and set(a.files)==NUMERIC,"exact_parent_token_member_roster")
            by_key=role_template_index(a,ROLES[role],NATIVE_TEMPLATES,token["query_unique_token_total"])
    with checked_file(bundle/"features.private.npz",p["features_sha256"],cap,private=True) as f:
        with np.load(f,allow_pickle=False) as a:
            require(len(a.files)==2 and set(a.files)=={"query","passage"},"exact_parent_feature_member_roster")
            Q=a["query"]
    check_query_matrix(Q,NATIVE_TEMPLATES,NATIVE_DIM)
    return Q,by_key


def check_query_matrix(Q,rows,dim):
    require(Q.dtype==np.float32 and Q.shape==(rows,dim) and 1<rows<=dim and np.isfinite(Q).all()
            and np.max(np.abs(np.linalg.norm(Q.astype(np.float64),axis=1)-1))<2e-6,
            "unit_frozen_FP32_query_geometry")


def align(fit,tuning):
    f,fi=fit
    t,ti=tuning
    require(set(fi)==set(ti) and len(fi)==len(f)==len(t),"fit_tune_exact_template_roster")
    keys=tuple(sorted(fi))
    require(all(fi[k][1]==ti[k][1] for k in keys),"fit_tune_exact_template_bytes")
    return f[[fi[k][0] for k in keys]],t[[ti[k][0] for k in keys]],keys


def spectral(A):
    return float(np.linalg.norm(A,ord=2))


def inspect(Q):
    T,D=Q.shape
    check_query_matrix(Q,T,D)
    q=Q.astype(np.float64)
    U,s,Vh=np.linalg.svd(q,full_matrices=False)
    threshold=REL*s[0]
    nr=int(np.count_nonzero(s>threshold))
    plus=(Vh[:nr].T/s[:nr])@U[:,:nr].T
    gram=q@q.T
    eigen=np.linalg.eigvalsh(gram)[::-1]
    gram_max=float(np.max(np.abs(eigen-s*s)))
    gram_tol=float(128*np.finfo(np.float64).eps*T*s[0]*s[0])
    un=q/np.linalg.norm(q,axis=1,keepdims=True)
    cosine=un@un.T
    off=~np.eye(T,dtype=bool)
    maxima=np.max(np.where(off,cosine,-np.inf),axis=1)
    ii,jj=np.triu_indices(T,k=1)
    distances=np.linalg.norm(q[ii]-q[jj],axis=1)
    duplicate=int(np.count_nonzero(distances==0))
    plus32=plus.astype(np.float32)
    P=q@plus
    P32=(Q@plus32).astype(np.float64)
    I=np.eye(T)
    self_margin=float(np.min(np.diag(cosine)-maxima))
    report={"numerical_rank":nr,"svd_relative_threshold":REL,"svd_absolute_threshold":float(threshold),
            "singular_values_descending":s.tolist(),"smallest_relative_singular_value":float(s[-1]/s[0]),
            "retained_condition_number":float(s[0]/s[nr-1]),
            "pseudoinverse_spectral_gain":float(1/s[nr-1]),
            "gram_eigenvalues_descending":eigen.tolist(),"gram_max_abs_eig_svd_sq_difference":gram_max,
            "gram_scale_tolerance":gram_tol,"gram_numerical_psd_agreement":
                bool(eigen[-1]>=-gram_tol and gram_max<=gram_tol),
            "distinct_embedding_rows_bitwise":len({a.tobytes() for a in Q}),"equal_embedding_row_pairs":duplicate,
            "minimum_embedding_pair_l2":float(np.min(distances)),
            "maximum_abs_nonself_cosine":float(np.max(np.abs(cosine[off]))),
            "minimum_own_centroid_vs_strongest_other":self_margin,"strict_own_centroid_separable":self_margin>0,
            "right_inverse_identity_error_fp64_op":spectral(P-I),"right_inverse_identity_error_fp32_op":spectral(P32-I),
            "projector_idempotence_error_fp64_op":spectral(P@P-P)}
    return report,plus


def compare_geometry(fit, tuning):
    report,plus=inspect(fit)
    tuned,_=inspect(tuning)
    q=fit.astype(np.float64)
    t=tuning.astype(np.float64)
    shift=t-q
    gain=shift@plus
    delta=spectral(shift)
    lower=report["singular_values_descending"][-1]-delta
    rng=np.random.default_rng(438013)
    beta=rng.standard_normal(q.shape)
    beta/=np.linalg.norm(beta)
    k=rng.standard_normal((33,q.shape[1]))
    k/=np.linalg.norm(k,axis=1,keepdims=True)
    W=plus@beta
    direct=20*(q@k.T+beta@k.T)
    lifted=20*(q@k.T+(q@W)@k.T)
    moved=20*(t@k.T+(t@W)@k.T)
    tune_direct=20*(t@k.T+beta@k.T)
    projected=(q@plus-np.eye(len(q)))@beta
    source_drift=shift@W
    lift_error=float(np.max(np.abs(lifted-direct)))
    drift_formula_error=float(np.max(np.abs((moved-tune_direct)-20*(projected+source_drift)@k.T)))
    need_lift=report["numerical_rank"]==len(q)
    gates={"full_rank_both_roles":need_lift and tuned["numerical_rank"]==len(q),
           "both_gram_psd_agree":report["gram_numerical_psd_agreement"] and tuned["gram_numerical_psd_agreement"],
           "fit_condition_within_cap":report["retained_condition_number"]<=COND_CAP,
           "fit_inverse_fp64":report["right_inverse_identity_error_fp64_op"]<=FIT_INV64,
           "fit_inverse_fp32":report["right_inverse_identity_error_fp32_op"]<=FIT_INV32,
           "weyl_margin_under_role_displacement":lower>report["svd_absolute_threshold"],
           "tune_amplification_within_cap":spectral(gain)<=TUNE_DELTA_GAIN,
           "generated_canonical_score_lift":lift_error<=GENERATED_SCORE_TOL,
           "generated_role_shift_decomposes":drift_formula_error<=GENERATED_SCORE_TOL}
    metrics={"fit":report,"tuning":tuned,"frozen_geometry_gates":gates,
             "status":"admitted" if all(gates.values()) else "geometry-stop",
             "matched_token_roles":{"unique_template_identities":len(q),
                 "same_feature_rows_bitwise":int(np.count_nonzero(np.all(fit.view(np.uint32)==tuning.view(np.uint32),axis=1))),
                 "changed_feature_coordinates_bitwise":int(np.count_nonzero(fit.view(np.uint32)!=tuning.view(np.uint32))),
                 "feature_shift_max_row_l2":float(np.max(np.linalg.norm(shift,axis=1))),
                 "feature_shift_op":delta,"weyl_smallest_singular_lower_bound":lower,
                 "tune_feature_shift_pinv_op":spectral(gain)},
             "generated_lift_identity":{"generated_keys":len(k),"beta_frobenius_norm":float(np.linalg.norm(beta)),
                 "canonical_lift_max_abs_score_delta":lift_error,"tune_shift_formula_max_abs_score_error":drift_formula_error,
                 "tune_native_role_max_abs_score_delta":float(np.max(np.abs(moved-tune_direct)))},
             "numeric_limits":{"condition":COND_CAP,"fit_inverse_fp64_op":FIT_INV64,
                 "fit_inverse_fp32_op":FIT_INV32,"tune_delta_gain_op":TUNE_DELTA_GAIN,
                 "generated_raw_score_tolerance":GENERATED_SCORE_TOL}}
    return metrics,plus


def write_new(path,raw):
    with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"wb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def main(args):
    for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(var)=="1","explicit_single_CPU_thread_environment")
    require(not args.output.exists(),"fresh_output_directory")
    with checked_file(ROOT/"PROSPECTIVE_E438.md",PROTOCOL,2**18):
        pass
    parent=authenticate_parent(args.parent_selection)
    fit,tuning,keys=align(source("fit",args.fit_bundle,parent),source("tuning",args.tuning_bundle,parent))
    result,plus=compare_geometry(fit,tuning)
    args.output.mkdir(mode=0o700)
    lift_pin=None
    if args.owner_retain_lift and result["status"]=="admitted":
        from io import BytesIO
        b=BytesIO()
        np.savez(b,template_keys=np.asarray(keys,dtype="S64"),q_fit=fit.astype("<f4"),
                 q_tune=tuning.astype("<f4"),q_right_inverse=plus.astype("<f8"))
        lift_pin=write_new(args.output/"lift.owner-private.npz",b.getvalue())
    result.update(study=STUDY,protocol_sha256=PROTOCOL,parent_e430_selection_sha256=PARENT,
                  source_bindings={r:{k:parent[r][k] for k in ("token_receipt_sha256","encoding_receipt_sha256",
                      "tokens_sha256","features_sha256","source_safe_sha256")} for r in ROLES},
                  runtime={"arch":platform.machine(),"python":platform.python_version(),"numpy":np.__version__,
                           "requested_cpu_threads":1,"device":"cpu"},
                  candidate_or_support_members_decoded=0,official_held_paths_accepted=0,
                  owner_lift_sha256=lift_pin)
    print(write_new(args.output/"geometry.safe.json",canonical(result)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for key in ("parent-selection","fit-bundle","tuning-bundle","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--owner-retain-lift",action="store_true")
    main(cli.parse_args())
