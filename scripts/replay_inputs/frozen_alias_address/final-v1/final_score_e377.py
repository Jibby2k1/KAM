"""Rank-only frozen scores, then exact inherited native-V readouts."""
import os
from time import monotonic

import numpy as np

from capture_e377 import capture
from development_e377 import private_array, wire_batch
from final_source_e377 import GLOSS, LITERAL
from probe_e377 import derangement, design, hard_positions, raw_dot
from source_e377 import BATCH, BITS, LAYOUT, WIDTH, require

RANKS = ("actual","stock_dot","query_only","key_mismatch","first_block","first_slot","recent_slot")
HYPER = ("actual","stock_dot","key_mismatch","first_block")
ANSWERS = ("native_stock","stock_ranked","learned_ranked","oracle","sham")
BLIND = "blind-scores.private.npz"
ORACLE = "oracle-native.private.npz"


def canonical_groups(count):
    require(count%12==0,"E377F_complete_fixed_source_component_groups")
    return (np.repeat(np.arange(12),count//12),np.tile(np.arange(count//12),12))


def float_bits(a,b):
    return a.dtype==b.dtype==np.float64 and a.shape==b.shape and np.array_equal(a.view(np.uint64),b.view(np.uint64))


def score(q,k,coefficients,query_only=False):
    feature=design(q,k,query_only)
    require(coefficients.dtype==np.float64 and coefficients.shape==(feature.shape[-1],)
            and np.isfinite(coefficients).all(),"E377F_wrong_frozen_probe_coefficient_size_or_dtype")
    return np.einsum("...jp,p->...j",feature,coefficients,optimize=False)


def fixed_slot(base,slot):
    return np.broadcast_to(np.eye(6,dtype=np.float64)[slot],(*base.shape[:-1],6)).copy()


def ranks_from_operands(layers,coefficients,groups):
    (q0,k0),(q,k)=layers
    mismatch=k[derangement(LITERAL,*groups)]
    scores={"actual":score(q,k,coefficients["actual"]),
            "stock_dot":raw_dot(q,k),
            "query_only":score(q,k,coefficients["query_only"],True),
            "key_mismatch":score(q,mismatch,coefficients["key_mismatch"]),
            "first_block":score(q0,k0,coefficients["first_block"]),
            "first_slot":fixed_slot(q,0),"recent_slot":fixed_slot(q,5)}
    require(tuple(scores)==RANKS,"E377F_rank_grid_changed")
    return scores,mismatch


def score_hybrids(layers,coefficients,mismatch):
    (q0,k0),(q,k)=layers
    # Preserve candidate slot, query side, physical bit view and complete context.
    actions={"actual":(q,k,lambda a,b:score(a,b,coefficients["actual"])),
             "stock_dot":(q,k,raw_dot),
             "key_mismatch":(q,mismatch,lambda a,b:score(a,b,coefficients["key_mismatch"])),
             "first_block":(q0,k0,lambda a,b:score(a,b,coefficients["first_block"]))}
    out={}
    for name,(a,b,call) in actions.items():
        out[f"hybrid/key/{name}"]=np.stack(
            [call(np.broadcast_to(a[:,:,j:j+1],a.shape),b) for j in (0,1)],axis=1)
        out[f"hybrid/query/{name}"]=np.stack(
            [call(a,np.broadcast_to(b[:,j:j+1],b.shape)) for j in (0,1)],axis=1)
    return out


def equivalence_ids(q,k):
    n=q[...,0].size
    keys=np.concatenate((q.reshape(n,8),k.reshape(n,48)),axis=-1)
    require(keys.dtype==np.float64,"E377F_bitwise_collision_input_dtype")
    packed=np.ascontiguousarray(keys).view(np.dtype((np.void,56*8))).reshape(n)
    _,index=np.unique(packed,return_inverse=True)
    return index.astype(np.int32).reshape(q.shape[:-1])


def run_mode(old,base,model,wire,device,positions=None):
    n=len(wire)
    require(wire.shape==(n,*LAYOUT,WIDTH) and n%4==0 and wire.dtype==np.uint8,
            "E377F_registered_full_width_no_partial_B64")
    require(positions is None or positions.shape==(n,*LAYOUT),"E377F_external_address_shape")
    observations=[]
    logits=[]
    for i in range(0,n,4):
        x=wire_batch(old,wire,i,device)
        hard = None if positions is None else old.tensor(
            np.ascontiguousarray(positions[i:i+4].reshape(BATCH)),device)
        result=capture(old,base,model,x,hard)
        require((hard is not None)==result.selected_native_v,"E377F_operator_selection_scope")
        logits.append(result.output.float().cpu().numpy().copy())
        observed=result.blind_operands()
        observations.append(observed)
    form=(n,*LAYOUT)
    layers=tuple(tuple(np.concatenate([r[i][j] for r in observations]).reshape(
        *form,*observations[0][i][j].shape[1:]) for j in (0,1)) for i in (0,1))
    output=np.concatenate(logits).astype(np.float64).reshape(*form,2)
    return layers,output


def prove_geometry(layers):
    (q0,k0),_=layers
    require(float_bits(q0[:,:,0],q0[:,:,1]) and float_bits(k0[:,:,0],k0[:,:,1]),
            "E377F_first_block_header_pair_not_exact_collision")
    require(all(float_bits(k[:,0],k[:,1]) for _,k in layers),
            "E377F_earlier_bit_keys_responded_to_future_query_order")


def compare_operands(a,b):
    require(all(float_bits(left,right) for LA,LB in zip(a,b,strict=True)
                for left,right in zip(LA,LB,strict=True)),
            "E377F_native_V_edit_changed_Q_or_K")


def write_npz(path,arrays):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as stream:
        np.savez(stream,**arrays)
        stream.flush()
        os.fsync(stream.fileno())


def read_npz(path,maximum_bytes):
    require(path.is_file() and not path.is_symlink() and path.stat().st_mode&0o077==0
            and 0<path.stat().st_size<=maximum_bytes,"E377F_private_score_size_or_custody")
    with np.load(path,allow_pickle=False) as zipped:
        require(len(zipped.files)==len(set(zipped.files)),"E377F_duplicate_array_keys")
        return {key:zipped[key] for key in zipped.files}


def load_blind(root,source,role):
    contract=source["roles"][role]
    wire=private_array(root/"reader"/f"{role}.npy",contract["reader_wire_sha256"])
    require(wire.dtype==np.uint8 and wire.shape==(contract["base_contexts"],*LAYOUT,WIDTH)
            and len(wire)//4==contract["B64"] and contract["rows"]==len(wire)*16,
            "E377F_blind_wire_canonical_shape")
    return wire


def run_blind(old,base,model,root,source,coefficients,device):
    """No scorer or external position paths are accepted by any scoring routine."""
    start=monotonic()
    literal=load_blind(root,source,LITERAL)
    scopes=canonical_groups(len(literal))
    layers,native=run_mode(old,base,model,literal,device)
    prove_geometry(layers)
    literal_scores,mismatch=ranks_from_operands(layers,coefficients,scopes)
    stock_hard=hard_positions(literal_scores["stock_dot"])
    learned_hard=hard_positions(literal_scores["actual"])
    blind_arrays={**{f"rank/{LITERAL}/{name}":score for name,score in literal_scores.items()},
                  **score_hybrids(layers,coefficients,mismatch),
                  **{f"collision/{i}":equivalence_ids(q,k) for i,(q,k) in enumerate(layers)},
                  "answers/native_stock":native}
    for name,hard in (("stock_ranked",stock_hard),("learned_ranked",learned_hard)):
        patched,out=run_mode(old,base,model,literal,device,hard)
        compare_operands(layers,patched)
        require(float_bits(native[hard<0],out[hard<0]),"E377F_native_abstention_not_raw_exact")
        blind_arrays[f"answers/{name}"]=out
    same=stock_hard==learned_hard
    require(float_bits(blind_arrays["answers/stock_ranked"][same],blind_arrays["answers/learned_ranked"][same]),
            "E377F_equal_predicted_address_differs_in_native_answer_path")
    # Check the literal input subset matching both fixed glossary carriers, before scores reveal.
    ref=tuple(k[scopes[1]<12] for _,k in layers)
    gloss_lanes={}
    for role in GLOSS:
        wire=load_blind(root,source,role)
        g,_=run_mode(old,base,model,wire,device)
        prove_geometry(g)
        agreement=[float_bits(want,k) for want,(_,k) in zip(ref,g,strict=True)]
        require(all(agreement),"E377F_glossary_edit_moved_earlier_native_keys")
        scores,_=ranks_from_operands(g,coefficients,canonical_groups(len(wire)))
        blind_arrays.update({f"rank/{role}/{name}":v for name,v in scores.items()})
        gloss_lanes[role]=agreement
    return blind_arrays,layers,{"blind_forwards":3*len(literal)//4+sum(source["roles"][r]["B64"] for r in GLOSS),
              "native_abstain_and_equal_selected_read_raw_exact":True,
              "first_block_header_collision_raw_exact":True,
              "future_query_key_causal_stop_raw_exact":True,
              "glossary_future_only_key_checks":gloss_lanes,
              "application_wall_seconds":monotonic()-start}


def run_oracles(old,base,model,root,source,device,blind,layers):
    """Called after the blind score seal is durable. No answer or scorer labels read."""
    start=monotonic()
    literal=load_blind(root,source,LITERAL)
    contract=source["roles"][LITERAL]["scorer_array_sha256"]
    target,sham=(private_array(root/"interventions"/f"{name}.npy",contract[name]) for name in ("target","sham"))
    require(target.shape==sham.shape==literal.shape[:-1] and target.dtype==sham.dtype==np.uint8
            and np.all(target!=sham) and np.isin(target,BITS).all() and np.isin(sham,BITS).all(),
            "E377F_external_oracle_and_sham_operand_geometry")
    outputs={}
    for name,pos in (("oracle",target),("sham",sham)):
        observed,result=run_mode(old,base,model,literal,device,pos)
        compare_operands(layers,observed)
        outputs[f"answers/{name}"]=result
    exact_cases={}
    for name,scores in (("stock_ranked",blind[f"rank/{LITERAL}/stock_dot"]),
                        ("learned_ranked",blind[f"rank/{LITERAL}/actual"])):
        predicted=hard_positions(scores)
        for lane,positions in (("oracle",target),("sham",sham)):
            equal=predicted==positions
            exact_cases[f"{name}/{lane}"]=int(equal.sum())
            require(float_bits(blind[f"answers/{name}"][equal],outputs[f"answers/{lane}"][equal]),
                    "E377F_same_external_and_learned_selected_value_not_raw_exact")
    return outputs,{"external_action_forwards":2*len(literal)//4,
                    "exact_same_selected_address_matches":exact_cases,
                    "all_same_selected_nativeV_output_raw_exact":True,
                    "oracle_actions_and_sham_preserve_blind_QK":True,
                    "answers_and_scorer_labels_opened":False,"application_wall_seconds":monotonic()-start}
