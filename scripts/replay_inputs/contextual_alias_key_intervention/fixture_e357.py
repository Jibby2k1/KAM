"""Generated local checks for E357 exact operand and directional score reduction."""

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from causal_e357 import (
    BATCH,DIM,HEADS,MODES,SCALE,WIDTH,Layout,_fresh_label_arrays,batch_metrics,
    candidate_for,exact,geometry_check,scores,take_compact,
)


def fixture():
    a=torch.ones((BATCH,8//2),dtype=torch.bool)
    a[:,1]=torch.arange(BATCH)%8 < 4
    a[:,2:]=False
    vec=lambda x:torch.tensor(x,dtype=torch.long).expand(BATCH,-1).clone()
    layout=Layout(vec([3,10,19,26,33,40]),vec([10,33]),vec([19,40]),a)
    layout.validate()
    q=torch.zeros((BATCH,HEADS,WIDTH,DIM),dtype=torch.float32)
    q[:,:,-1,0]=1.
    key=torch.zeros_like(q)
    key[:,0,10,0]=2.
    key[:,0,33,0]=-2.
    key[:,1,10,0]=-2.
    key[:,1,33,0]=2.
    val=torch.zeros_like(q)
    val[:,0,10,0]=2.
    val[:,0,33,0]=-2.
    val[:,1,10,0]=-2.
    val[:,1,33,0]=2.
    return layout,q,key,val


class GeneratedCausal(unittest.TestCase):
    def test_scope_actual_sdpa_positive_and_identity(self):
        lay,q,k,v=fixture()
        native=take_compact(q,k,SCALE,lay)
        donor=take_compact(q,-k,SCALE,lay)
        heads=lay.active.nonzero(as_tuple=True)
        nq,nk,nv=candidate_for(q,k,v,lay,"requested_key_only",donor)
        self.assertIs(nq,q)
        self.assertIs(nv,v)
        self.assertTrue(exact(nk[heads[0],heads[1],0],k[heads[0],heads[1],0]))
        self.assertTrue(exact(nk[:,2:],k[:,2:]))
        for x in (10,33):
            self.assertTrue(exact(nk[heads[0],heads[1],x],-k[heads[0],heads[1],x]))
        before=F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=SCALE)
        after=F.scaled_dot_product_attention(nq,nk,nv,is_causal=True,scale=SCALE)
        self.assertTrue(bool((before[heads[0],heads[1],-1,0]>0).all()))
        self.assertTrue(bool((after[heads[0],heads[1],-1,0]<0).all()))
        Q,K,V=candidate_for(q,k,v,lay,"identity",native)
        self.assertTrue(exact(F.scaled_dot_product_attention(Q,K,V,is_causal=True,scale=SCALE),before))
        Q,K,V=candidate_for(q,k,v,lay,"nonrequested_key_only",donor)
        self.assertTrue(exact(F.scaled_dot_product_attention(Q,K,V,is_causal=True,scale=SCALE),before))
        changed=take_compact(*candidate_for(q,k,v,lay,"query_only",donor)[:2],SCALE,lay)
        edited=take_compact(nq,nk,SCALE,lay)
        self.assertTrue(geometry_check(native,donor,(changed,edited),lay))

    def test_expected_source_signs_and_full_typed_gate(self):
        lay,q,k,v=fixture()
        a=take_compact(q,k,SCALE,lay)
        b=take_compact(q,-k,SCALE,lay)
        y=np.tile([1,0,0,1,0,0,1,1],BATCH//8)
        yswap=np.tile([1,0,0,1,0,1,0,1],BATCH//8)
        logits=lambda g:torch.stack((torch.from_numpy(1-2*g),torch.from_numpy(2*g-1)),1).float()
        outcomes={name:((logits(y),a),(logits(yswap),b)) for name in MODES}
        outcomes["requested_key_only"]=((logits(yswap),b),(logits(y),a))
        flags=np.array([True,False]*4)
        metrics=batch_metrics(outcomes,lay,y,yswap,flags)
        np.testing.assert_array_equal(metrics["source/aligned"],np.ones(8))
        np.testing.assert_array_equal(metrics["source/inverted"],np.zeros(8))
        np.testing.assert_array_equal(metrics["source/shuffled"],1-flags)
        self.assertTrue(metrics["requested_key_only/donor_rank_both"].all())
        self.assertTrue(metrics["requested_key_only/donor_six_slot_top1_both"].all())
        self.assertTrue(metrics["requested_key_only/first_alias_strict_all_both_directions"].all())
        self.assertFalse(metrics["nonrequested_key_only/first_alias_strict_all_both_directions"].any())
        self.assertTrue(metrics["nonrequested_key_only/first_equal_strict_all_both_directions"].all())
        self.assertTrue(metrics["native_stock/equality_strict_all_both_directions"].all())
        self.assertTrue(metrics["native_stock/first_alias_strict_all_both_directions"].all())
        broken=yswap.copy()
        broken[4]=1-broken[4]
        with self.assertRaisesRegex(ValueError,"typed_unequal"):
            _fresh_label_arrays(y,broken)

    def test_overlap_fails_before_any_operator_override(self):
        lay,q,k,_=fixture()
        bad=Layout(lay.bits,lay.requested,lay.requested,lay.active)
        with self.assertRaisesRegex(ValueError,"coordinates_invalid"):
            bad.validate()
        empty=q.clone()
        empty.zero_()
        candidate=take_compact(empty,k,SCALE,lay)
        adjusted,tops=scores(candidate,lay)
        self.assertTrue(np.all(adjusted==0.))
        self.assertFalse(any(np.any(s) for s in tops))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
