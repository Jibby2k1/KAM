"""Generated PIQA metric, exact tie and grouped bootstrap checks."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from math import log
from unittest import TestCase, main

import numpy as np

from common_e346 import CONTINUATION, ROWS, coordinates
from grade_metrics_e346 import (_grade, blind_geometry, grade, letter_rows, PAIRS, SEEDS,
                                GROUP_SEED, SEED_SEED)
from source_e346 import Stop


def synthetic(n):
    labels=[(i%3)!=0 for i in range(n)]
    labels=[int(i) for i in labels]
    chars=[[2+(i%5),5+(i%7)] for i in range(n)]
    tokens={mode:[[1+(i%3),2+(i%3)] for i in range(n)] for mode in CONTINUATION}
    scores=[]
    for j in range(7):
        own=[]
        for idx,mode,s in coordinates(n):
            row={"ordinal":idx,"mode":mode,"solution":s}
            if mode in CONTINUATION:
                change=(j*2+idx*(j+1)+(2 if mode=="hide-goal" else 0))%5
                pair=(-1.0-float(idx%2),-1.0-float(change))
                row.update({"logprob_sum":pair[s],"target_tokens":tokens[mode][idx][s],"chars":chars[idx][s]})
            else:
                change=(idx+2*j)%7-3
                left=0.0 if idx%2==0 else float(change)
                right=float(change) if mode=="letter-native" else -float(change)+1.
                row.update({"logits":[left,right]})
            own.append(row)
        scores.append(own)
    return scores,labels,chars,tokens


def external_char_predictions(model,n,chars,labels):
    # Explicitly consume the native candidate rows by ordinal and apply no
    # numeric code from the production grader.
    mapping={(row["ordinal"],row["solution"]):Fraction(row["logprob_sum"])
             for row in model if row["mode"]=="full"}
    out=[]
    for i in range(n):
        rank_0=mapping[i,0]/chars[i][0]
        rank_1=mapping[i,1]/chars[i][1]
        out.append(int(int(rank_1>rank_0)==labels[i]))
    return out


def percentile_reference(values, frac):
    if not values:
        return None
    values=sorted(values)
    loc=frac*(len(values)-1)
    ix=int(loc)
    return float(values[ix]+(loc-ix)*(values[min(ix+1,len(values)-1)]-values[ix]))


class Metrics(TestCase):
    def test_all_exact_dyadic_letter_boundaries(self):
        examples=list(product((-2.,-1.,-1e-40,0.,1e-40,1.,2.),repeat=2))
        examples=[(a,b,y) for a,b in examples for y in (0,1)]
        raw={"letter-native":np.asarray([[a,0.] for a,b,y in examples]),
             "letter-mirror":np.asarray([[b,0.] for a,b,y in examples])}
        labels=np.asarray([y for a,b,y in examples])
        flags,moments,losses=letter_rows(raw,labels)
        for i,(a,b,y) in enumerate(examples):
            a,b=Fraction(a),Fraction(b)
            center=(a+b)/2
            half=Fraction(1-2*y)*(a-b)/2
            both=(half>abs(center) or half==abs(center)>0 and center<0)
            pooled=half>0 or half==0 and y==0
            self.assertEqual(flags["both"][i],both)
            self.assertEqual(flags["pooled"][i],pooled)
            self.assertEqual(flags["center_loss"][i],pooled and not both)
            self.assertEqual(flags["strict_center_loss"][i],pooled and not both and half<abs(center))
            self.assertEqual(flags["boundary_center_loss"][i],pooled and not both and half==abs(center))
            self.assertEqual(flags["native_tie"][i],a==0)
            self.assertEqual(flags["mirror_tie"][i],b==0)
            self.assertEqual(flags["pooled_tie"][i],a==b)
            self.assertAlmostEqual(moments["center"][i],float(center))
        zero=next(i for i,v in enumerate(examples) if v==(0.,0.,0))
        self.assertTrue(flags["pooled"][zero] and flags["native"][zero] and not flags["mirror"][zero])
        self.assertEqual(losses["pooled_conditional_nll"][zero],log(2))

    def test_continuation_norms_and_goal_visibility_separate(self):
        cols=[2,7]
        tok={"full":[[5,1]],"hide-goal":[[5,1]]}
        scores=[]
        for _ in range(7):
            one=[]
            for i,mode,s in coordinates(1):
                if mode=="full":
                    row={"logprob_sum":[-5.,-7.][s],"target_tokens":tok[mode][i][s],"chars":cols[s]}
                elif mode=="hide-goal":
                    row={"logprob_sum":[-2.,-14.][s],"target_tokens":tok[mode][i][s],"chars":cols[s]}
                else:
                    row={"logits":[0.,0.]}
                one.append({"ordinal":i,"mode":mode,"solution":s,**row})
            scores.append(one)
        ret=_grade(scores,[1],[[0]],[cols],tok,n=1,draws=16)
        o=ret["per_reader"][0]["continuation"]["all"]
        self.assertEqual([o["full"][key]["accuracy"] for key in ("raw","character","token")],[0.,1.,0.])
        self.assertEqual(o["hide-goal"]["character"]["accuracy"],0.)
        self.assertGreater(o["full"]["raw"]["two_score_conditional_nll"],log(2))
        self.assertLess(o["full"]["character"]["two_score_conditional_nll"],log(2))
        self.assertEqual(ret["per_reader"][0]["goal_visibility_change"]["all"]["character"]["accuracy_full_minus_hide_goal"],1.)
        self.assertEqual(ret["paired_uncertainty"]["official_0"]["empty_draws"],16)

    def test_independent_full_expanded_pcg64_bootstrap(self):
        n,draws=6,257
        groups=[[0],[1,2],[3,4,5]]
        scores,_,chars,tokens=synthetic(n)
        labels=[0,1,1,1,1,1]
        got=_grade(scores,labels,groups,chars,tokens,n=n,draws=draws)
        g=np.random.Generator(np.random.PCG64(GROUP_SEED)).integers(len(groups),size=(draws,len(groups)))
        s=np.random.Generator(np.random.PCG64(SEED_SEED)).integers(3,size=(draws,3))
        independent=[external_char_predictions(w,n,chars,labels) for w in scores]
        name="full/character/accuracy"
        for class_key,classes in (("all",{0,1}),("official_0",{0}),("official_1",{1})):
            target=got["paired_uncertainty"][class_key]
            fixed,cross=[],[]
            for components,seed_ids in zip(g,s,strict=True):
                sample=[i for gix in components for i in groups[gix] if labels[i] in classes]
                if not sample:
                    continue
                estimates=[sum(independent[k][i]-independent[d][i] for i in sample)/len(sample) for k,d in PAIRS]
                fixed.append(sum(estimates)/len(estimates))
                cross.append(sum(estimates[which] for which in seed_ids)/len(seed_ids))
            self.assertEqual(target["nonempty_draws"],len(fixed))
            self.assertEqual(target["empty_draws"],draws-len(fixed))
            for name_ci,raw in (("fixed_seed_paired_group_interval_95",fixed),
                                ("crossed_seed_group_sensitivity_interval_95",cross)):
                for actual,p in zip(target["paired_contrasts"][name][name_ci],(.025,.975),strict=True):
                    self.assertAlmostEqual(actual,percentile_reference(raw,p),places=13)

    def test_invalid_roles_wrong_lengths_and_shuffled_rows_are_refused(self):
        n=2
        w,g,ch,tok=synthetic(n)
        cases=[]
        swapped=deepcopy(w)
        swapped[1][0],swapped[1][1]=swapped[1][1],swapped[1][0]
        cases.append((swapped,g,[[0],[1]],ch,tok))
        altered=deepcopy(w)
        for model in altered:
            model[0]["chars"]+=1
        cases.append((altered,g,[[0],[1]],ch,tok))
        altered=deepcopy(w)
        altered[0][0]["target_tokens"]=True
        cases.append((altered,g,[[0],[1]],ch,tok))
        altered=deepcopy(w)
        altered[3][-1]["logits"]=[float("nan"),0.]
        cases.append((altered,g,[[0],[1]],ch,tok))
        cases += [(w,g,[[0,1],[1]],ch,tok),(w,g,[[1],[0]],ch,tok),
                  (w,[False,1],[[0],[1]],ch,tok),(w[:-1],g,[[0],[1]],ch,tok)]
        for trial in cases:
            with self.assertRaises(Stop):
                _grade(*trial,n=n,draws=4)

    def test_fixed_full_generated_entry_and_exact_geometry(self):
        w,g,ch,tok=synthetic(ROWS)
        blind=[]
        for i,mode,s in coordinates():
            if mode in CONTINUATION:
                item={"tokens":[8]*(2+tok[mode][i][s]),"prefix":2,"chars":ch[i][s]}
            else:
                item={"tokens":[7],"prefix":None,"chars":None}
            blind.append({"ordinal":i,"mode":mode,"solution":s,**item})
        expected_chars,expected_tokens=blind_geometry(blind)
        self.assertEqual((expected_chars,expected_tokens),(ch,tok))
        groups=[[i] for i in range(ROWS)]
        ret=grade(dict(enumerate(w)),g,groups,expected_chars,expected_tokens)
        row=ret["primary_character_normalized_accuracy"]
        self.assertEqual(row["denominator"],ROWS)
        self.assertEqual(ret["fixed_exact_duplicate_graph"]["draws"],8192)
        self.assertEqual(ret["fixed_exact_duplicate_graph"]["components"],ROWS)
        self.assertFalse(ret["raw_prediction_labels_or_group_members_emitted"])
        count=lambda ix:sum(external_char_predictions(w[ix],ROWS,ch,g))/ROWS
        self.assertAlmostEqual(row["untouched"],count(0),places=15)
        for seed,(kam,dot) in zip(SEEDS,PAIRS,strict=True):
            self.assertAlmostEqual(row["paired"]["each_seed"][str(seed)],count(kam)-count(dot),places=15)
        json.dumps(ret,allow_nan=False)


if __name__=="__main__":
    main()
