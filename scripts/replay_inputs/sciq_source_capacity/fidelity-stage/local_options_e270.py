"""Separate local-only publisher-answer adapter and conventional QA arithmetic."""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
import json
from math import exp, isfinite, log
from pathlib import Path
from tempfile import TemporaryDirectory

from source_audit_e270 import ROLE_ORDER, canon, cli, qualify, reservation_keys, source_rows
from transport_e270 import LOCK_SHA, checked, lock, need, pack, pin, verify_receipt, write

LABELS=('A','B','C','D')
DISPLAY_FIELDS=('question','support','correct_answer','distractor1','distractor2','distractor3')


def official_options(rows, role, domains):
    n=len(rows)
    order=sorted(range(n),key=lambda i:(pin(pack([domains['position'],role,i])),i))
    at={i:r%4 for r,i in enumerate(order)}
    permutations3=tuple(permutations(range(3)))
    result=[]
    for i,row in enumerate(rows):
        correct=row['correct_answer']
        wrong=[row[f'distractor{k}'] for k in range(1,4)]
        need(all(isinstance(x,str) and x.strip() for x in (correct,*wrong)),'empty or non-string authoritative option')
        shuffled=permutations3[int(pin(pack([domains['distractors'],role,i])),16)%len(permutations3)]
        view=[wrong[j] for j in shuffled]
        view.insert(at[i],correct)
        result.append((view,LABELS[at[i]]))
    need(max(Counter(f for _,f in result).values())-min(Counter(f for _,f in result).values())<=1,
         'source-derived position matching did not reproduce')
    return result


def grade(vectors,truth):
    need(len(vectors)==len(truth)>0,'conventional denominator wrong')
    hit=ties=0
    nll=0.
    for row,label in zip(vectors,truth,strict=True):
        need(len(row)==4 and label in LABELS and all(isfinite(x) for x in row),'invalid four-label score or truth')
        large=max(row)
        tied=[i for i,v in enumerate(row) if v==large]
        hit+=len(tied)==1 and LABELS[tied[0]]==label
        ties+=len(tied)>1
        nll+=large-row[LABELS.index(label)]+log(sum(exp(z-large) for z in row))
    return {'rows':len(truth),'correct':hit,'accuracy':hit/len(truth),'strict_ties':ties,'mean_nll':nll/len(truth)}


def authorization(path,pin_sha,source_pin):
    auth=json.loads(checked(path,pin_sha,4096))
    need(auth=={'status':'authorized-owner-local-sciq-label-processing','source_aggregate_sha256':source_pin,
                'roles':['validation','test'],'cluster_transfer':False,'purpose':'standard-qa-and-blind-structural-options'},
         'separate authorization for native publisher answer processing required')


def main():
    p=ArgumentParser(description=__doc__)
    cli(p)
    for field in ('source-census','authorization'):
        p.add_argument('--'+field,required=True,type=Path)
    for field in ('source-census-sha256','authorization-sha256'):
        p.add_argument('--'+field,required=True)
    a=p.parse_args()
    cfg=lock()
    authorization(a.authorization,a.authorization_sha256,a.source_census_sha256)
    upstream=json.loads(checked(a.source_census,a.source_census_sha256,65536))
    need(upstream['status']=='label_free_source_qualified' and upstream['source_lock_sha256']==LOCK_SHA and
         upstream['transport_sha256']==a.transport_sha256 and upstream['native_answers_or_options_decoded']==0 and
         upstream['openbookqa_reservations_sha256']==a.openbookqa_reservations_sha256 and
         a.output.parent.stat().st_mode&0o077==0 and not a.output.exists(), 'prior matching source or owner role custody differs')
    verify_receipt(a.archive,a.transport_receipt,a.transport_sha256,cfg)
    keys=reservation_keys(a.openbookqa_reservations,a.openbookqa_reservations_sha256)
    rows,digests=source_rows(a.archive,cfg,{r:('question','support') if r=='train' else DISPLAY_FIELDS for r in ROLE_ORDER})
    census,(groups,role_components,touched)=qualify(rows,cfg,keys)
    need(digests==upstream['decoded_member_sha256'] and all(upstream[k]==v for k,v in census.items()),'prior disjoint source audit changed')
    seals={}
    with TemporaryDirectory(dir=a.output.parent,prefix='.e270-blind-') as temp:
        top=Path(temp)/'roles'
        top.mkdir(mode=0o700)
        for role in ('validation','test'):
            folder=top/role
            for leaf in (folder,folder/'reader',folder/'scorer'):
                leaf.mkdir(mode=0o700)
            blind=[]
            truth=[]
            analysis=[]
            count=Counter()
            for i,(texts,label) in enumerate(official_options(rows[role],role,cfg['standard_option_domains'])):
                code=pin(pack([cfg['study'],role,i]))
                question=rows[role][i]['question']
                group=groups[role,i]
                blind.append({'code':code,'question':question,'choices':dict(zip(LABELS,texts,strict=True))})
                truth.append({'code':code,'correct_label':label})
                analysis.append({'ordinal':i,'code':code,'component_in_project_role':group in role_components[role],
                                 'scoped_openbookqa_intersection':group in touched,'choices':texts})
                count['nonunique_exact_display_options']+=int(len(set(texts))<4)
                count['nonunique_normalized_options']+=int(len({canon(t) for t in texts})<4)
                count[label]+=1
            need(len(blind)==len(truth)==cfg['roles'][role]['rows'] and all(count[k]==250 for k in LABELS),
                 'full fixed publisher view or global position balance changed')
            seals[role]={'reader_sha256':write(folder/'reader'/'standard-blind.json',pack(blind)),
                         'truth_sha256':write(folder/'scorer'/'standard-labels.json',pack(truth)),
                         'anonymous_choices_sha256':write(folder/'reader'/'evidence-options.json',pack(analysis)),
                         'rows':len(blind),'position_and_ambiguity_counts':dict(count)}
        out={'status':'local_author_roles_sealed','study':cfg['study'],'source_lock_sha256':LOCK_SHA,
             'first_label_free_source_sha256':a.source_census_sha256,'owner_authorization_sha256':a.authorization_sha256,
             'native_train_labels_decoded':0,'cluster_transfers':0,'model_inference_runs':0,'role_seals':seals}
        digest=write(top/'role-receipt-safe.json',pack(out))
        need(not a.output.exists(),'owner role output changed')
        top.rename(a.output)
    print(pack({'status':out['status'],'role_receipt_sha256':digest}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(pack({'status':'E270-author-role-custody-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
