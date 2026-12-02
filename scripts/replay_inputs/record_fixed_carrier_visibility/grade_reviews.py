"""Score two already-sealed E245 human or independent blind diagnostics in custody."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path

from diagnose import checked,require,write
from prepare_reviews import CHOICES,OMISSION,ROLES,VIEWS
from source_geometry import terms


HERE=Path(__file__).resolve().parent
PACKET_SHA='fe6f1ca5536d43ccd85399e60cd766ed0e1c64fb54e87fd5f875d040b8aa8b62'


def validated(responses,packet,spec):
    expected={r['code']:r for r in packet}
    rows={}
    for row in responses:
        require(set(row)=={'code','decision','answer','quote','reason'} and row['code'] in expected and
                row['code'] not in rows and row['decision'] in CHOICES and type(row['reason']) is str and row['reason'].strip(),
                'Malformed, unknown or repeated blind score')
        prompt=expected[row['code']]
        if row['decision']=='supported':
            answer,quote=row['answer'],row['quote']
            visible=prompt['cloze'] if prompt['article'] is None else prompt['article']
            require(answer in prompt['candidates'] and type(quote) is str and quote.strip() and quote in visible
                    and OMISSION not in quote and bool(set(terms(quote))-set(terms(answer))-set(spec['fixed_stopwords'])),
                    'Supported answer lacks an admissible actual visible quote beyond the candidate name')
        else:
            require(row['answer'] is None and row['quote'] is None,'Unresolved decision has a forced surface')
        rows[row['code']]=row
    require(set(expected)==set(rows),'A private reviewer sheet was incomplete')
    return rows


def evaluate(answers,assignments):
    bygroup=defaultdict(dict)
    observed=Counter()
    for tag in ROLES:
        for code,ref in assignments[tag].items():
            response=answers[tag][code]
            supported=response['decision']=='supported'
            gold=supported and terms(response['answer'])==terms(ref['target'])
            unit=(tag,ref['view'])
            require(unit not in bygroup[ref['family']],'Repeated group and intervention in scorekeeper sheet')
            bygroup[ref['family']][unit]=(response['decision'],bool(gold))
    allcells={(r,v) for r in ROLES for v in VIEWS}
    for families in bygroup.values():
        require(set(families)==allcells,'Incomplete paired source-review group')
        primary=True
        for mode in VIEWS:
            r1,r2=(families[tag,mode] for tag in ROLES)
            for tag,row in zip(ROLES,(r1,r2)):
                observed[f'{tag}_{mode}_gold_supported']+=int(row[1])
                observed[f'{tag}_{mode}_alternate_supported']+=int(row[0]=='supported' and not row[1])
                observed[f'{tag}_{mode}_ambiguous_or_insufficient']+=int(row[0]!='supported')
            observed[f'{mode}_decision_class_agreement']+=int(r1==r2)
            passed=((r1[1] and r2[1]) if mode in ('full','sham_masked') else (not r1[1] and not r2[1]))
            observed[f'{mode}_gate_both_reviewers']+=int(passed)
            primary &= passed
        observed['all_rules_double_certified']+=int(primary)
    return {'independent_development_groups':len(bygroup),'safe_aggregate_tally':dict(observed)}


def main(a):
    prep=checked(a.blinded/'prepare-reviews-safe.json',PACKET_SHA)
    require(prep['status']=='blinded-development-source-review-packets-ready' and not prep['held_source_materialized'],
            'Wrong E245 review role admission')
    spec=json.loads((HERE/'E245_LOCK.json').read_bytes())
    pins={'r1':a.r1_sha256,'r2':a.r2_sha256}
    raw={tag:checked(getattr(a,tag),pins[tag]) for tag in ROLES}
    packets={tag:checked(a.blinded/tag/'blind-packet-private.json',prep['independent_reviewer_packet_sha256'][tag])['presentations']
             for tag in ROLES}
    answers={tag:validated(raw[tag],packets[tag],spec) for tag in ROLES}
    # Authenticate both complete score files and validate their blind quotes before
    # opening any condition assignments or registered expected answer values.
    key=checked(a.blinded/'scorekeeper-only'/'reference-key-private.json',prep['private_scorekeeper_key_sha256'])
    require(key['packet_sha256']==prep['independent_reviewer_packet_sha256'],'Different committed source-review conditions')
    summaries=evaluate(answers,key['rows'])
    n=summaries['safe_aggregate_tally']['all_rules_double_certified']
    receipt={'status':'source-development-semantic-floor-pass' if n>=spec['minimum_development_components'] else 'source-development-semantic-floor-stop',
             'mechanical_panel_sha256':prep['locked_mechanical_sha256'],'blind_preparation_sha256':PACKET_SHA,
             'score_inputs_sha256':pins,'role_key_opened_only_after_both_complete_score_seals':True,
             'minimum_double_certified_development_groups':spec['minimum_development_components'],
             'held_labels_or_model_scores_consumed':False,**summaries}
    print(write(a.out,receipt))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('blinded','r1','r2','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('r1-sha256','r2-sha256'):
        p.add_argument('--'+k,required=True)
    main(p.parse_args())
