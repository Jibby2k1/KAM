"""Create separate opaque E245 development review packets and scorekeeper labels."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Mapping

from diagnose import checked,require,write


HERE=Path(__file__).resolve().parent
MECHANICAL='b5cd9387c3562ee46e88301442c2992f702247ee0b65fa379090796416ae8afd'
ROLES=('r1','r2')
VIEWS=('full','cue_masked','sham_masked','query_only')
SALT='kam-e245-source-review-fixture-v1'
OMISSION=' [ … ] '
CHOICES={'supported','ambiguous','insufficient'}


def digest(x):
    return sha256(x.encode()).hexdigest()


def visible(row,mode):
    native=row['article']
    if mode=='query_only':
        return None
    if mode=='full':
        return native
    start,stop=row['masked_article_character_ranges'][mode]
    require(0<=start<stop<=len(native) and OMISSION not in native,'Wrong approved omission geometry')
    return native[:start]+OMISSION+native[stop:]


def material(rows):
    output={}
    key={}
    all_codes=set()
    for which in ROLES:
        packet=[]
        assignments={}
        for i,row in enumerate(rows):
            source=row['private_family_sha256']
            family=digest(f'{SALT}:independent-unit:{i}:{source}')
            for mode in VIEWS:
                code=digest(f'{SALT}:presentation:{which}:{family}:{mode}')[:18]
                require(code not in assignments and code not in all_codes,'Opaque review identifier collision')
                all_codes.add(code)
                display={'code':code,'article':visible(row,mode),'cloze':row['query'],'candidates':row['candidate_inventory']}
                packet.append(display)
                assignments[code]={'family':family,'view':mode,'target':row['answer']}
        rng=random.Random(int(digest(f'{SALT}:permutation:{which}'),16))
        rng.shuffle(packet)
        require(len(packet)==4*len(rows) and set(assignments)=={r['code'] for r in packet},'Review packet coverage changed')
        output[which]=packet
        key[which]=assignments
    return output,key


def main(a):
    base=checked(a.mechanical,MECHANICAL)
    require(base['status']=='mechanically-eligible-awaiting-two-blind-reviews' and
            base['source_roles_opened']==['development'] and not base['held_labels_or_full_text_opened_for_e245'],
            'No valid E245 development-only case capsule')
    source=checked(a.mechanical.parent/'dev-source-custodian-private.json',base['private_custodian_review_sha256'])
    n=base['review_capsule_development_cases']
    require(source['development_only'] is True and source['held_rows']==0 and source['semantic_status']=='unreviewed' and
            len(source['rows'])==n==72 and len({r['private_family_sha256'] for r in source['rows']})==n,
            'Wrong preregistered mechanical development roster')
    packets,key=material(source['rows'])
    a.out.mkdir(mode=0o700)
    for r in ROLES:
        (a.out/r).mkdir(mode=0o700)
    (a.out/'scorekeeper-only').mkdir(mode=0o700)
    receipts={}
    for r,rows in packets.items():
        pin=write(a.out/r/'blind-packet-private.json',{'scope':'independent natural evidence source review','presentations':rows})
        receipts[r]=pin
    key_sha=write(a.out/'scorekeeper-only'/'reference-key-private.json',{'study':base['study'],
                'status':'development-source-key-held-until-two-reviewer-seals','packet_sha256':receipts,'rows':key})
    private_pin=write(a.out/'prepare-reviews-safe.json',{'status':'blinded-development-source-review-packets-ready',
          'independent_development_cases':n,'reviewer_count':2,'presentation_count_per_reviewer':4*n,
          'independent_reviewer_packet_sha256':receipts,'private_scorekeeper_key_sha256':key_sha,
          'locked_mechanical_sha256':MECHANICAL,'semantic_or_model_scores_opened':False,
          'held_source_materialized':False})
    print(private_pin)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for arg in ('mechanical','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    main(p.parse_args())
