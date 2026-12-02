"""Build and verify E219 fixed-bank source-only singleton pairs from authenticated O*NET bytes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

from fetch_onet_e216 import ROOT, encode, frozen_json, require, save, sha
from qualify_after_dual_get import load_source
from qualify_onet_e216 import build_owner_sets, contents, inventory, lexical_shape, rank, sparse_matched_pairs, strict, table, words

ROLES=('calibration','held')
SOURCE_ROLE={'calibration':'development','held':'held'}


def exact_fraction(left,right):
    return Fraction(len(left&right),max(1,len(left|right)))


def shape_bank(occupations,owners,source_rules):
    phase,visible=inventory(occupations,source_rules)
    stop=set(source_rules['contents_stop_words'])
    title_sets={c:frozenset(contents(strict(t),stop)) for c,t in occupations.items()}
    shown=defaultdict(list)
    for code in sorted(visible):
        shown[code[:2]].append(code)
    literal=set(map(strict,occupations.values()))
    permutation={tuple(sorted(words(t))) for t in literal}
    profiles={p:{label:defaultdict(dict) for label in ('supported','absent')} for p in SOURCE_ROLE.values()}
    qualified=defaultdict(list)
    cache={}
    domain=source_rules['matching_hash_domain']
    for cue in sorted(owners,key=lambda k:(rank(domain,'cue',k),k)):
        ownership=owners[cue]
        if len(ownership)!=1 or cue in literal or tuple(sorted(words(cue))) in permutation or any(ch.isdecimal() for ch in cue):
            continue
        w=contents(cue,stop)
        if len(w)<source_rules['min_content_words']:
            continue
        code,=ownership
        major=code[:2]
        if len(shown[major])<=int(code in visible):
            continue
        t=frozenset(w)
        key=major,t
        if key not in cache:
            cache[key]=lexical_shape(t,[title_sets[i] for i in shown[major]])[0]
        shape=(len(w),cache[key])
        pairing='supported' if code in visible else 'absent'
        profiles[phase[major]][pairing][code].setdefault(shape,cue)
        qualified[code].append(cue)
    return phase,visible,shown,title_sets,profiles,qualified,stop


def old_pairs(profiles,source_rules,prior):
    scoped={}
    whole=[]
    for p in SOURCE_ROLE.values():
        prof=profiles[p]
        scoped[p]=sparse_matched_pairs(prof['supported'],prof['absent'],source_rules['matching_hash_domain'])
        require(len(scoped[p])==prior['phases'][p]['matched']['distinct_code_pairs'], 'E217 matched population changed')
        whole.extend((p,*row) for row in scoped[p])
    require(sha(encode(whole))==prior['matched_case_commitment'],'exact E217 matched pair commitment changed')
    return scoped


def create_episode(source_pair,shapes,shown,titles,qualified,stop,design):
    positive,absent,_,_=source_pair
    major=positive[:2]
    group=shown[major]
    width=design['candidate_rows_per_pair']
    domain=design['neutral_hash_domain']
    if len(group)<width:
        return None,'fewer_than_exact_eight_visible_rows'
    eligible_shift=[c for c in group if c!=positive and c in qualified]
    if not eligible_shift:
        return None,'no_independently_attested_visible_control_owner'

    def natural_overlap(cue,code):
        return exact_fraction(frozenset(contents(cue,stop)),titles[code])

    def best(cue,codes):
        return min(codes,key=lambda c:(-natural_overlap(cue,c),rank(domain,'row-tie',cue,c),c))

    admitted=[]
    for (n,bucket),cue in shapes['supported'][positive].items():
        strongest_wrong=best(cue,[c for c in group if c!=positive])
        wrong_score=natural_overlap(cue,strongest_wrong)
        for delta in (-1,0,1):
            alt=shapes['absent'][absent].get((n+delta,bucket))
            if alt is None:
                continue
            closest=best(alt,group)
            absent_score=natural_overlap(alt,closest)
            hard=bool(wrong_score>0 and absent_score>0)
            ordered=(-int(hard),-int(wrong_score>0)-int(absent_score>0),rank(domain,'profile',cue,alt),cue,alt)
            admitted.append((ordered,cue,alt,strongest_wrong,closest,hard,n,bucket))
    require(admitted,'previous matched owners have no admissible pair profile')
    _,cue,other,wrong,closest,hard,n,bucket=min(admitted,key=lambda item:item[0])
    alternative=wrong if wrong in eligible_shift else best(cue,eligible_shift)
    control=min(qualified[alternative],key=lambda s:(abs(len(contents(s,stop))-n),rank(domain,'different-visible',s),s))
    initial={positive,wrong,closest,alternative}
    fillers=sorted(set(group)-initial,key=lambda c:(rank(domain,'filler',positive,absent,c),c))
    bank=sorted(initial.union(fillers[:width-len(initial)]),key=lambda c:(rank(domain,'bank-order',positive,absent,c),c))
    require(len(bank)==width and positive in bank and absent not in bank and alternative!=positive and alternative in bank,
            'incorrect exact eight-row comparison bank')
    require(all(lexical_shape(frozenset(contents(x,stop)),[titles[c] for c in bank])[0]==bucket for x in (cue,other)),
            'shown bank changed the registered exact lexical overlap bin')
    return {'major':major,'known_owner':positive,'out_of_bank_owner':absent,'control_owner':alternative,'bank':bank,
            'known':cue,'absent':other,'control':control,'positive_hard':hard,'lexical_bin':bucket,
            'hard_wrong_control_is_distinct_owner_control':wrong==alternative},None


def choose(candidates,design):
    cap=design['maximum_pairs_per_major']
    target=design['paired_cases_per_role']
    floor=design['minimum_hard_nonzero_lexical_control_pairs_per_role']
    domain=design['neutral_hash_domain']
    kept=[]
    counts=Counter()
    used=set()
    def round_robin(choices,available):
        grouped=defaultdict(list)
        for row in choices:
            grouped[row['major']].append(row)
        groups=sorted(grouped,key=lambda m:(rank(domain,'major-round',m),m))
        queue={m:deque(sorted(rows,key=lambda r:(rank(domain,'pair',r['known_owner'],r['out_of_bank_owner']),
                     r['known_owner'],r['out_of_bank_owner']))) for m,rows in grouped.items()}
        while available>0 and groups:
            for major in groups:
                entries=queue[major]
                if available and entries and counts[major]<cap:
                    candidate=entries.popleft()
                    key=(candidate['known_owner'],candidate['out_of_bank_owner'])
                    if key not in used:
                        counts[major]+=1
                        used.add(key)
                        kept.append(candidate)
                        available-=1
            groups=[m for m in groups if queue[m] and counts[m]<cap]
    round_robin([p for p in candidates if p['positive_hard']],floor)
    round_robin([p for p in candidates if (p['known_owner'],p['out_of_bank_owner']) not in used],target-len(kept))
    details={'selected_pairs': len(kept),'selected_positive_lexical_hard_control_pairs':sum(p['positive_hard'] for p in kept),
             'eligible_distinct_owner_pairs':len(candidates),'eligible_positive_lexical_hard_control_pairs':sum(p['positive_hard'] for p in candidates),
             'major_groups_selected':len(counts),'highest_selected_major_pair_count':max(counts.values(),default=0),
             'bin_counts':dict(Counter(str(p['lexical_bin']) for p in kept)),
             'hardest_wrong_row_is_distinct_control_owner_count':sum(p['hard_wrong_control_is_distinct_owner_control'] for p in kept)}
    details['passed']=(len(kept)==target and details['selected_positive_lexical_hard_control_pairs']>=floor and
                       len(counts)>=design['minimum_major_families_per_role'])
    return kept,details


def exact_oracle(mentions,bank,owners):
    keys={strict(q) for q in mentions}
    require(len(keys)==1,'no mixed cue assertions in this repeat fixture')
    cue,=keys
    source=owners[cue]
    require(len(source)==1,'full singleton owner ambiguity violates scope')
    row,=source
    return row if row in bank else None


def shown_roles(episodes,occupations,owners,display,design):
    reader,scorer={},{}
    domain=design['neutral_hash_domain']
    views=design['view_roster']
    for role,rows in episodes.items():
        paired,labels=[],[]
        for row in rows:
            pair_id=rank(domain,'episode',role,row['known_owner'],row['out_of_bank_owner'])
            issued=[]
            for label,cue,repeat,gold in zip(views,(row['known'],row['known'],row['absent'],row['absent'],row['control']),
                    (1,2,1,2,1),(row['known_owner'],row['known_owner'],None,None,row['control_owner']),strict=True):
                query=[display[cue]]*repeat
                require(exact_oracle(query,row['bank'],owners)==gold,'exact publisher lookup or repeat changed')
                opaque=rank(domain,'query',pair_id,label)
                issued.append({'query_id':opaque,'mentions':query})
                labels.append({'pair_id':pair_id,'query_id':opaque,'view_role':label,'exact_expected_visible_owner':gold,
                               'source_exact_owner':next(iter(owners[cue])),'major_component':row['major']})
            paired.append({'pair_id':pair_id,'candidate_rows':[[c,occupations[c]] for c in row['bank']],
                           'queries':sorted(issued,key=lambda x:x['query_id'])})
        reader[role]=sorted(paired,key=lambda x:x['pair_id'])
        scorer[role]=sorted(labels,key=lambda x:x['query_id'])
    return reader,scorer


def jsonl(rows):
    import json
    return ''.join(json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n' for x in rows).encode()


def lexical_records(reader,oracle,stop):
    ref={x['query_id']:x for x in oracle}
    out=defaultdict(dict)
    for pair in reader:
        candidates={code:set(contents(strict(title),stop)) for code,title in pair['candidate_rows']}
        for q in pair['queries']:
            r=ref[q['query_id']]
            cue={strict(x) for x in q['mentions']}
            terms=set(contents(next(iter(cue)),stop))
            scores={k:exact_fraction(terms,other) for k,other in candidates.items()}
            top=max(scores.values())
            ties=[k for k,v in scores.items() if v==top]
            best=ties[0] if len(ties)==1 else None
            out[pair['pair_id']][r['view_role']]=(best,top,len(ties),r['exact_expected_visible_owner'])
    return out


def score(records,threshold):
    counts=Counter()
    for cells in records.values():
        matched={}
        outputs={}
        for role,(winner,maximum,ties,truth) in cells.items():
            output=winner if winner is not None and maximum>=threshold else None
            outputs[role]=output
            matched[role]=output==truth
            counts[role+'_correct']+=int(output==truth)
            counts[role+'_abstention']+=int(output is None)
            counts[role+'_top_ties']+=int(ties>1)
        counts['wrong_visible_owner_assignments_on_known']+=int(outputs['known_once'] is not None and not matched['known_once'])
        counts['paired_single_mention_joint_correct']+=int(matched['known_once'] and matched['absent_once'])
        counts['repeat_controls_exact_lexical_output']+=int(outputs['known_once']==outputs['known_repeated'])+int(outputs['absent_once']==outputs['absent_repeated'])
    n=len(records)
    return {'total_pairs':n,'known_owner_correct':counts['known_once_correct'],'absent_correct_abstention':counts['absent_once_correct'],
            'balanced_known_owner_and_absence_accuracy':(counts['known_once_correct']+counts['absent_once_correct'])/(2*n),'counts':dict(counts)}


def main(args):
    design=frozen_json(ROOT/'design_e219.json')
    supplied=args.output
    require(supplied.is_dir() and not list(supplied.iterdir()) and supplied.stat().st_mode & 0o077==0,'fresh owner-only output required')
    prior=frozen_json(args.e217/'aggregate.json',design['prior_aggregate_sha256'])
    require(sha((args.e217/'public-e217'/'SHA256SUMS').read_bytes())==design['prior_public_manifest_sha256']
            and prior['all_source_gates_passed'] is False,'untouched prior ambiguity disposition missing')
    _,rules,bodies=load_source(args.e217/'private-source',design['prior_private_transport_sha256'])
    raw_table={name:table(payload,name,rules['expected_source_rows'][name]) for name,payload in bodies.items()}
    occupations={c:t for c,t,_ in raw_table['Occupation Data.txt']}
    title_rows=raw_table['Job Titles.txt']
    owners,_=build_owner_sets(title_rows,occupations)
    display={}
    for _,text,_,_ in title_rows:
        key=strict(text)
        require(key not in display or display[key]==text,'registered strict alias changed authored representation')
        display[key]=text
    roles,visible,shown,content,profiles,qualified,stop=shape_bank(occupations,owners,rules)
    pairs=old_pairs(profiles,rules,prior)
    episodes,capacity={},{}
    world_codes={}
    for role in ROLES:
        src=SOURCE_ROLE[role]
        source_pairs=pairs[src]
        eligible=[]
        excluded=Counter()
        for register in source_pairs:
            candidate,reason=create_episode(register,profiles[src],shown,content,qualified,stop,design)
            if reason:
                excluded[reason]+=1
            else:
                eligible.append(candidate)
        selected,figures=choose(eligible,design)
        figures['registered_source_pair_capacity']=len(source_pairs)
        figures['excluded_candidate_reasons']=dict(excluded)
        figures['visible_bank_distinct_codes']=len({c for x in selected for c in x['bank']})
        figures['visible_bank_reused_code_slots']=sum(len(x['bank']) for x in selected)-figures['visible_bank_distinct_codes']
        capacity[role]=figures
        episodes[role]=selected
        all_rows=[c for p in selected for c in (*p['bank'],p['out_of_bank_owner'])]
        require(all(c in occupations and roles[c[:2]]==src for c in all_rows) and
                all(p['out_of_bank_owner'] not in visible for p in selected) and
                len({x['known_owner'] for x in selected})==len({x['out_of_bank_owner'] for x in selected})==len(selected),
                'scientific content or pairing overlap within a role')
        world_codes[role]=set(all_rows)
    require(world_codes['calibration'].isdisjoint(world_codes['held']) and
            {c[:2] for c in world_codes['calibration']}.isdisjoint(c[:2] for c in world_codes['held']),
            'major-family or exact row crossed between phases')
    verdict=all(block['passed'] for block in capacity.values())
    base={'study':design['study'],'no_new_data_transfers':True,'source_e217_ambiguous_gate_preserved_as_failure':True,
          'source_scope':'exact known owner in or out of frozen shown candidate bank',
          'source_capacity':capacity,'registered_pair_source_gate_passed':verdict,
          'cross_phase_exact_codes_or_major_groups_shared':0,'models_timing_or_hpg_run':0}
    if not verdict:
        save(supplied/'aggregate.json',base)
        return
    reader,scorer=shown_roles(episodes,occupations,owners,display,design)
    wires={}
    for phase in ROLES:
        for name,data in (('reader',reader[phase]),('scorer',scorer[phase])):
            payload=jsonl(data)
            path=supplied/f'{phase}-{name}.jsonl'
            with path.open('xb') as f:
                f.write(payload)
            wires[path.name]={'sha256':sha(payload),'row_count':len(data)}
    geometry=supplied/'geometry-lock.json'
    save(geometry,{'scope':'private exact reader/scorer commitments prior to lexical calibration',
                   'readout_input_fields':['candidate_rows','queries'],'phase_and_stream_pins':wires,
                   'typed_oracle_exact_views':sum(map(len,scorer.values())),
                   'paired_8_row_identical_shape_for_all_views':True})
    calibrated=lexical_records(reader['calibration'],scorer['calibration'],stop)
    levels=design['threshold_grid_denominator']
    choices=[]
    for i in range(levels+1):
        cut=Fraction(i,levels)
        m=score(calibrated,cut)
        choices.append((m['known_owner_correct']+m['absent_correct_abstention'],i,m))
    chosen=max(choices,key=lambda p:p[:2])
    selected=Fraction(chosen[1],levels)
    fitted=supplied/'calibration-lock.json'
    save(fitted,{'geometry_lock_sha256':sha(geometry.read_bytes()),'threshold':str(selected),
                 'calibration_selected_score':chosen[2], 'calibration_threshold_candidate_count':len(choices),
                 'held_lexical_scores_opened_before_lock':False})
    held=score(lexical_records(reader['held'],scorer['held'],stop),selected)
    base.update(typed_oracle_exact_views=sum(map(len,scorer.values())), geometry_lock_sha256=sha(geometry.read_bytes()),
                lexical_calibration_lock_sha256=sha(fitted.read_bytes()), held_lexical_diagnostic=held,
                calibration_lexical_diagnostic=chosen[2], lexical_threshold=str(selected), raw_rows_exported=0)
    save(supplied/'aggregate.json',base)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--e217',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
