"""Private typed game-reader preparation and an independent prompt-only oracle."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from itertools import product
import csv
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
SOURCE_RECEIPT='0f2926e6935b2c9a60eb41d88dc95a17350a6a81a32e59f8587ba7eb5662f02e'
SOURCE_CODE='87d5e475c9e6e552ef0311a3781b094707e947a82eef6502b292843920dd8fea'
WITNESS='65dd3c149698a641e44418ba3bd2810df346bfcd0e8157c28dbc7305c5c4b09c'
CREDIT='The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".'
YEARS={'fit':(1974,1977),'development':(1980,),'test':(1983,)}
GUARDS=('unique_present','absent_date','ambiguous_slot')
ROLES=('winner','loser')
GAME=r'Date=(\d{4}-\d{2}-\d{2}); Away=([A-Z0-9]{3}); Home=([A-Z0-9]{3}); Slot=([12])'
RECORD=re.compile(GAME+r'; AwayRuns=([0-9]+); HomeRuns=([0-9]+)\Z')
QUERY=re.compile(GAME.replace('([12])','([12]|ANY)')+r'; Role=(winner|loser)\Z')
ANSWERS=re.compile(r'A\. ([A-Z0-9]{3})\nB\. ([A-Z0-9]{3})\n(C\. No unique shown game\n)?Answer exactly ([ABC/, ]+)\.\Z')


def wire(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode()


def digest(raw):
    return sha256(raw).hexdigest()


def opaque(*fields):
    return digest(wire(['kam-retrosheet-reader-v1',*fields]))


def pin(path,expected):
    raw=path.read_bytes()
    if digest(raw)!=expected:
        raise ValueError('Source, code or protocol moved after pin')
    return raw


def write(path,obj):
    raw=wire(obj)
    with path.open('xb') as f:
        f.write(raw)
    return {'sha256':digest(raw),'bytes':len(raw)}


@dataclass(frozen=True)
class Game:
    day:date
    away:str
    home:str
    slot:int
    away_runs:int
    home_runs:int

    @property
    def away_won(self):
        if self.away_runs==self.home_runs:
            raise ValueError('The fixed primary scope admits unequal totals only')
        return self.away_runs>self.home_runs

    def line(self):
        return f'Date={self.day.isoformat()}; Away={self.away}; Home={self.home}; Slot={self.slot}; AwayRuns={self.away_runs}; HomeRuns={self.home_runs}'


def frame(bank,when,slot,role,reverse_layout,guard):
    first=bank[0]
    options=[first.away,first.home]
    if reverse_layout:
        options.reverse()
    show_slot=str(slot) if slot else 'ANY'
    text=('Use only the shown game records. The team with the larger run total wins.\n'
          +('A valid game query must identify exactly one shown record. ANY allows either game slot.\n' if guard else '')
          +'Records\n'+'\n'.join(item.line() for item in bank)
          +'\nQuery\n'+f'Date={when.isoformat()}; Away={first.away}; Home={first.home}; Slot={show_slot}; Role={role}\n'
          +f'A. {options[0]}\nB. {options[1]}\n'
          +('C. No unique shown game\nAnswer exactly A / B / C.' if guard else 'Answer exactly A / B.'))
    # Alignment converts A-minus-B to the direction whose positive sign means the visitor won.
    return text, (1 if role=='winner' else -1)*(1 if options[0]==first.away else -1)


def printed_oracle(prompt):
    """Parse the visible bank and query. Does not use renderer inputs or source labels."""
    _,a,rest=prompt.partition('\nRecords\n')
    body,b,suffix=rest.partition('\nQuery\n')
    query,sep,answers=suffix.partition('\n')
    if not (a and b and sep):
        raise ValueError('Visible oracle cannot recover record framing')
    q=QUERY.fullmatch(query)
    choices=ANSWERS.fullmatch(answers)
    if q is None or choices is None or len(body.splitlines())!=2:
        raise ValueError('Visible oracle cannot recover typed key or candidate list')
    want=q.groups()
    matched=[]
    keys=[]
    for line in body.splitlines():
        record=RECORD.fullmatch(line)
        if record is None:
            raise ValueError('Malformed visible publisher-format row')
        day,away,home,slot,away_runs,home_runs=record.groups()
        date.fromisoformat(day)
        keys.append((day,away,home,slot))
        if (day,away,home)==want[:3] and want[3] in (slot,'ANY'):
            rates={away:int(away_runs),home:int(home_runs)}
            if len(rates)!=2 or len(set(rates.values()))!=2:
                raise ValueError('Role unidentifiable even with an exact record')
            club=sorted(rates,key=rates.get)[int(want[4]=='winner')]
            matched.append(club)
    if len(set(keys))!=2 or len(set(name[:3] for name in keys))!=1:
        raise ValueError('The rendered bank is not exactly the two source-game keys')
    if set(choices.groups()[:2])!=set(keys[0][1:3]):
        raise ValueError('Options are not the two exact game identities')
    if len(matched)!=1:
        if choices[3] is None:
            raise ValueError('Primary reader row has no unique key')
        return 'C',len(matched)
    return 'AB'[choices.groups()[:2].index(matched[0])],len(matched)


def source_gold(games,role,layout,slot):
    direction=games[slot-1].away_won
    select_away=(role=='winner')==direction
    return 'AB'[int(not select_away)^int(layout)], (1 if direction else -1)


def episode(games,episode_id,mode):
    if sorted(g.slot for g in games)!=[1,2] or len({(g.day,g.away,g.home) for g in games})!=1:
        raise ValueError('Both records must be the same typed identity with different slots')
    n=16 if mode=='primary' else 24
    cells=(('primary',1),('primary',2)) if mode=='primary' else tuple((name,1) for name in GUARDS)
    visible,truth=[],[]
    for reversed_order,role,layout,(scenario,slot) in product((False,True),ROLES,(False,True),cells):
        bank=tuple(reversed(games)) if reversed_order else games
        actual=games[0].day
        when=actual+timedelta(days=1) if scenario=='absent_date' else actual
        ask_slot=None if scenario=='ambiguous_slot' else slot
        prompt,alignment=frame(bank,when,ask_slot,role,layout,mode=='guard')
        if scenario in ('primary','unique_present'):
            score,direction=source_gold(games,role,layout,slot)
            if int(score=='A')!=int(alignment*direction==1):
                raise AssertionError('Independent winner direction and layout are inconsistent')
        else:
            score,direction='C',None
        expected={'primary':1,'unique_present':1,'absent_date':0,'ambiguous_slot':2}[scenario]
        if printed_oracle(prompt)!=(score,expected):
            raise ValueError('Independent visible lookup disagrees with separately staged source target')
        row_id=opaque('presentation',episode_id,mode,reversed_order,role,layout,scenario,slot)
        visible.append({'id':row_id,'prompt':prompt,'alignment':alignment,'physical_targeted_slot':ask_slot,
                        'asked_role':role,'record_order':[g.slot for g in bank],
                        'answer_order':['home','away'] if layout else ['away','home']})
        truth.append({'id':row_id,'expected':score,'away_win_direction':direction,'record_order_reversed':reversed_order,
                      'answer_order_reversed':layout,'requested_role':role,'scenario':scenario,'game_slot':ask_slot})
    if len(visible)!=n or len({row['prompt'] for row in visible})!=n:
        raise ValueError('Unexpected repeated-tile scope')
    # Every comparison group changes just Slot for AB, and just Date/Slot for the three separate ABC conditions.
    def strip_query_key(value):
        value=re.sub(r'Slot=(?:[12]|ANY)(?=; Role=)', 'Slot=?', value)
        if mode=='guard':
            value=re.sub(r'(\nQuery\n)Date=\d{4}-\d{2}-\d{2}', r'\1Date=?', value)
        return value
    width=len(cells)
    for i in range(0,n,width):
        fixed=visible[i:i+width]
        if len({strip_query_key(field['prompt']) for field in fixed})!=1 or len({field['alignment'] for field in fixed})!=1:
            raise ValueError('A matched comparison changed data outside the typed requested key')
    return visible,truth


def source(args):
    code=args.qualification_code.resolve()
    if code.name!='qualify.py':
        raise ValueError('Unexpected code module')
    pin(code,SOURCE_CODE)
    receipt=json.loads(pin(args.qualification_receipt,SOURCE_RECEIPT))
    if not receipt['four_season_gate_passed'] or receipt['private_witness_commitment_sha256']!=WITNESS or receipt['credits']!=CREDIT:
        raise ValueError('Source is not the committed eligible witness')
    sys.path.insert(0,str(code.parent))
    import qualify as q
    if Path(q.__file__)!=code:
        raise ValueError('Unexpected source-qualifier import')
    meta,raw=q.load_sources(args.source)
    team=q.team_registry(meta)
    all_events=[event for year,rows in raw.items() for event in q.collect(rows,year,team)[0]]
    events,_=q.compact_gate(all_events,q.SEASONS)
    if events is None or q.extract_witness(events,q.SEASONS)[1]!=WITNESS or len(events)!=80:
        raise ValueError('Source witness could not be exactly rebuilt')
    by_game={(e.season,e.game_date,e.away,e.home):e for e in events}
    records={e.opaque:[] for e in events}
    for year,rows in raw.items():
        for row in csv.reader(rows.decode('utf-8-sig').splitlines(),strict=True):
            winner=by_game.get((year,row[0],row[3],row[6]))
            if winner is None:
                continue
            slot=int(row[1])
            game=Game(date.fromisoformat(row[0]),row[3],row[6],slot,int(row[9]),int(row[10]))
            original=(q.parse_line_regexp(row[19]),q.parse_line_regexp(row[20]))
            recomputed=(q.parse_line_fsm(row[19]),q.parse_line_fsm(row[20]))
            expected=(winner.direction_first,winner.direction_second)[slot-1]
            if row[16]!=winner.park or original!=recomputed or original!=(game.away_runs,game.home_runs) or (1 if game.away_won else -1)!=expected:
                raise ValueError('Independent exact sign and literal score failed selected join')
            records[winner.opaque].append(game)
    pairs={}
    by_stratum={e.match_stratum for e in events}
    for stratum in sorted(by_stratum):
        here=[e for e in events if e.match_stratum==stratum]
        reversal=sorted(e.opaque for e in here if e.reversed)
        stable=sorted(e.opaque for e in here if not e.reversed)
        pairs.update(dict(zip(reversal,stable)))
    if len(pairs)!=32:
        raise ValueError('Matched stable-control membership changed')
    return events,{k:tuple(sorted(values,key=lambda g:g.slot)) for k,values in records.items()},pairs


def build(args):
    found=json.loads((HERE/'execution-lock.json').read_bytes())
    for name,stamp in found['software_and_score_protocol_sha256'].items():
        pin(HERE/name,stamp)
    events,records,pairs=source(args)
    args.out.mkdir(mode=0o700)
    blind=args.out/'blind'; blind.mkdir(mode=0o700)
    truth=args.out/'truth'; truth.mkdir(mode=0o700)
    counts,files={},{}
    for phase,years in YEARS.items():
        cohort=sorted((e for e in events if e.season in years),key=lambda e:opaque('source-order',e.opaque))
        cohort_ids={e.opaque for e in cohort}
        matched=[(opaque('episode',a),opaque('episode',b)) for a,b in sorted(pairs.items()) if a in cohort_ids]
        for mode in ('primary','guard'):
            reads,labels=[],[]
            for e in cohort:
                eid=opaque('episode',e.opaque)
                visible,locked=episode(records[e.opaque],eid,mode)
                reads.append({'episode_id':eid,'season':e.season,'views':visible})
                labels.append({'episode_id':eid,'season':e.season,'source_type':'reversal' if e.reversed else 'stable','views':locked})
            dst=f'{phase}-{mode}.json'
            files[f'blind/{dst}']=write(blind/dst,reads)
            files[f'truth/{dst}']=write(truth/dst,{'matched_reversal_stable':matched,'labels':labels})
            counts[f'{phase}-{mode}']={'source_units':len(cohort),'prompt_count':sum(len(x['views']) for x in reads),
                                      'matched_pairs':len(matched),'oracle_answer_and_match_count_verified':sum(len(x['views']) for x in reads),
                                      'scenario_counts':dict(Counter(t['scenario'] for r in labels for t in r['views']))}
    report={'credit':CREDIT,'source_witness_sha256':WITNESS,'source_qualification_sha256':SOURCE_RECEIPT,
            'execution_lock_sha256':digest((HERE/'execution-lock.json').read_bytes()),'typed_literal_matched_slots_verified':True,
            'separate_prompt_and_truth_files':True,'no_model_outputs_opened':True,'files':files,'counts':counts,
            'structured_oracle_independently_verified_from_visible_prompt':True}
    print('Count-and-hash admission SHA-256',write(args.out/'reader-receipt.json',report)['sha256'])


def fixture():
    demo=(Game(date(2000,4,5),'ONE','TWO',1,14,1),Game(date(2000,4,5),'ONE','TWO',2,3,10))
    stable=(demo[0],Game(date(2000,4,5),'ONE','TWO',2,1,0))
    for wanted,games in ((True,demo),(False,stable)):
        assert (games[0].away_won!=games[1].away_won)==wanted
        for mode in ('primary','guard'):
            rows,truth=episode(games,'generated-fixture',mode)
            check=Counter(printed_oracle(row['prompt'])[1] for row in rows)
            assert check==({1:16} if mode=='primary' else {0:8,1:8,2:8})
            assert Counter(item['expected'] for item in truth)==({'A':8,'B':8} if mode=='primary' else {'A':4,'B':4,'C':16})
    print('Reversal, stable, role complement, A/B and row orders, zero/one/two-record guard branches passed.')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    for name in ('source','qualification-code','qualification-receipt','out'):
        parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    fixture() if args.fixture else build(args)
