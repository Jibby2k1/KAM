"""Source-only Retrosheet reversal/sham qualification under frozen four-season gates."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
import csv
import itertools
import json
import math
from pathlib import Path
import re
from warnings import catch_warnings, filterwarnings
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

SEASONS=(1974,1977,1980,1983)
LEAGUES=('AL','NL')
SCOPE_SHA='8c4714218e0d00e1a4ea43f19dfefd54205ab88f1587b7b3d32756af2a8ecb8d'
RECEIPT_SHA='f5b6af266a68a5cfec050da877509be6d1426359aca42402958c5b617c29862f'
CREDIT='The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".'
TARGET=12
MATCHED=8
LEAGUE_FLOOR=4
BAND=(0,1,2)
ASCII_SCORE=re.compile(r'(?:[0-9]|\([0-9]{2,}\))+x?\Z')
PARTS=re.compile(r'([0-9]|\([0-9]{2,}\))')


def digest(raw):
    return sha256(raw).hexdigest()


def wire(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':')).encode()


def pinned(path,expected):
    raw=path.read_bytes()
    if digest(raw)!=expected:
        raise ValueError('A public source, schema, or code pin differs')
    return raw


def zip_member(raw,expected,budget):
    with ZipFile(BytesIO(raw)) as zipped:
        members=zipped.infolist()
        if len(members)!=1 or members[0].filename!=expected or not 0<members[0].file_size<=budget:
            raise ValueError('Unexpected exclusive bounded publisher member')
        with zipped.open(members[0]) as content:
            unpacked=content.read(members[0].file_size+1)
    if len(unpacked)!=members[0].file_size:
        raise ValueError('Unexpected decompressed size')
    return unpacked


def load_sources(folder):
    manifest=json.loads(pinned(folder/'source-receipt.json',RECEIPT_SHA))
    if manifest['seasons']!=list(SEASONS) or manifest['credit']!=CREDIT:
        raise ValueError('Unexpected fixed season or original source credit')
    source_data={}
    for name,spec in (manifest['archives']|manifest['documents']).items():
        raw=pinned(folder/name,spec['sha256'])
        if len(raw)!=spec['bytes']:
            raise ValueError('Input is not the publisher-recorded byte length')
        source_data[name]=raw
    if sum(map(len,source_data.values()))!=manifest['archive_and_document_payload_bytes'] or sum(map(len,source_data.values()))>5_000_000:
        raise ValueError('Publisher transfer cap exceeded')
    if CREDIT not in re.sub(r'\s+',' ',source_data['index.html'].decode('utf-8')):
        raise ValueError('Missing original prominent publisher credit')
    reserve=20_000_000
    team_csv=zip_member(source_data['teams.zip'],'teams.csv',reserve)
    reserve-=len(team_csv)
    games={}
    for year in SEASONS:
        name=f'gl{year}'
        games[year]=zip_member(source_data[f'{name}.zip'],f'{name}.txt',reserve)
        reserve-=len(games[year])
    return team_csv,games


def team_registry(raw):
    labels=('TEAM','LEAGUE','CITY','NICKNAME','FIRST','LAST')
    source=csv.DictReader(raw.decode('utf-8-sig').splitlines())
    if tuple(source.fieldnames)!=labels:
        raise ValueError('Publisher team registry shape changed')
    year_codes={}
    for row in source:
        code=row['TEAM']
        league=row['LEAGUE']
        if set(league.split(';')) == {'AL','NL'} and code in ('HOU','MIL'):
            # The publisher chronology puts Milwaukee's move in 1998 and MLB puts Houston's in 2013.
            league={'HOU':'NL','MIL':'AL'}[code]
        if league not in LEAGUES:
            continue
        from_year,to_year=int(row['FIRST']),int(row['LAST'])
        club=(code,league)
        identity=(row['CITY'],row['NICKNAME'])
        for year in SEASONS:
            if from_year<=year<=to_year:
                if (year,*club) in year_codes or not all(identity):
                    raise ValueError('Team code ambiguous within a locked season')
                year_codes[year,*club]=identity
    canonical={}
    for (year,code,league),identity in year_codes.items():
        pair=(league,*identity)
        if pair in canonical and canonical[pair]!=code:
            raise ValueError('Franchise aliases require separate versioned family resolution')
        canonical[pair]=code
    return year_codes


def parse_line_regexp(s):
    if not ASCII_SCORE.fullmatch(s):
        raise ValueError('Malformed inning line score')
    return sum(int(field.strip('()')) for field in PARTS.findall(s))


def parse_line_fsm(s):
    """Second reduction, follows a character stream independently of regexp tokenization."""
    total,i,innings=0,0,0
    while i<len(s):
        symbol=s[i]
        if symbol=='x' and i==len(s)-1 and innings:
            return total
        if '0'<=symbol<='9':
            total+=ord(symbol)-48
            innings+=1
            i+=1
            continue
        if symbol!='(':
            raise ValueError('Invalid inning sequence')
        i+=1
        start,value=i,0
        while i<len(s) and '0'<=s[i]<='9':
            value=10*value+ord(s[i])-48
            i+=1
        if i-start<2 or i==len(s) or s[i]!=')':
            raise ValueError('Invalid extra-length inning score')
        total+=value
        innings+=1
        i+=1
    if not innings:
        raise ValueError('Empty inning line score')
    return total


@dataclass(frozen=True,order=True)
class Event:
    season:int
    game_date:str
    park:str
    away:str
    home:str
    league:str
    margin_bin:int
    direction_first:int
    direction_second:int

    @property
    def reversed(self):
        return self.direction_first!=self.direction_second

    @property
    def family(self):
        return tuple(sorted((self.away,self.home)))

    @property
    def date_park(self):
        return self.game_date,self.park

    @property
    def match_stratum(self):
        return self.season,self.league,self.margin_bin

    @property
    def opaque(self):
        return digest(wire(('kam-retrosheet-doubleheader-v1',self.game_date,self.park,self.away,self.home)))


def collect(raw,year,registry):
    source=csv.reader(raw.decode('utf-8-sig').splitlines(),strict=True)
    by_day=defaultdict(list)
    ids=set()
    clubs=set()
    for row in source:
        if len(row)!=161 or date.fromisoformat(row[0]).year!=year:
            raise ValueError('Publisher game shape/year differs')
        native=row[0],row[6],row[1]
        if native in ids:
            raise ValueError('Duplicate source native game ID')
        ids.add(native)
        if row[3]==row[6] or row[1] not in ('0','1','2','3','A','B'):
            raise ValueError('Unexpected club encoding or competing team identity')
        for fields in ((3,4),(6,7)):
            club=(year,*(row[i] for i in fields))
            if club not in registry:
                raise ValueError('Source team code lacks effective-year registry row')
            clubs.add(club[1])
        by_day[row[0],row[3],row[6]].append(row)
    events=[]
    counts=Counter(total_game_records=len(ids),club_codes=len(clubs),same_teams_same_date_groups_with_nonzero_slot=0,
                   strict_geometry_groups=0,verified_game_signs=0,slot_or_group_shape_excluded=0,
                   site_or_league_excluded=0,acquisition_not_complete=0,suspension_forfeit_or_protest_excluded=0,
                   absent_or_tied_final_excluded=0,line_score_excluded=0,line_oracle_disagreements=0)
    for (day,away,home),rows in by_day.items():
        if all(row[1]=='0' for row in rows):
            continue
        counts['same_teams_same_date_groups_with_nonzero_slot']+=1
        if sorted(row[1] for row in rows)!=['1','2']:
            counts['slot_or_group_shape_excluded']+=1
            continue
        first,second=sorted(rows,key=lambda row:row[1])
        if not first[16] or first[16]!=second[16] or len({first[4],first[7],second[4],second[7]})!=1 or first[4] not in LEAGUES:
            counts['site_or_league_excluded']+=1
            continue
        counts['strict_geometry_groups']+=1
        if any(row[160]!='Y' for row in (first,second)):
            counts['acquisition_not_complete']+=1
            continue
        if any(row[i] for row in (first,second) for i in (13,14,15)):
            counts['suspension_forfeit_or_protest_excluded']+=1
            continue
        outcome=[]
        for row in (first,second):
            if not all(re.fullmatch(r'[0-9]+',row[i]) for i in (9,10)) or int(row[9])==int(row[10]):
                counts['absent_or_tied_final_excluded']+=1
                break
            totals=tuple(int(row[i]) for i in (9,10))
            try:
                a=tuple(parse_line_regexp(row[i]) for i in (19,20))
                b=tuple(parse_line_fsm(row[i]) for i in (19,20))
            except ValueError:
                counts['line_score_excluded']+=1
                break
            if a!=b:
                raise AssertionError('Independent score parsers disagree')
            if a!=totals or (a[0]>a[1])!=(totals[0]>totals[1]):
                counts['line_oracle_disagreements']+=1
                break
            outcome.append((1 if totals[0]>totals[1] else -1,abs(totals[0]-totals[1])))
        if len(outcome)==2:
            counts['verified_game_signs']+=2
            top_margin=max(margin for _,margin in outcome)
            band=0 if top_margin<=2 else 1 if top_margin<=5 else 2
            events.append(Event(year,day,first[16],away,home,first[4],band,outcome[0][0],outcome[1][0]))
    if len({event.opaque for event in events})!=len(events):
        raise ValueError('Duplicated audited doubleheader key')
    assert counts['strict_geometry_groups']==len(events)+sum(counts[k] for k in ('acquisition_not_complete','suspension_forfeit_or_protest_excluded','absent_or_tied_final_excluded','line_score_excluded','line_oracle_disagreements'))
    return sorted(events),dict(counts)


class Rules:
    def __init__(self,n):
        self.n=n
        self.rows=[]
        self.lo=[]
        self.hi=[]

    def add(self, terms, lo=-math.inf, hi=math.inf):
        self.rows.append(dict(terms))
        self.lo.append(lo)
        self.hi.append(hi)

    def solve(self,cost=None,upper=None):
        triplets=[(i,j,w) for i,cells in enumerate(self.rows) for j,w in cells.items()]
        i,j,w=zip(*triplets) if triplets else ([],[],[])
        sparse=coo_array((np.array(w,dtype=float),(np.array(i,dtype=np.int32),np.array(j,dtype=np.int32))),shape=(len(self.rows),self.n)).tocsc()
        limits=LinearConstraint(sparse,self.lo,self.hi)
        with catch_warnings():
            filterwarnings('ignore',message='Unrecognized options detected.*threads',category=RuntimeWarning)
            solved=milp(np.zeros(self.n) if cost is None else cost,integrality=np.ones(self.n),
                        bounds=Bounds(0,1 if upper is None else upper),constraints=limits,options={'threads':1,'mip_rel_gap':0})
        if solved.status==2:
            return None
        if not solved.success or (solved.mip_gap or 0)>1e-10:
            raise ValueError('Independent exact integer optimization did not conclude')
        rounded=np.rint(solved.x).astype(int)
        values=sparse@rounded
        if np.max(np.abs(solved.x-rounded),initial=0)>1e-5 or not np.all((values>=self.lo)&(values<=self.hi)):
            raise ValueError('Rounded integer witness failed exact inequalities')
        return rounded


def resource_caps(rules,columns):
    groups=defaultdict(set)
    for col,option in enumerate(columns):
        for event in option:
            groups['team',event.family].add(col)
            groups['date',event.date_park].add(col)
    for same in groups.values():
        rules.add(((i,1) for i in sorted(same)),hi=1)


def compact_gate(events,seasons,observe_deficits=False):
    legs=[(year,kind) for year in seasons for kind in ('target','matched',*LEAGUES)]
    n=len(events)
    slacks={leg:n+i for i,leg in enumerate(legs)} if observe_deficits else {}
    rules=Rules(n+len(slacks))
    resource_caps(rules,[(event,) for event in events])
    thresholds={'target':TARGET,'matched':MATCHED,'AL':LEAGUE_FLOOR,'NL':LEAGUE_FLOOR}
    for year,kind in legs:
        test=lambda event: event.reversed if kind=='target' else not event.reversed if kind=='matched' else event.reversed and event.league==kind
        same=[i for i,e in enumerate(events) if e.season==year and test(e)]
        terms={i:1 for i in same}
        if (year,kind) in slacks:
            terms[slacks[year,kind]]=1
        rules.add(terms.items(),lo=thresholds[kind],hi=thresholds[kind] if kind in ('target','matched') else math.inf)
    strata=defaultdict(list)
    for i,event in enumerate(events):
        strata[event.match_stratum].append((i,-1 if event.reversed else 1))
    for members in strata.values():
        rules.add(members,hi=0)
    if observe_deficits:
        cost=np.array([0]*n+[1]*len(slacks),dtype=float)
        upper=np.array([1]*n+[thresholds[kind] for _,kind in legs],dtype=float)
    else:
        ranks={value:i for i,value in enumerate(sorted(event.opaque for event in events),1)}
        cost=np.array([ranks[event.opaque] for event in events],dtype=float)
        upper=None
    x=rules.solve(cost,upper)
    if x is None:
        return None,None
    chosen=tuple(events[i] for i,bit in enumerate(x[:n]) if bit==1)
    return chosen,{f'{year}:{kind}':int(x[i]) for (year,kind),i in slacks.items() if x[i]}


def expanded_gate(events,seasons):
    # Independent graph formulation: one variable per actual eligible matched pair,
    # and one variable for each reversal allowed to remain unmatched.
    left=[event for event in events if event.reversed]
    right=defaultdict(list)
    for event in events:
        if not event.reversed:
            right[event.match_stratum].append(event)
    columns=[(event,) for event in left]
    for a in left:
        columns.extend((a,b) for b in right[a.match_stratum] if a.family!=b.family and a.date_park!=b.date_park)
    rules=Rules(len(columns))
    resource_caps(rules,columns)
    for year in seasons:
        ids=[i for i,c in enumerate(columns) if c[0].season==year]
        rules.add(((i,1) for i in ids),lo=TARGET,hi=TARGET)
        rules.add(((i,1) for i in ids if len(columns[i])==2),lo=MATCHED,hi=MATCHED)
        for league in LEAGUES:
            rules.add(((i,1) for i in ids if columns[i][0].league==league),lo=LEAGUE_FLOOR)
    choice=rules.solve()
    if choice is None:
        return None,len(columns)-len(left)
    return tuple(itertools.chain.from_iterable(col for col,bit in zip(columns,choice,strict=True) if bit)),len(columns)-len(left)


def extract_witness(events,seasons):
    if len({e.family for e in events})!=len(events) or len({e.date_park for e in events})!=len(events):
        raise ValueError('The selected witness reuses a franchise or date and park pair')
    report={}
    opaque={}
    for year in seasons:
        members=[e for e in events if e.season==year]
        targets=[e for e in members if e.reversed]
        sham=[e for e in members if not e.reversed]
        by_league={l:sum(e.league==l for e in targets) for l in LEAGUES}
        if len(targets)!=TARGET or len(sham)!=MATCHED or min(by_league.values())<LEAGUE_FLOOR:
            raise ValueError('The selected witness violates the floor')
        pairing=[]
        for l,band in itertools.product(LEAGUES,BAND):
            left=sorted((e for e in targets if e.league==l and e.margin_bin==band),key=lambda e:e.opaque)
            right=sorted((e for e in sham if e.league==l and e.margin_bin==band),key=lambda e:e.opaque)
            if len(right)>len(left):
                raise ValueError('The selected witness has a sham without defensible match')
            pairing.extend((a.opaque,b.opaque) for a,b in zip(left,right))
        report[year]={'reversals':len(targets),'matched_stable_shams':len(sham),'reversals_by_league':by_league,
                      'game_one_away_wins_among_reversals':sum(e.direction_first==1 for e in targets)}
        opaque[year]={'targets':sorted(e.opaque for e in targets),'pairs':sorted(pairing)}
    return report,digest(wire(opaque))


def alone_capacity(events):
    clans={('f',event.family) for event in events}
    g=nx.Graph()
    g.add_nodes_from(clans,bipartite=0)
    g.add_edges_from((('f',event.family),('d',event.date_park)) for event in events)
    match=nx.algorithms.bipartite.maximum_matching(g,top_nodes=clans)
    return len(match)//2


def audit(args):
    here=Path(__file__).parent
    lock=json.loads((here/'execution-lock.json').read_bytes())
    pinned(here/'PROTOCOL.md',SCOPE_SHA)
    pinned(Path(__file__),lock['qualification_code_sha256'])
    reg_bytes,games=load_sources(args.source)
    registry=team_registry(reg_bytes)
    candidates=[]
    years={}
    for year in SEASONS:
        local, counts=collect(games[year],year,registry)
        candidates.extend(local)
        positive=[e for e in local if e.reversed]
        stable=[e for e in local if not e.reversed]
        chosen,_=compact_gate(local,(year,))
        item={'source_census':counts,'official_train_source_scope':'Retrosheet regular-season games of the locked year',
              'strict_eligible_reversals':len(positive),'strict_eligible_stable':len(stable),'local_fixed_gate_feasible':chosen is not None,
              'pure_reversal_graph_capacity':alone_capacity(positive),'pure_stable_graph_capacity':alone_capacity(stable),
              'reversals_by_league':{l:sum(e.league==l for e in positive) for l in LEAGUES},
              'stable_by_league':{l:sum(e.league==l for e in stable) for l in LEAGUES},
              'decoded_zip_bytes':len(games[year]),'decoded_zip_sha256':digest(games[year])}
        if chosen is None:
            _,item['minimum_sum_of_deficits_witness']=compact_gate(local,(year,),observe_deficits=True)
        years[year]=item
    chosen,_=compact_gate(candidates,SEASONS)
    alternative,num_edges=expanded_gate(candidates,SEASONS)
    if (chosen is None)!=(alternative is None):
        raise AssertionError('Compact and explicit-edge capacity disagree')
    result={'source_manifest_sha256':RECEIPT_SHA,'protocol_sha256':SCOPE_SHA,'tool_lock_sha256':digest((here/'execution-lock.json').read_bytes()),
            'four_season_gate_passed':chosen is not None,'years':years,'matched_edges_in_independent_solver':num_edges,
            'no_reader_or_model_scores':True,'source_decision_only':True,'reference_collects_distinct_games_not_revisions':True,
            'credits':CREDIT,'candidate_reversal_or_stable_records_total':len(candidates),
            'scope_has_shared_individual_franchises_across_matchups':True,'decoded_total_bytes':len(reg_bytes)+sum(map(len,games.values())),
            'team_registry_member_sha256':digest(reg_bytes),'independent_line_score_parsers_agree_on_every_retained_game':True,
            'independent_explicit_edge_solver_agrees':True}
    if chosen is not None:
        result['selected_counts'],result['private_witness_commitment_sha256']=extract_witness(chosen,SEASONS)
        result['independent_solver_counts'],_=extract_witness(alternative,SEASONS)
    else:
        _,result['minimum_total_shortfall_witness']=compact_gate(candidates,SEASONS,observe_deficits=True)
        result['stop_before_reader']=True
    with args.out.open('x') as f:
        f.write(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(digest(args.out.read_bytes()))


def fixture():
    for s,expect in [('00040100x',5),('010000(10)0x',11),('0',0),('000(14)00(12)',26)]:
        assert parse_line_regexp(s)==parse_line_fsm(s)==expect
    for s in ('','(0)','42xx','12x0','(24','1-)','x','(zzz)'):
        for parse in (parse_line_regexp,parse_line_fsm):
            try:
                parse(s)
            except ValueError:
                pass
            else:
                raise AssertionError('Malformed line score not rejected')
    fake=[]
    for league in LEAGUES:
        for i in range(10):
            n=len(fake)
            fake.append(Event(1974,f'day{n}','park',f'away{n}',f'home{n}',league,0,1,-1 if i<6 else 1))
    a,_=compact_gate(fake,(1974,))
    b,_=expanded_gate(fake,(1974,))
    assert a is not None and b is not None
    extract_witness(a,(1974,));extract_witness(b,(1974,))
    cut=fake[1:]
    assert compact_gate(cut,(1974,))[0] is None and expanded_gate(cut,(1974,))[0] is None
    assert compact_gate(cut,(1974,),observe_deficits=True)[1]=={'1974:target':1}
    print('Independent score parsing, known joint capacity and exact floor failure fixtures passed.')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    fixture() if args.fixture else audit(args)
