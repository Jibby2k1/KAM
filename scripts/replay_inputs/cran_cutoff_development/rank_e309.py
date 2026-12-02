"""Read sealed development reader only. Commit exact fixed-rank predictions before score."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from dataclasses import dataclass
from datetime import datetime,timedelta
from math import log
from pathlib import Path
import re

import prepare_e309 as opt
from action_census_e299 import NAME,version_num

METHODS=('global_hash','package_name_hash','bm25_literal','typed_package_cutoff')
FULL=('typed_numeric','typed_independent','typed_latest_time','cutoff_blind_numeric',
      'civil_as_utc_numeric','unfiltered_latest_time')
BUDGETS=(4,8,16)
PRIMARY=8
TERMS=re.compile(r'[a-z0-9]+')


@dataclass(frozen=True)
class Record:
    ref: str
    package: str
    version: str
    rank: tuple
    lower: datetime
    upper: datetime

    def line(self):
        return f'Package {self.package} | Version {self.version} | Publication lower {self.lower.isoformat()} | Publication upper {self.upper.isoformat()}'


def timestamp(s):
    d=datetime.fromisoformat(s)
    opt.need(d.utcoffset()==timedelta(0) and d.isoformat()==s,'explicit canonical UTC boundary changed')
    return d


def bank_from(rows):
    records=[]
    seen=set()
    for r in rows:
        opt.need(set(r)=={'row_id','package','version','lower','upper'} and NAME.fullmatch(r['package']) and
                 r['row_id']==opt.key(opt.DISCRIMINATOR,r['package'],r['version']) and r['row_id'] not in seen,
                 'native role row shape, duplicates or hash mismatch')
        rank=version_num(r['version'])
        lo,hi=(timestamp(r[k]) for k in ('lower','upper'))
        opt.need(rank is not None and lo<=hi and hi-lo==timedelta(hours=26),'raw rank or native bound interval changed')
        records.append(Record(r['row_id'],r['package'],r['version'],rank,lo,hi))
        seen.add(r['row_id'])
    opt.need(records==sorted(records,key=stable_order),'opaque bank order changed')
    return records


def query_text(q):
    return ('In the fixed retained collection, what is the highest numeric R version for package '
            f'{q["package"]} with recorded publication at or before {q["cutoff"]} UTC?')


def safe_reader(data):
    opt.need(data['study']==opt.STUDY and data['role']=='development' and len(data['bank'])==opt.N and
             len(data['queries'])==opt.QUERIES,'expected development reader with full original bank')
    bank=bank_from(data['bank'])
    qs=data['queries']
    named_bank={r.package for r in bank}
    opt.need(len(named_bank)==32 and len({r.ref for r in bank})==len({(r.package,r.rank) for r in bank})==len(bank)
             and [q['query_id'] for q in qs]==sorted({q['query_id'] for q in qs}) and
             len({q['case_id'] for q in qs})==opt.CASES,'unbalanced or malformed source bank and query set')
    group=defaultdict(list)
    for q in qs:
        opt.need(set(q)=={'query_id','case_id','package','cutoff','endpoint'} and q['package'] in named_bank and
                 type(q['endpoint']) is int and q['endpoint'] in (0,1) and
                 timestamp(q['cutoff'])==opt.CUTS[q['endpoint']] and
                 q['case_id']==opt.key('paired-family',q['package']) and
                 q['query_id']==opt.key('independent-endpoint-order',q['case_id'],q['endpoint']),
                 'query leaks or role, package and cutoff identity changed')
        group[q['case_id']].append(q['endpoint'])
    opt.need(all(sorted(v)==[0,1] for v in group.values()),'matched pair endpoints must each be present')
    return bank,qs


def stable_order(row):
    return opt.key('published-row-hash',row.ref),row.ref


def verdict(row,reason):
    return {'predicted_row_id':None if row is None else row.ref,'reason':reason}


def numeric(rows,cut):
    if len({r.rank for r in rows})!=len(rows):
        return verdict(None,'ambiguous_raw_rank')
    maybe=max((r for r in rows if r.lower<=cut),key=lambda r:r.rank,default=None)
    known=max((r for r in rows if r.upper<=cut),key=lambda r:r.rank,default=None)
    if maybe is None or known is None:
        return verdict(None,'no_possible' if maybe is None else 'no_definite')
    if maybe!=known:
        return verdict(None,'higher_possible_version')
    return verdict(known,'exact_numeric')


def independent(rows,cut):
    order=sorted(rows,key=lambda r:r.rank,reverse=True)
    if any(a.rank==b.rank for a,b in zip(order,order[1:])):
        return verdict(None,'ambiguous_raw_rank')
    for row in order:
        if row.lower<=cut:
            return verdict(row if row.upper<=cut else None,'exact_numeric' if row.upper<=cut else 'first_possible_not_definite')
    return verdict(None,'no_possible')


def latest(rows,cut):
    possible=[r for r in rows if r.lower<=cut]
    best=max((r for r in possible if r.upper<=cut),key=lambda r:(r.lower,r.ref),default=None)
    if best is None:
        return {**verdict(None,'no_definite' if possible else 'no_possible'),
                'interval_overlap':False,'interval_overlap_competitors':0,
                'exact_tie_competitors':0,'later_uncertain_competitors':0}
    others=[r for r in possible if r.ref!=best.ref and r.upper>=best.lower]
    ties=sum(r.lower==r.upper==best.lower==best.upper for r in others)
    overlap=sum(r.lower<=best.upper for r in others)-ties
    uncertain=sum(r.lower>best.upper for r in others)
    opt.need(ties+overlap+uncertain==len(others),'interval ambiguity partition changed')
    reason='admissible_intervals_overlap' if overlap else 'exact_point_tie' if ties else 'strictly_later_possible' if uncertain else 'exact_latest'
    return {**verdict(None if others else best,reason),'interval_overlap':bool(overlap),
            'interval_overlap_competitors':overlap,'exact_tie_competitors':ties,
            'later_uncertain_competitors':uncertain}


def cutoff_blind(rows):
    return verdict(max(rows,key=lambda r:r.rank,default=None),'maximum_ignoring_cutoff')


def point_utc(rows,cut):
    eligible=(r for r in rows if r.lower+timedelta(hours=14)<=cut)
    return verdict(max(eligible,key=lambda r:r.rank,default=None),'civil_clock_as_utc_diagnostic')


def tokens(text):
    return TERMS.findall(text.lower())


class BM25:
    def __init__(self,bank):
        self.bank=bank
        self.terms=[Counter(tokens(r.line())) for r in bank]
        self.lengths=[sum(x.values()) for x in self.terms]
        self.avg=sum(self.lengths)/len(bank)
        df=Counter()
        for row in self.terms:
            df.update(row.keys())
        self.idf={t:log(1+(len(bank)-n+0.5)/(n+0.5)) for t,n in df.items()}

    def rank(self,query):
        q=Counter(tokens(query_text(query)))
        def score(i):
            terms=self.terms[i]
            z=1.2*(1-.75+.75*self.lengths[i]/self.avg)
            return sum(n*self.idf[t]*2.2*terms[t]/(terms[t]+z) for t,n in q.items() if terms[t])
        order=sorted(range(len(self.bank)),key=lambda i:(-score(i),stable_order(self.bank[i])))
        return [self.bank[i] for i in order]


def rank_one(bank,bm25,q):
    p=q['package']
    cut=timestamp(q['cutoff'])
    own=[r for r in bank if r.package==p]
    rest=[r for r in bank if r.package!=p]
    complete={'typed_numeric':numeric(own,cut),'typed_independent':independent(own,cut),
              'typed_latest_time':latest(own,cut),'cutoff_blind_numeric':cutoff_blind(own),
              'civil_as_utc_numeric':point_utc(own,cut),'unfiltered_latest_time':latest(bank,cut)}
    opt.need(complete['typed_numeric']['predicted_row_id']==complete['typed_independent']['predicted_row_id'],
             'independent full typed decisions disagree')
    rank_own=sorted(own,key=lambda r:r.rank,reverse=True)
    rank_own.sort(key=lambda r:r.upper>cut)
    selections=(bank,own+rest,bm25.rank(q),rank_own+rest)
    result={}
    for name,rows in zip(METHODS,selections,strict=True):
        opt.need(len(rows)==len({r.ref for r in rows})==len(bank),'candidate ranking does not reorder same native set')
        upper=rows[:max(BUDGETS)]
        abbreviated={}
        for k in BUDGETS:
            subset=[r for r in upper[:k] if r.package==p]
            abbreviated[str(k)]=numeric(subset,cut)
        result[name]={'ranked_top16':list(r.ref for r in upper),'typed_outputs':abbreviated}
    return {'query_id':q['query_id'],'full':complete,'retrieval':result}


def run_reader(data):
    bank,qs=safe_reader(data)
    bm25=BM25(bank)
    rows=[rank_one(bank,bm25,q) for q in qs]
    byquery={q['query_id']:q for q in qs}
    family=defaultdict(list)
    for row in rows:
        family[byquery[row['query_id']]['case_id']].append(row['retrieval']['package_name_hash']['ranked_top16'])
    opt.need(all(len(x)==2 and x[0]==x[1] for x in family.values()),'package-name/hash affected by cutoff')
    # Check carrier invariance with a reversed input under the source's fixed hash canonicalization.
    reversed_canonical=sorted(reversed(bank),key=stable_order)
    opt.need(bank==reversed_canonical and rows==[rank_one(reversed_canonical,bm25,q) for q in qs],
             'candidate or exact readings depend on physical carrier input order')
    return rows


def main():
    p=ArgumentParser(description=__doc__)
    for a in ('source','output'):
        p.add_argument('--'+a,type=Path,required=True)
    p.add_argument('--source-sha256',required=True)
    a=p.parse_args()
    opt.pins()
    opt.private(a.output.parent)
    opt.need(not a.output.exists(),'fresh ranking release directory needed')
    source=opt.read(a.source/'source-safe.json',a.source_sha256)
    opt.need(source['status']=='development_native_roles_sealed' and source['role']=='development' and
             source['study']==opt.STUDY and source['bank_native_rows']==opt.N and
             source['paired_cases']==opt.CASES and source['approval_scope_sha256']==opt.SCOPE,
             'ranker has wrong approved development scope')
    read=opt.read(a.source/'reader'/'roles.json',source['reader_sha256'])
    ranked=run_reader(read)
    a.output.mkdir(mode=0o700)
    commit=opt.save(a.output/'rankings-private.json',{'study':opt.STUDY,'role':'development','predictions':ranked})
    receipt={'study':opt.STUDY,'role':'development','status':'candidate_rankings_frozen_before_truth_join',
             'source_receipt_sha256':a.source_sha256,'reader_wire_sha256':source['reader_sha256'],'rank_commit_sha256':commit,
             'retrieval_arms':METHODS,'full_arms':FULL,'exact_physical_budgets':BUDGETS,'primary_budget':PRIMARY,
             'endpoints':len(ranked),'readable_corpus_records_per_endpoint':opt.N,'held_or_scorer_role_file_reads':0}
    identity=opt.save(a.output/'ranking-safe.json',receipt)
    print(opt.pack({'status':receipt['status'],'receipt_sha256':identity}).decode(),end='')


if __name__=='__main__':
    main()
