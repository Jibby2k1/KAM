"""Aggregate-only clock and typed-identity census for in-memory projected publisher values."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from datetime import date,datetime,timedelta,timezone
import re

from xdr_e299 import Reader,inflate

UTC=timezone.utc
NAME=re.compile(r'[A-Za-z](?:[A-Za-z0-9.]{0,78})[A-Za-z0-9]\Z')
VERSION=re.compile(r'[0-9]{1,9}(?:[.-][0-9]{1,9}){1,15}\Z')
DAY=re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}\Z')
TIME=re.compile(r'(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2})(?::(?P<seconds>[0-9]{2})(?:\.(?P<fraction>[0-9]{1,6}))?)?'
                r'(?: *(?P<zone>Z|UTC|GMT|[+-][0-9]{2}:?[0-9]{2}))?\Z')
CUTS=tuple(datetime(y,m,1,tzinfo=UTC) for y,m in ((2025,1),(2025,7),(2026,1)))
ACTIONS={'publish','archive','remove'}
STATUSES=('explicit_offset','civil_no_offset','invalid_or_missing')


def missing(value):
    return value is None or value==''


def version_num(value):
    if missing(value) or not VERSION.fullmatch(value):
        return None
    vals=[int(x) for x in re.split('[.-]',value)]
    while vals and not vals[-1]:
        vals.pop()
    return tuple(vals)


def calendar_date(value):
    if missing(value) or not DAY.fullmatch(value):
        return None
    try:
        date_=date.fromisoformat(value)
    except ValueError:
        return None
    return date_ if 1900<=date_.year<=2099 else None


@dataclass(frozen=True)
class Clock:
    status: str
    lower: datetime
    upper: datetime
    precision: str


def clock(datestr,timestr):
    day=calendar_date(datestr)
    tm=None if missing(timestr) else TIME.fullmatch(timestr)
    if day is None or tm is None:
        return None
    try:
        secs=tm['seconds']
        frac=tm['fraction']
        local=datetime(day.year,day.month,day.day,int(tm['hour']),int(tm['minute']),
                       int(secs or 0),int((frac or '').ljust(6,'0')),tzinfo=UTC)
    except ValueError:
        return None
    gap=timedelta(seconds=60,microseconds=-1) if secs is None else timedelta(0)
    zone=tm['zone']
    prec='minute' if secs is None else 'second_or_finer'
    if zone is None:
        return Clock(STATUSES[1],local-timedelta(hours=14),local+timedelta(hours=12)+gap,prec)
    offset=timedelta(0)
    if zone not in ('Z','UTC','GMT'):
        hhmm=zone[1:].replace(':','')
        h,m=int(hhmm[:2]),int(hhmm[2:])
        if m>=60:
            return None
        offset=timedelta(hours=h,minutes=m)*(1 if zone[0]=='+' else -1)
        if not timedelta(hours=-12)<=offset<=timedelta(hours=14):
            return None
    return Clock(STATUSES[0],local-offset,local-offset+gap,prec)


def relation(stamp,cutoff):
    if stamp.upper<=cutoff:
        return 'definitely_at_or_before'
    if stamp.lower>cutoff:
        return 'definitely_after'
    return 'intersects_uncertain_boundary'


def window_kind(stamp,early,late):
    if stamp.lower>early and stamp.upper<=late:
        return 'definitely_inside'
    if stamp.upper<=early or stamp.lower>late:
        return 'definitely_outside'
    return 'potential_only'


def range_month(values):
    if not values:
        return None
    return sorted(values)[0],sorted(values)[-1]


def census(rows):
    action_counts=Counter()
    years=Counter()
    publish_years=Counter()
    months=set()
    pub_months=set()
    all_clocks=Counter()
    pub_clocks=Counter()
    typed_clocks=Counter()
    precision=Counter()
    published=Counter()
    numeric=defaultdict(lambda:defaultdict(set))
    exact_mentions=defaultdict(Counter)
    cut_rows={c.date().isoformat():Counter() for c in CUTS}
    cut_by_clock={c.date().isoformat():defaultdict(Counter) for c in CUTS}
    windows={}
    count=0
    for a,b in zip(CUTS[:-1],CUTS[1:],strict=True):
        windows[a.date().isoformat()+'/'+b.date().isoformat()]=(Counter(),set())
    for d,t,action,package,version in rows:
        count+=1
        event=action if action in ACTIONS else 'other_or_missing'
        action_counts[event]+=1
        when=calendar_date(d)
        if when:
            years[str(when.year)]+=1
            months.add(when.isoformat()[:7])
        stamp=clock(d,t)
        mode=stamp.status if stamp else STATUSES[2]
        all_clocks[mode]+=1
        if event!='publish':
            continue
        pub_clocks[mode]+=1
        if when:
            publish_years[str(when.year)]+=1
            pub_months.add(when.isoformat()[:7])
        if stamp:
            precision[stamp.precision]+=1
        raw_rank=version_num(version)
        package_valid=not missing(package) and bool(NAME.fullmatch(package))
        if not package_valid:
            published['missing_package_rows' if missing(package) else 'invalid_package_rows']+=1
        if raw_rank is None:
            published['missing_version_rows' if missing(version) else 'invalid_version_rows']+=1
        if not package_valid or raw_rank is None:
            published['invalid_package_or_version_rows']+=1
            continue
        published['direct_typed_identity_rows']+=1
        typed_clocks[mode]+=1
        numeric[package][raw_rank].add(version)
        typed_key=(package,version)
        if stamp is None:
            # Keep presence and shape even without a usable clock, and never fill it.
            exact_mentions[typed_key][None]+=1
            continue
        exact_mentions[typed_key][stamp]+=1
        for c in CUTS:
            key=c.date().isoformat()
            status=relation(stamp,c)
            cut_rows[key][status]+=1
            cut_by_clock[key][mode][status]+=1
        for a,b in zip(CUTS[:-1],CUTS[1:],strict=True):
            key=a.date().isoformat()+'/'+b.date().isoformat()
            totals,owners=windows[key]
            loc=window_kind(stamp,a,b)
            totals[loc]+=1
            if loc=='definitely_inside':
                owners.add(package)
    exact_repeats=conflicting_versions=versions_without_clock=versions_with_mixed_validity=0
    known_distinct=versions_single_observed_clock=0
    for times in exact_mentions.values():
        good=[repeats for s,repeats in times.items() if s is not None]
        known_distinct+=bool(good)
        versions_single_observed_clock+=len(good)==1
        conflicting_versions+=len(good)>1
        versions_without_clock+=not good
        versions_with_mixed_validity+=bool(good and times.get(None))
        exact_repeats+=sum(repeats-1 for repeats in good)
    collisions=sum(len(alias)>1 for vmap in numeric.values() for alias in vmap.values())
    return {'rows':count,'action_counts':action_counts,'valid_calendar_year_counts':years,'calendar_month_extent':range_month(months),
            'publish_calendar_year_counts':publish_years,'publish_calendar_month_extent':range_month(pub_months),
            'native_clock_states_all_rows':all_clocks,'native_clock_states_publish_rows':pub_clocks,
            'native_clock_states_direct_typed_publish':typed_clocks,'native_clock_precision_publish_rows':precision,
            'publish_identity_counts':published,'distinct_typed_publish_packages':len(numeric),
            'distinct_raw_typed_publish_package_versions':len(exact_mentions),
            'typed_packages_with_two_or_more_numeric_versions':sum(len(v)>=2 for v in numeric.values()),
            'typed_packages_with_three_or_more_numeric_versions':sum(len(v)>=3 for v in numeric.values()),
            'numeric_version_keys_with_multiple_raw_spellings':collisions,
            'typed_raw_versions_with_any_usable_observed_clock':known_distinct,
            'typed_raw_versions_with_one_distinct_usable_observation':versions_single_observed_clock,
            'typed_raw_versions_with_multiple_distinct_usable_clock_observations':conflicting_versions,
            'typed_raw_versions_all_clocks_missing_or_invalid':versions_without_clock,
            'typed_raw_versions_with_both_valid_and_invalid_clocks':versions_with_mixed_validity,
            'typed_publish_rows_repeating_exact_usable_observation':exact_repeats,
            'eligible_event_clock_bounds_by_cutoff':cut_rows,'event_clock_bounds_by_native_clock_type':cut_by_clock,
            'publish_inside_2025_windows':{k:{'row_counts':val[0],'typed_packages_with_any_definite_inside_row':len(val[1])}
                                          for k,val in windows.items()},
            'earliest_possible_civil_utc_offset_hours':-12,'latest_possible_civil_utc_offset_hours':14,
            'publisher_timezone_certified_for_civil_fields':False,
            'independent_reported_consumer_civil_timezone':'Europe/Vienna',
            'retained_current_or_archive_roster_reconciled':False,'qualified_cutoff_pairs':0}


def project(raw):
    payload,compression=inflate(raw)
    reader=Reader(payload)
    schema=reader.layout()
    result=census(reader.projected_rows(schema))
    result.update({'compression':compression,'serialized_r_table_kind':schema.kind,'r_xdr_format_version':schema.version,
                   'decoded_rds_bytes':len(payload),'native_columns_count':len(schema.names),
                   'required_fields':sorted(('Date','Time','Action','Package','Version')),
                   'user_column_present_and_skipped_without_decoding':'User' in schema.names,
                   'source_cell_bytes_or_rows_materialized_to_disk':0,'unapproved_column_values_decoded':0})
    return result
