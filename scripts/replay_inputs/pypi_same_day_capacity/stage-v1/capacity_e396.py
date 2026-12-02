"""Count native same-day time-order and evidence-crowding opportunities."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

K = 8
MIN_PAIRS = 6
MIN_PROJECTS = 4
MIN_STRATA = 2
MIN_YEARS = 2
SIDES = ("changed", "stable")
FRONTIER = ("same-day", "witnessed", "crowded-witnessed", "witnessed-cross-day")


@dataclass(frozen=True)
class Step:
    side: str
    versions: frozenset
    opened: int
    previous: int
    day: int
    witness: str


def side(candidate):
    return "stable" if candidate.label == "stable" else "changed"


def day_of(microseconds, p):
    return microseconds // p.DAY


def year_of(day, p):
    return datetime.fromtimestamp(day * (p.DAY // 1_000_000), tz=timezone.utc).year


def reserved_neighborhood(states, assignments, p):
    by_id = {str(s.version): s.opened for s in states}
    by_time, by_day = defaultdict(set), defaultdict(set)
    for identity, opened in by_id.items():
        by_time[opened].add(identity)
        by_day[day_of(opened,p)].add(identity)
    times = sorted(by_time)
    index = {t:i for i,t in enumerate(times)}
    excluded_versions, excluded_days = set(), set()
    for pair in assignments:
        for transition in pair:
            for identity in transition.versions:
                start = by_id[identity]
                d = day_of(start,p)
                excluded_days.add(d)
                excluded_versions.update(by_day[d])
                near = index[start]
                for clock in times[max(0,near-1):near+2]:
                    excluded_versions.update(by_time[clock])
    return excluded_versions, excluded_days


def first_witnesses(files, state, p):
    rows = [(clock, p.file_type(filename))
            for filename, _, clock, yanked, _ in files[str(state.version)] if not yanked]
    p.checked(bool(rows) and min(x for x,_ in rows) == state.opened, "file-opening-reconstruction")
    classes = defaultdict(list)
    for clock, kind in rows:
        p.checked(kind in {"wheel","sdist"}, "file-class-scope")
        classes[kind].append(clock)
    if set(classes) != {"wheel","sdist"}:
        return None
    return tuple(min(classes[kind]) for kind in ("wheel","sdist"))


def exact_witness(files, before, after, day, p):
    earlier = first_witnesses(files, before, p)
    later = first_witnesses(files, after, p)
    if earlier is None or later is None:
        return "missing-wheel-or-sdist"
    all_clocks = earlier + later
    if any(day_of(t,p) != day for t in all_clocks):
        return "file-class-openings-off-day"
    if len(set(all_clocks)) != 4:
        return "tied-file-class-openings"
    if max(earlier) >= min(later):
        return "crossed-file-class-order"
    return "ordered-four-native-file-clocks"


def classify_steps(states, files, candidates, p, denied=frozenset(), denied_days=frozenset()):
    states_by_identity = {str(s.version): s for s in states}
    steps = []
    for original in candidates:
        opened = original.timestamp
        before, after = sorted((states_by_identity[v] for v in original.versions), key=lambda release: release.opened)
        day = day_of(opened,p)
        if day_of(opened-1,p) != day or day_of(before.opened,p) != day or day_of(after.opened,p) != day:
            continue
        p.checked(before.opened < after.opened == opened and before.status==after.status=="exact",
                  "same-day-opening-order")
        excluded = day in denied_days or bool(original.versions & denied)
        witness = ("E390-neighborhood-reserved" if excluded
                   else exact_witness(files,before,after,day,p))
        steps.append(Step(side(original),original.versions,opened,before.opened,day,witness))
    return steps


def has_witness(step):
    return step.witness == "ordered-four-native-file-clocks"


def pair_roles(name, steps, occupancy, frontier, frame, p):
    same_day = frontier != "witnessed-cross-day"
    witnessed = frontier != "same-day"
    changes = [s for s in steps if s.side == "changed" and (not witnessed or has_witness(s))]
    stable = [s for s in steps if s.side == "stable" and (not witnessed or has_witness(s))]
    limit = frame["source_gate"]["maximum_candidate_edges_per_component"]
    edges = []
    for left in changes:
        for right in stable:
            if (left.day == right.day) != same_day or left.versions & right.versions:
                continue
            if frontier == "crowded-witnessed" and occupancy[left.day] <= K:
                continue
            keys = (sorted(left.versions),sorted(right.versions))
            tie = p.sha(p.canonical(["E396-same-day-pairs-v1",name,keys]))
            score = (abs((left.opened-left.previous)-(right.opened-right.previous)),
                     abs(left.opened-right.opened), tie, keys)
            edges.append((score, left.versions | right.versions, left, right))
            if len(edges) > limit:
                return (), True
    edges.sort(key=lambda e:e[0])
    for i, first in enumerate(edges):
        other = next((e for e in edges[i+1:] if first[1].isdisjoint(e[1])), None)
        if other:
            return ((first[2],first[3]),(other[2],other[3])), False
    return (((edges[0][2],edges[0][3]),) if edges else ()), False


def empty_panel():
    return {
        "considered_projects":0,
        "original_chronology_eligible":Counter(),
        "same_day_before_e390_exclusion":Counter(),
        "blocked_same_day":Counter(),
        "new_same_day_step_counts":Counter(),
        "new_same_day_project_counts":Counter(),
        "witness_outcomes":{label:Counter() for label in SIDES},
        "crowded_day_witnessed_steps":Counter(),
        "maximum_known_active_card_day":0,
        "project_days_active_cards_above_eight":0,
        "pair_frontiers":{key:{"pairs":0,"projects":0,"strata":Counter(),"years":Counter(),
                               "edge_cap_stops":0} for key in FRONTIER},
    }


def add_project(panel, name, stratum, candidates, same, allowed, occupancy, role_day_range, frame, p):
    panel["considered_projects"] += 1
    panel["original_chronology_eligible"].update(map(side,candidates))
    panel["same_day_before_e390_exclusion"].update(s.side for s in same)
    panels = Counter(s.side for s in allowed)
    for label in SIDES:
        panel["blocked_same_day"][label] += sum(s.side == label for s in same)-panels[label]
        panel["new_same_day_step_counts"][label] += panels[label]
        panel["new_same_day_project_counts"][label] += panels[label] > 0
        panel["witness_outcomes"][label].update(s.witness for s in allowed if s.side == label)
        panel["crowded_day_witnessed_steps"][label] += sum(s.side==label and has_witness(s) and occupancy[s.day]>K
                                                          for s in allowed)
    lo, hi = role_day_range
    scope_day_load = [count for day,count in occupancy.items() if lo <= day < hi]
    panel["maximum_known_active_card_day"] = max(panel["maximum_known_active_card_day"], max(scope_day_load,default=0))
    panel["project_days_active_cards_above_eight"] += sum(cnt > K for cnt in scope_day_load)
    for frontier in FRONTIER:
        pairs, cap = pair_roles(name, allowed, occupancy, frontier, frame, p)
        result = panel["pair_frontiers"][frontier]
        result["edge_cap_stops"] += cap
        if pairs:
            result["projects"] += 1
            result["pairs"] += len(pairs)
            result["strata"][stratum] += len(pairs)
            result["years"].update(year_of(changed.day,p) for changed,_ in pairs)


def gate(info):
    return (info["pairs"] >= MIN_PAIRS and info["projects"] >= MIN_PROJECTS
            and len(info["strata"]) >= MIN_STRATA and len(info["years"]) >= MIN_YEARS)


def run_role(role_name, roles, expected, modules, exact_assignment, confirmed_only):
    p, _, _, _, _ = modules
    frame = p.load_frame()
    _, rebuilt, banks = roles[role_name]
    role = frame["roles"][role_name]
    bounded = confirmed_only(frame,role_name,rebuilt,banks,p)
    lo, hi = (day_of(p.utc_us(role[field]),p) for field in ("anchor_start_utc_inclusive","anchor_end_utc_exclusive"))
    strict, diagnostic = empty_panel(), empty_panel()
    prior_projects = prior_pairs = 0
    for member in role["projects"]:
        name = member["name"]
        if name not in banks:
            continue
        states = bounded[name]
        files = banks[name]["cohorts"]
        candidates, _ = p.qualify(states, role, frame)
        try:
            matched = exact_assignment(name,candidates,frame,p)
        except p.SourceStop as stop:
            if str(stop) != "matching-edge-cap":
                raise
            matched = []
        prior_projects += bool(matched)
        prior_pairs += len(matched)
        denied, denied_days = reserved_neighborhood(states,matched,p)
        steps = classify_steps(states,files,candidates,p,denied,denied_days)
        fresh = [s for s in steps if s.witness != "E390-neighborhood-reserved"]
        occupancy = Counter(day_of(s.opened,p) for s in states)
        add_project(diagnostic,name,member["stratum"],candidates,steps,fresh,occupancy,(lo,hi),frame,p)
        if not matched:
            add_project(strict,name,member["stratum"],candidates,steps,fresh,occupancy,(lo,hi),frame,p)
    p.checked(prior_projects == expected["contributing_projects"] and prior_pairs == expected["pairs"]
              and strict["considered_projects"] == len(banks)-prior_projects, "E390-reserved-scope-replay")
    strict["independent_witnessed_source_floor"] = gate(strict["pair_frontiers"]["witnessed"])
    strict["eight_card_natural_challenge_floor"] = gate(strict["pair_frontiers"]["crowded-witnessed"])
    diagnostic["only_event_disjoint"] = True
    return {
        "confirmed_project_count":len(banks),
        "prior_matched_pair_count":prior_pairs,
        "prior_matched_project_count":prior_projects,
        "strict_new_project_count_upper_bound":len(banks)-prior_projects,
        "strict_project_disjoint_panel":strict,
        "event_disjoint_diagnostic":diagnostic,
    }
