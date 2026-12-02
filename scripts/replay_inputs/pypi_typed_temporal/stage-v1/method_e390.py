"""Deterministic, evidence-budget-matched routing for E390."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from math import log1p
import random
import re

METHODS = ("typed-time", "lexical-bm25", "calendar-recency", "cutoff-blind-recency")
K = 8
MALFORMED = "2032-02-30T12:00:00.000000Z"
LEXICAL = re.compile(r"[a-z]+|[0-9]+")
ENDPOINT_METRICS = ("support-retrieved", "version-exact", "literal-exact", "joint-exact", "covered", "false-abstain")
CONTROL_METRICS = ("correct-abstention", "false-answer", "reason-exact", "witness-present", "witness-eligible")


@dataclass(frozen=True)
class Card:
    version: str
    opening: int | None
    latest: int | None
    active: int
    yanked: int
    literals: tuple


@dataclass(frozen=True)
class Evaluation:
    cutoff: str
    expected_status: str
    answer: tuple | None
    witnesses: tuple
    card_set: tuple
    control: str | None = None


def utc(us):
    sec, micro = divmod(us, 1_000_000)
    return datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{micro:06d}Z"


def cards_from_prefix(prefix):
    cards = []
    for version, files in sorted(prefix["cohorts"].items()):
        active = [row for row in files if not row[3]]
        times = [row[2] for row in active]
        literals = tuple(sorted({row[4] for row in active}, key=lambda value: (value is not None, value or "")))
        cards.append(Card(version, min(times, default=None), max(times, default=None),
                          len(active), len(files)-len(active), literals))
    return tuple(cards)


def document(name, card, p):
    a, z = (utc(stamp) if stamp is not None else "unknown" for stamp in (card.opening, card.latest))
    return (f"Project {name}. Release {card.version}. Earliest retained active upload UTC {a}. "
            f"Latest retained active upload UTC {z}. Active distribution files {card.active}. "
            f"Yanked distribution files {card.yanked}. Exact Requires-Python declarations "
            + p.canonical(card.literals).decode("ascii") + ".")


def query(name, cutoff):
    return (f"For {name}, which retained release is latest as of UTC {cutoff}, inclusive, "
            "and what exact Requires-Python declaration does it carry?")


def tokenize(value):
    return LEXICAL.findall(value.lower())


def lexical_scores(text, documents):
    query_set = sorted(set(tokenize(text)))
    counts = [Counter(tokenize(doc)) for doc in documents]
    lengths = [sum(row.values()) for row in counts]
    n = len(counts)
    average = sum(lengths) / n if n else 1
    idf = {}
    for token in query_set:
        df = sum(row[token] > 0 for row in counts)
        idf[token] = log1p((n-df+0.5)/(df+0.5))
    return [sum(idf[token] * terms[token] * 2.2 /
                (terms[token] + 1.2*(0.25 + 0.75*length/average))
                for token in query_set if terms[token])
            for terms, length in zip(counts, lengths, strict=True)]


def key(p, domain, name, value):
    return p.sha(p.canonical([domain, name, value]))


def routed(method, name, cutoff, cards, p):
    if method not in METHODS:
        raise ValueError("routing-method")
    fixed = [key(p, "E390-shared-card-order-v1", name, card.version) for card in cards]
    lexical = (lexical_scores(query(name, utc(cutoff)), [document(name, card, p) for card in cards])
               if method in {"lexical-bm25", "calendar-recency"} else [0.0] * len(cards))
    base_day = cutoff // p.DAY
    def rank(index):
        c, tie, bm = cards[index], fixed[index], lexical[index]
        if method == "lexical-bm25":
            return -bm, tie
        if method == "typed-time":
            if c.active and c.opening is None:
                return 0, 0, tie
            if c.active and c.opening <= cutoff:
                return 1, -c.opening, tie
            return 2, 0, tie
        known = c.active and c.opening is not None
        if method == "calendar-recency":
            if known and c.opening // p.DAY <= base_day:
                return 0, -(c.opening // p.DAY), -bm, tie
            return 1, 0, -bm, tie
        if known:
            return 0, -c.opening, tie
        return 1, 0, tie
    ordered = sorted(range(len(cards)), key=rank)
    return tuple(cards[i] for i in ordered[:K])


def resolve(cards, cutoff, frame, probes, p):
    if any(c.active and c.opening is None for c in cards):
        return "unknown-opening-clock", None, None
    eligible = [c for c in cards if c.active and c.opening <= cutoff]
    if not eligible:
        return "no-retained-support", None, None
    latest = max(c.opening for c in eligible)
    leaders = [c for c in eligible if c.opening == latest]
    if len(leaders) != 1:
        return "equal-release-clock", None, None
    card = leaders[0]
    if card.yanked:
        return "mixed-yank", card.version, None
    if card.latest - card.opening > frame["clock"]["maximum_file_cohort_span_us"]:
        return "long-file-cohort", card.version, None
    if None in card.literals:
        return "missing-requirement", card.version, None
    if any(p.requirement_mask(item, probes) is None for item in card.literals):
        return "invalid-requirement", card.version, None
    if len(card.literals) != 1:
        return "file-literal-disagreement", card.version, None
    return "exact", card.version, card.literals[0]


def assignments(name, candidates, frame, p):
    gate, clock = frame["source_gate"], frame["clock"]
    stable = [candidate for candidate in candidates if candidate.label == "stable"]
    changed = [candidate for candidate in candidates if candidate.label != "stable"]
    edges = []
    for left in changed:
        for right in stable:
            bins = abs(p.cadence_bin(left.gap) - p.cadence_bin(right.gap))
            distance = abs(left.timestamp - right.timestamp)
            if (left.versions & right.versions or distance > clock["maximum_anchor_separation_us"]
                    or bins > gate["maximum_cadence_bin_distance"]):
                continue
            keys = (sorted(left.versions), sorted(right.versions))
            token = p.sha(p.canonical(["E383-v1", name, keys]))
            score = (left.bump != right.bump, left.topology != right.topology, bins,
                     abs(left.gap-right.gap), distance, token, keys)
            edges.append((score, left.versions | right.versions, left, right))
            p.checked(len(edges) <= gate["maximum_candidate_edges_per_component"], "matching-edge-cap")
    edges.sort(key=lambda edge: edge[0])
    chosen = []
    for index, first in enumerate(edges):
        other = next((edge for edge in edges[index+1:] if first[1].isdisjoint(edge[1])), None)
        if other:
            chosen = [(first[2], first[3]), (other[2], other[3])]
            break
    if not chosen and edges:
        chosen = [(edges[0][2], edges[0][3])]
    p.checked([pair[0].timestamp for pair in chosen] == p.match_changes(name, candidates, frame),
              "inherited-matched-anchor-replay")
    return chosen


def emitted_endpoint(cards, states, cutoff, frame, probes, p):
    status, state = p.at(states, cutoff)
    p.checked(status == "exact" and state is not None, "frozen-anchor-unanswerable")
    answer = str(state.version), state.literal
    p.checked(resolve(cards, cutoff, frame, probes, p) == ("exact", *answer),
              "complete-bank-disagrees-with-source")
    return Evaluation(utc(cutoff), "exact", answer, (answer[0],), cards)


def controls(name, cards, states, selected, frame, probes, p):
    opens = [s.opened for s in states]
    earliest = min(opens)
    found = [Evaluation(utc(earliest-1), "no-retained-support", None, (), cards, "natural-before-first")]
    unknown = [s for s in states if s.status != "exact" and p.at(states, s.opened)[1] == s]
    if unknown:
        state = min(unknown, key=lambda s: key(p, "E390-native-unresolved-v1", name, str(s.version)))
        found.append(Evaluation(utc(state.opened), state.status, None, (str(state.version),), cards,
                                "natural-unresolved-declaration"))
    found.append(Evaluation(MALFORMED, "malformed-query-clock", None, (), cards, "generated-bad-cutoff"))
    chosen = min(a.timestamp for a, _ in selected) - 1
    support = emitted_endpoint(cards, states, chosen, frame, probes, p).answer[0]
    by_version = {c.version: c for c in cards}
    best = by_version[support]
    possible = [s for s in states if s.opened > chosen and s.status == "exact"]
    p.checked(bool(possible), "synthetic-witness-unavailable")
    future = str(min(possible, key=lambda s: key(p, "E390-future-witness-v1", name, str(s.version))).version)
    hit = by_version[future]
    missing = replace(hit, opening=None)
    equal = replace(hit, opening=best.opening, latest=best.opening + hit.latest - hit.opening)

    def switched(other):
        return tuple(other if c.version == other.version else c for c in cards)

    found += [Evaluation(utc(chosen), "unknown-opening-clock", None, (future,), switched(missing),
                         "generated-unknown-opening"),
              Evaluation(utc(chosen), "equal-release-clock", None, (support, future), switched(equal),
                         "generated-tied-opening")]
    for case in found:
        if case.cutoff != MALFORMED:
            p.checked(resolve(case.card_set, p.utc_us(case.cutoff), frame, probes, p)[0] == case.expected_status,
                      "complete-bank-control-disagrees")
    return found


def grade(method, name, case, frame, probes, p):
    try:
        cutoff = p.utc_us(case.cutoff)
    except p.SourceStop:
        p.checked(case.expected_status == "malformed-query-clock", "unexpected-query-clock")
        selected, result = (), ("malformed-query-clock", None, None)
    else:
        selected = routed(method, name, cutoff, case.card_set, p)
        p.checked(len(selected) == min(K, len(case.card_set))
                  and len({card.version for card in selected}) == len(selected), "shared-budget")
        result = resolve(selected, cutoff, frame, probes, p)
    present = set(case.witnesses).issubset(card.version for card in selected)
    status, support, literal = result
    answered = status == "exact"
    if case.answer:
        version_equal = support == case.answer[0]
        literal_equal = answered and literal == case.answer[1]
        return dict(zip(ENDPOINT_METRICS, (present, version_equal, literal_equal,
                                         version_equal and literal_equal, answered, not answered), strict=True))
    return dict(zip(CONTROL_METRICS, (not answered, answered, status == case.expected_status,
                                    bool(case.witnesses) and present, bool(case.witnesses)), strict=True))


def interval(values):
    point = sum(values, Fraction(0)) / len(values)
    data = tuple(map(float, values))
    rng = random.Random(39019)
    draws = sorted(sum(data[rng.randrange(len(data))] for _ in data)/len(data) for _ in range(20_000))
    def percentile(level):
        index = level*(len(draws)-1)
        lower = int(index)
        return draws[lower]+(index-lower)*(draws[lower+1]-draws[lower])
    return {"delta_pp": round(float(point)*100, 6),
            "interval_pp": [round(percentile(q)*100, 6) for q in (0.025, 0.975)],
            "projects": len(values), "wins": sum(x>0 for x in values),
            "ties": sum(x==0 for x in values), "losses": sum(x<0 for x in values)}


def evaluate_role(role_name, frame, prefix, sealed_states, expected, p):
    role = frame["roles"][role_name]
    probes = p.probe_versions(frame)
    route = {name: {"total": Counter(), "changed": Counter(), "stable": Counter(),
                    "controls": defaultdict(Counter), "pair_complete": 0} for name in METHODS}
    project_scores = {method: {"exact": [], "retrieval": [], "pairs": []} for method in METHODS}
    control_count = Counter()
    privacy = {}
    n_pairs = 0
    pool_sizes = []
    for member in role["projects"]:
        name = member["name"]
        if name not in prefix:
            continue
        cards = cards_from_prefix(prefix[name])
        states = sealed_states[name]
        original, _ = p.qualify(states, role, frame)
        try:
            pairs = assignments(name, original, frame, p)
        except p.SourceStop as stop:
            if str(stop) != "matching-edge-cap":
                raise
            pairs = []
        if not pairs:
            continue
        n_pairs += len(pairs)
        pool_sizes.append(len(cards))
        score = {method: Counter() for method in METHODS}
        private_pairs = []
        for change, stable in pairs:
            checkpoints = {"changed": change, "stable": stable}
            conditions = {side: [emitted_endpoint(cards, states, edge.timestamp + shift, frame, probes, p)
                                  for shift in (-1, 0)] for side, edge in checkpoints.items()}
            private_pairs.append({side: [[case.cutoff, case.answer[0]] for case in conditions[side]]
                                  for side in conditions})
            for method in METHODS:
                exact = []
                for side, cases in conditions.items():
                    for case in cases:
                        result = grade(method, name, case, frame, probes, p)
                        route[method][side].update(result)
                        route[method]["total"].update(result)
                        exact.append(result["joint-exact"])
                        score[method]["retrieval"] += result["support-retrieved"]
                score[method]["joint"] += sum(exact)
                score[method]["pairs"] += all(exact)
                route[method]["pair_complete"] += all(exact)
        control_cases = controls(name, cards, states, pairs, frame, probes, p)
        privacy[name] = {"pairs": private_pairs, "control_versions": [case.witnesses for case in control_cases]}
        for case in control_cases:
            control_count[case.control] += 1
            for method in METHODS:
                route[method]["controls"][case.control].update(grade(method, name, case, frame, probes, p))
        for method in METHODS:
            project_scores[method]["exact"].append(Fraction(score[method]["joint"], 4*len(pairs)))
            project_scores[method]["retrieval"].append(Fraction(score[method]["retrieval"], 4*len(pairs)))
            project_scores[method]["pairs"].append(Fraction(score[method]["pairs"], len(pairs)))
    p.checked(n_pairs == expected["pairs"] and len(privacy) == expected["components"], "full-matched-roster")
    if not n_pairs:
        raise ValueError("no-confirmed-pairs")
    n_projects = len(privacy)
    for method in METHODS:
        for metric, vals in project_scores[method].items():
            route[method]["project_equal_"+metric+"_pct"] = round(float(sum(vals)/n_projects)*100, 6)
    deltas = {}
    for other in METHODS[1:]:
        values = {}
        for metric in ("exact", "retrieval", "pairs"):
            values[metric] = interval([a-b for a,b in zip(project_scores["typed-time"][metric],
                                                         project_scores[other][metric], strict=True)])
        deltas["typed-time-minus-"+other] = values
    report = {"pairs": n_pairs, "contributing_projects": n_projects, "answerable_endpoints": n_pairs*4,
              "stable_endpoints": n_pairs*2, "changed_endpoints": n_pairs*2, "controls": dict(control_count),
              "confirmed_card_pool_range": [min(pool_sizes), max(pool_sizes)],
              "target_phase_visible_card_range": [min(K, min(pool_sizes)), min(K, max(pool_sizes))],
              "methods": route, "paired_project_differences": deltas}
    return report, privacy
