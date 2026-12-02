"""Owner-local projection and frozen source-capacity rule for E378."""
import bisect
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
FRAME_SHA256 = "5785de0b13f7fb0a7fa6cbfff6c9e535a5958e45e4ca1dde5bf98ee3cbae255e"
DURATION = 86400
MAX_LINE = 8192
MAX_ROWS = 4000
SECOND = rb"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
PLAIN = rb"(?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){2}"
IDENT = rb"[0-9][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)*(?:-[A-Za-z0-9_.-]+)?"
REQ_PART = re.compile(rb"(~>|>=|<=|!=|=|>|<)? ?((?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){0,3})")
NAME = re.compile(r"[a-z][a-z0-9_-]{0,39}")


class Stop(ValueError):
    """An allow-listed admission result, never a raw exception message."""


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"


def sha(body):
    return hashlib.sha256(body).hexdigest()


def load_frame():
    body = (HERE / "FRAME_E378.json").read_bytes()
    require(sha(body) == FRAME_SHA256, "frame-pin")
    frame = json.loads(body)
    members = []
    for role in ("commissioning", "replication"):
        roster = frame["roles"][role]
        require(len(roster["members"]) == 8, "frame-count")
        for member in roster["members"]:
            name = member["name"]
            require(NAME.fullmatch(name) and member["path"] == "/info/" + name, "frame-path")
        members.extend(roster["members"])
    require(len({m["name"] for m in members}) == len({m["project"].lower() for m in members}) == 16, "frame-overlap")
    return frame


def utc_second(text):
    if text is None or not re.fullmatch(SECOND, text):
        return None
    try:
        decoded = text.decode("ascii")
        stamp = datetime.fromisoformat(decoded[:-1]).replace(tzinfo=timezone.utc)
        if stamp.isoformat(timespec="seconds") != decoded[:-1] + "+00:00":
            return None
        delta = stamp - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return delta.days * DURATION + delta.seconds
    except ValueError:
        return None


def probe_for(frame):
    freeze = frame["probe"]
    probe = [(a, b, c, 0)
             for a in range(freeze["min_major"], freeze["max_major"] + 1)
             for b in range(freeze["min_minor"], freeze["max_minor"] + 1)
             for c in freeze["patches"]]
    require(len(probe) == freeze["size"], "probe-size")
    return probe


def requirement_mask(literal, probe):
    if literal is None or len(literal) > 128:
        return None
    parts = literal.split(b"&")
    if len(parts) > 8:
        return None
    expr = []
    for part in parts:
        match = REQ_PART.fullmatch(part)
        if not match:
            return None
        op, text = match.groups()
        numbers = tuple(map(int, text.split(b".")))
        target = numbers + (0,) * (4 - len(numbers))
        if op == b"~>":
            pivot = max(0, len(numbers) - 2)
            ceiling = numbers[:pivot] + (numbers[pivot] + 1,) + (0,) * (3 - pivot)
        else:
            ceiling = None
        expr.append((op or b"=", target, ceiling))

    def allowed(version, op, target, ceiling):
        if op == b"~>":
            return target <= version < ceiling
        return {b"=": version == target, b"!=": version != target,
                b">=": version >= target, b"<=": version <= target,
                b">": version > target, b"<": version < target}[op]

    return "".join("1" if all(allowed(v, *e) for e in expr) else "0" for v in probe)


def span_fields(body, row_start, row_end, fields_start):
    fields = {}
    cursor = fields_start
    while cursor < row_end:
        end = body.find(b",", cursor, row_end)
        if end < 0:
            end = row_end
        colon = body.find(b":", cursor, end)
        require(colon >= cursor and colon + 1 <= end, "row-field")
        key = body[cursor:colon]
        require(re.fullmatch(rb"[A-Za-z][A-Za-z0-9_]*", key) and key not in fields, "row-key")
        value_start = colon + 1
        require(row_start <= cursor < value_start <= end <= row_end, "row-span")
        if key not in (b"created_at", b"ruby"):
            require(end > value_start and b":" not in body[value_start:end], "row-ancillary")
        fields[key] = (value_start, end)
        cursor = end + 1
    require(cursor == row_end + 1 and body[row_end - 1] != ord(","), "row-field-tail")
    return fields


def project(body, frame):
    """Exact byte spans are private and are checked by an independent Ruby parser."""
    require(0 < len(body) <= frame["request"]["body_cap_bytes"], "index-size")
    require(body.endswith(b"\n") and b"\r" not in body and b"\x00" not in body, "index-framing")
    try:
        body.decode("utf-8", "strict")
    except UnicodeError:
        raise Stop("index-encoding") from None
    rows = []
    seen = set()
    excluded = Counter()
    marker_seen = False
    start = 0
    probe = probe_for(frame)
    for index, line in enumerate(body.split(b"\n")[:-1]):
        end = start + len(line)
        if not marker_seen:
            require(index <= 8 and end <= 1024, "index-preamble")
            marker_seen = line == b"---"
            start = end + 1
            continue
        require(index <= MAX_ROWS + 8 and 0 < len(line) <= MAX_LINE, "index-row-bounds")
        require(all(32 <= value <= 126 for value in line), "index-row-ascii")
        gap = line.find(b" ")
        bar = line.find(b"|", gap + 1)
        require(gap > 0 and gap < bar and line.count(b"|") == 1, "row-shape")
        ident = line[:gap]
        require(re.fullmatch(IDENT, ident) and ident not in seen, "row-id")
        seen.add(ident)
        fields = span_fields(body, start, end, start + bar + 1)
        require(b"checksum" in fields and re.fullmatch(rb"[0-9a-f]{64}", body[slice(*fields[b"checksum"])]),
                "row-checksum")
        if not re.fullmatch(PLAIN, ident):
            excluded["suffix" if b"-" in ident else "nonplain"] += 1
            start = end + 1
            continue
        require(b"platform" not in fields, "row-platform")
        ruby_span, time_span = fields.get(b"ruby"), fields.get(b"created_at")
        ruby = body[slice(*ruby_span)] if ruby_span else None
        stamp = body[slice(*time_span)] if time_span else None
        second = utc_second(stamp)
        mask = requirement_mask(ruby, probe)
        rows.append([ident.decode("ascii"), second, ruby.decode("ascii") if ruby is not None else None, mask,
                     [start, start + gap], list(time_span) if time_span else None,
                     list(ruby_span) if ruby_span else None])
        start = end + 1
    require(marker_seen and rows and len(seen) <= MAX_ROWS, "index-empty-or-format")
    return {"rows": rows, "excluded": dict(excluded)}


def sorted_rows(projection):
    rows = [r[:4] for r in projection["rows"]]
    if any(r[1] is None for r in rows):
        return None
    return sorted(rows, key=lambda r: (r[1], r[0]))


def version_rank(row):
    return tuple(map(int, row[0].split(".")))


def cutoff(rows, stamp, inclusive):
    eligible = [r for r in rows if r[1] < stamp or (inclusive and r[1] == stamp)]
    if not eligible:
        return "no-retained-support", None
    maximum = max(r[1] for r in eligible)
    best = [r for r in eligible if r[1] == maximum]
    if len(best) != 1:
        return "same-second", None
    return "exact", best[0]


def classify(projection, role, frame):
    rows = sorted_rows(projection)
    counts = Counter()
    if rows is None:
        counts["package-clock-stop"] = 1
        return counts, []
    days = frame["cutoff"]["cadence_thresholds_seconds"]
    min_gap = frame["cutoff"]["minimum_clean_separation_seconds"]
    slack = frame["cutoff"]["cadence_boundary_exclusion_seconds"]
    start = utc_second(role["start_utc_inclusive"].encode())
    end = utc_second(role["end_utc_exclusive"].encode())
    by_second = defaultdict(list)
    for row in rows:
        by_second[row[1]].append(row)
    seconds = sorted(by_second)
    record_high = None
    result = []
    for pos, anchor in enumerate(seconds):
        bucket = by_second[anchor]
        after_max = max(map(version_rank, bucket))
        if start <= anchor < end:
            before_bucket = by_second[seconds[pos - 1]] if pos else []
            if len(bucket) != 1 or len(before_bucket) > 1:
                counts["same-second"] += 1
            elif not before_bucket:
                counts["no-retained-support"] += 1
            else:
                before, after = before_bucket[0], bucket[0]
                gap = anchor - before[1]
                next_gap = seconds[pos + 1] - anchor if pos + 1 < len(seconds) else None
                if gap < min_gap or (next_gap is not None and next_gap < min_gap):
                    counts["near-tie"] += 1
                elif any(abs(gap - edge) <= slack for edge in days):
                    counts["cadence-boundary"] += 1
                elif version_rank(before) != record_high or version_rank(after) <= record_high:
                    counts["release-line"] += 1
                elif before[3] is None or after[3] is None:
                    counts["requirement-abstention"] += 1
                else:
                    if before[2] == after[2]:
                        label = "stable"
                    elif before[3] == after[3]:
                        label = "lexical-only"
                    elif all(x <= y for x, y in zip(before[3], after[3])):
                        label = "widened"
                    elif all(x >= y for x, y in zip(before[3], after[3])):
                        label = "narrowed"
                    else:
                        label = "mixed"
                    counts[label] += 1
                    if label != "lexical-only":
                        old_rank, new_rank = version_rank(before), version_rank(after)
                        bump = next(i for i, (a, b) in enumerate(zip(old_rank, new_rank)) if a != b)
                        result.append({"versions": (before[0], after[0]), "second": anchor, "gap": gap,
                                       "cadence": bisect.bisect_left(days, gap), "bump": bump, "label": label})
        record_high = after_max if record_high is None else max(record_high, after_max)
    for year in range(int(role["start_utc_inclusive"][:4]), int(role["end_utc_exclusive"][:4])):
        first = utc_second(f"{year}-01-01T00:00:00Z".encode())
        later = utc_second(f"{year}-02-01T00:00:00Z".encode())
        first_status, first_row = cutoff(rows, first, True)
        later_status, later_row = cutoff(rows, later, True)
        if first_status == later_status == "exact" and first_row[0] == later_row[0] and first_row[3] is not None:
            counts["quiet-retained-control"] += 1
    return counts, result


def match_project(name, endpoints, gate):
    changed = [e for e in endpoints if e["label"] != "stable"]
    stable = [e for e in endpoints if e["label"] == "stable"]
    edges = []
    for a in changed:
        for b in stable:
            event_set = frozenset(a["versions"] + b["versions"])
            distance = abs(a["second"] - b["second"])
            if len(event_set) != 4 or a["cadence"] != b["cadence"] or distance > gate["maximum_match_anchor_separation_seconds"]:
                continue
            tie = sha(canonical(["E378-pair-v1", name, a["versions"], b["versions"]]))
            score = (a["bump"] != b["bump"], abs(a["gap"] - b["gap"]), distance, tie, a["versions"], b["versions"])
            edges.append((score, event_set, a["second"]))
            require(len(edges) <= gate["maximum_matching_edges_per_project"], "matching-edge-cap")
    edges.sort(key=lambda edge: edge[0])
    for i, first in enumerate(edges):
        second = next((edge for edge in edges[i + 1:] if not first[1] & edge[1]), None)
        if second:
            return [first[2], second[2]]
    return [edges[0][2]] if edges else []


def census(projections, role_name, frame):
    role = frame["roles"][role_name]
    gate = frame["gate"]
    disposition = Counter()
    years = Counter()
    strata = Counter()
    projects = 0
    for member in role["members"]:
        name = member["name"]
        if name not in projections:
            continue
        counts, endpoints = classify(projections[name], role, frame)
        disposition.update(counts)
        try:
            pairs = match_project(name, endpoints, gate)
        except Stop as stop:
            disposition[str(stop)] += 1
            continue
        projects += bool(pairs)
        strata[member["stratum"]] += len(pairs)
        for second in pairs:
            years[datetime.fromtimestamp(second, tz=timezone.utc).year] += 1
    pairs = sum(years.values())
    positive_strata = sum(n > 0 for n in strata.values())
    meets = (pairs >= gate["minimum_matched_pairs"] and projects >= gate["minimum_projects"]
             and positive_strata >= gate["minimum_project_strata"] and len(years) >= gate["minimum_utc_anchor_years"])
    return {"status": "provisional-capacity-pass" if meets else "capacity-below-floor",
            "matched_pairs": pairs, "matched_projects": projects, "by_anchor_utc_year": dict(years),
            "by_project_stratum": dict(strata), "classification_counts": dict(disposition)}
