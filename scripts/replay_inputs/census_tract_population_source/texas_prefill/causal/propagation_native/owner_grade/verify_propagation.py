"""Validate the complete blind native tape before any typed label is available."""

from dataclasses import dataclass, field
from math import isclose, isfinite
import re
import struct

from reduce_propagation import ARMS, CHOICES, CONTROL, CORNERS, HOSTS, SITES, require


VOCAB = 128256
SHARDS = (0, 1, 2)
GEOMETRY = {"row_count", "changed_rows", "frobenius", "radial_cosine"}
HOST_WORD_AUDIT = {"outside_exact", "issued_exact"}
FIDELITY_FIXED = {"full_stock_copy": 288, "full_early_copy": 1440, "crossed_reads": 5760,
                  "support_plain_stock": 4, "support_early_self": 4, "support_late_self": 8, "support_head": 4}
HEX = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)


@dataclass(frozen=True, repr=False)
class Case:
    id: str
    target_row: int
    row_spans: tuple
    value_spans: tuple
    preoption: int
    prefix_start: int
    readout: int
    views: dict = field(repr=False)
    edges: tuple = field(repr=False)
    late_sites: dict = field(repr=False)

    @property
    def width(self):
        return self.readout+1


def exact(value, keys):
    return type(value) is dict and set(value) == set(keys)


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def wire_cases(wire, legacy_module):
    require(exact(wire, {"study", "rows", "cases"}) and wire["study"] == "kam-census-texas-propagation-wire-v1"
            and type(wire["rows"]) is list and type(wire["cases"]) is list and len(wire["cases"]) == 24,
            "expected exactly the new propagation blind wire")
    sites, prior_items = {}, []
    for raw in wire["cases"]:
        require(type(raw) is dict and "late_sites" in raw and exact(raw["late_sites"], SITES), "missing registered late sites")
        require(type(raw.get("id")) is str and HEX.fullmatch(raw["id"]) and raw["id"] not in sites, "case identifier changed")
        sites[raw["id"]] = raw["late_sites"]
        prior_items.append({k: v for k, v in raw.items() if k != "late_sites"})
    inherited = legacy_module.validate_wire({"study": legacy_module.STUDY, "rows": wire["rows"], "cases": prior_items})
    output = []
    for case in inherited:
        indices = sites[case.id]
        a, m = (indices[key] for key in SITES)
        require(type(a) is type(m) is int and a == case.readout == case.prefix_start+1
                and m == case.prefix_start-len(legacy_module.CHAT)-1 and case.preoption < m < a,
                "registered colon/menu token coordinates changed from the qualified format")
        require(all(words[a] == 25 for words in case.views.values())
                and all(case.views[edge.left][m] == case.views[edge.right][m] for edge in case.edges),
                "late token identity drift across same-menu edges")
        output.append(Case(**vars(case), late_sites=indices))
    return tuple(output)


def split_cases(cases):
    strata = tuple(sorted((case for case in cases if case.target_row == row), key=lambda item: item.id) for row in range(4))
    require(len(cases) == 24 and len({item.id for item in cases}) == 24 and all(len(items) == 6 for items in strata),
            "shards need six unique full counties per printed row")
    return {part: tuple(sorted((case for stratum in strata for case in stratum[2*part:2*part+2]), key=lambda item: item.id))
            for part in SHARDS}


def support(cases):
    lowest, highest = (choose(cases, key=lambda case: (case.width, case.id)) for choose in (min, max))
    require(lowest.id != highest.id, "distinct width-extreme support counties are required")
    return {lowest.id, highest.id}, [lowest.width, highest.width]


def bf16_words(score):
    require(exact(score, {"choice_logits", "top1_token_id"}) and type(score["choice_logits"]) is list
            and len(score["choice_logits"]) == 3 and type(score["top1_token_id"]) is int
            and 0 <= score["top1_token_id"] < VOCAB, "unregistered native score shape or vocabulary")
    logits = score["choice_logits"]
    require(all(type(word) is float and isfinite(word) for word in logits), "choice scores must be finite native float words")
    try:
        words = tuple(struct.pack("<f", scalar) for scalar in logits)
    except OverflowError as error:
        raise ValueError("choice score exceeds FP32") from error
    require(all(word[:2] == b"\0\0" and struct.unpack("<f", word)[0] == scalar for word, scalar in zip(words, logits, strict=True)),
            "choice score is not an exact FP32 promotion of native BF16")
    unrestricted = score["top1_token_id"]
    if unrestricted in CHOICES:
        require(unrestricted == min(choice for choice, value in zip(CHOICES, logits, strict=True) if value == max(logits)),
                "unrestricted native score conflicts with the tie-ordered menu words")
    return words, unrestricted


def geometry(value, width, *, early=False):
    require(exact(value, GEOMETRY | (HOST_WORD_AUDIT if early else set())) and type(value["row_count"]) is int
            and value["row_count"] == width and type(value["changed_rows"]) is int and 0 <= value["changed_rows"] <= width,
            "native displacement audit disagrees with the authorized bank width")
    norm, cosine = value["frobenius"], value["radial_cosine"]
    require(finite(norm) and norm >= 0. and (norm == 0. or value["changed_rows"] > 0)
            and (cosine is None or (finite(cosine) and -1 <= cosine <= 1 and norm > 0.)), "invalid native displacement geometry")
    if early:
        require(all(value[flag] is True for flag in HOST_WORD_AUDIT), "early donor copy changed out-of-bank or issued words")
    return value


def arm_slots(case, edge):
    return ({ARMS[0]: (case.target_row,), ARMS[1]: tuple(i for i in edge.changed if i != case.target_row)}
            if edge.kind == "target_swap" else {CONTROL: edge.changed})


def trajectory(native, old_words, case, width):
    require(exact(native, {"early_geometry", "sites"}) and exact(native["sites"], SITES),
            "an early trajectory did not preserve both recorded late comparisons")
    geometry(native["early_geometry"], width, early=True)
    prior_end, prior_all, zero_sites = None, None, 0
    for site in SITES:
        measured = native["sites"][site]
        require(exact(measured, {"corners", "late_geometry", "zero_site_exact"}) and exact(measured["corners"], CORNERS)
                and exact(measured["late_geometry"], {"singleton", "all_rows"}) and type(measured["zero_site_exact"]) is bool,
                "a native late crossing lacks exact geometry or four corners")
        words = {name: bf16_words(value) for name, value in measured["corners"].items()}
        one = geometry(measured["late_geometry"]["singleton"], 1)
        all_rows = geometry(measured["late_geometry"]["all_rows"], case.width)
        require(one["frobenius"] <= all_rows["frobenius"]*(1.+1e-12) and one["changed_rows"] <= all_rows["changed_rows"],
                "late singleton cannot exceed total state displacement")
        require(measured["zero_site_exact"] is (one["changed_rows"] == 0) and words["00"] == old_words,
                "zero-site evidence or stock endpoint did not reproduce")
        if measured["zero_site_exact"]:
            require(words["10"] == words["00"] and words["01"] == words["11"],
                    "a zero native site did not collapse both corners")
            zero_sites += 1
        if all_rows["changed_rows"] == 0:
            require(words["11"] == old_words, "unchanged late full state had a distinct endpoint score")
        if prior_end is not None:
            require(words["11"] == prior_end and all_rows == prior_all,
                    "candidate and menu coordinates do not share the authenticated full-trajectory endpoint")
        prior_end, prior_all = words["11"], all_rows
    return zero_sites


def verify_records(cases, records):
    require(type(records) is list and len(records) == len(cases) == 8, "incomplete fixed native shard")
    supports, _ = support(cases)
    result, zero_sites, forwards, n_target, n_equal = {}, 0, 0, 0, 0
    for case, report in zip(cases, records, strict=True):
        require(exact(report, {"id", "stock", "edges", "support", "forward_count"}) and report["id"] == case.id
                and report["support"] is (case.id in supports) and type(report["forward_count"]) is int
                and report["forward_count"] == (1160 if report["support"] else 1152)
                and type(report["stock"]) is type(report["edges"]) is list
                and len(report["stock"]) == 36 and len(report["edges"]) == 54,
                "shard changed complete case, support or native-forward allocation")
        stock, stock_words, admitted = {}, {}, {}
        for name, row in zip(sorted(case.views), report["stock"], strict=True):
            require(exact(row, {"id", "score"}) and row["id"] == name, "shard stock view order or identity changed")
            stock_words[name] = bf16_words(row["score"])
            stock[name] = row["score"]
        for edge, cell in zip(sorted(case.edges, key=lambda item: item.id), report["edges"], strict=True):
            require(exact(cell, {"id", "hosts"}) and cell["id"] == edge.id and exact(cell["hosts"], HOSTS),
                    "missing exact target/control edge or one host direction")
            arms = arm_slots(case, edge)
            for host, identity in zip(HOSTS, (edge.left, edge.right), strict=True):
                actual = cell["hosts"][host]
                require(exact(actual, arms), "native early source type differs from the fixed edge")
                for arm, slots in arms.items():
                    width = sum(case.row_spans[i][1]-case.row_spans[i][0] for i in slots)
                    zero_sites += trajectory(actual[arm], stock_words[identity], case, width)
            for arm in arms:
                left, right = (cell["hosts"][host][arm]["early_geometry"] for host in HOSTS)
                require(left["changed_rows"] == right["changed_rows"]
                        and isclose(left["frobenius"], right["frobenius"], rel_tol=1e-12, abs_tol=1e-12),
                        "both literal donor directions must use the same two native endpoints")
            n_target += edge.kind == "target_swap"
            n_equal += edge.kind == "equal_target_swap"
            admitted[edge.id] = cell["hosts"]
        result[case.id] = {"stock": stock, "edges": admitted}
        forwards += report["forward_count"]
    require((n_target, n_equal, forwards) == (288, 144, 9232) and 0 <= zero_sites <= 2880,
            "verified native shard census does not equal the preregistered work")
    return result, FIDELITY_FIXED | {"zero_site_checks": zero_sites}


def accounting_matches(rows, array_job, expected_raw, account):
    require(type(array_job) is str and JOB.fullmatch(array_job), "expected registered Slurm array identifier")
    require(set(expected_raw) == set(SHARDS) and len(set(expected_raw.values())) == 3
            and all(type(raw) is str and JOB.fullmatch(raw) for raw in expected_raw.values()), "exact three distinct raw task IDs required")
    wanted = {f"{array_job}_{index}": raw for index, raw in expected_raw.items()}
    seen = set()
    for row in rows.splitlines():
        name, raw, status, code, label, partition, tres = row.strip().split("|")
        require(name in wanted and name not in seen and raw == wanted[name] and status == "COMPLETED" and code == "0:0"
                and label == account and partition == "hpg-rtx6000" and "gres/gpu=1" in tres.split(","),
                "Slurm accounting does not authenticate completed, non-Bala, single-GPU array tasks")
        seen.add(name)
    require(seen == set(wanted), "Slurm accounting did not cover all fixed array members")
