"""Recover prior Texas county membership using exact identifier-only owner views."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
import re
import stat


STOCK_RECEIPT = "eecb0b2f41534de3bf7ab848167b496892d3c6c0c447cf980d0740289b9625d6"
STOCK_OWNER = "d39a92a3f5b401e8fa35ec0a0e80ebe24b3999755d6060d086406e336c40464b"
CAUSAL_RECEIPT = "dd67805f771d5ad6c423ff8b665906793b70b56c1b4f114a3387e2ba3b934c0a"
DISCOVERY_OWNER = "6f755c17ac20abd34a0ad3b2d216698220edc2eb4c902aee9f836f4efc509933"
CONFIRM_RESERVATION = "3ea0341ca447aa9bbeae813bb769a0e0f4588c3feef4235a21d50c238aaad81b"
CAUSAL_KEY = "ce47a5655f3fc0ed7e92bd473a3afcaa853717941977b8a7b72d1fc029661f71"
CAUSAL_DOMAIN = "kam-census-texas-causal-source-role-v1"
HEX = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
COUNTY = re.compile(r"48[0-9]{3}\Z", re.ASCII)
TRACT = re.compile(r"48[0-9]{9}\Z", re.ASCII)
STOCK_STUDY = "kam-census-texas-answer-prefill-held-orientation-v1"
DISCOVERY_STUDY = "kam-census-texas-causal-discovery-owner-v1"
CONFIRM_STUDY = "kam-census-texas-causal-confirmation-reservation-v1"
RAW_FAMILIES = b'],"source_families":'
POPULATION_KEY = re.compile(rb'("(?:header_population|segment_population)":)[0-9]+(?=[,}])')


@dataclass(frozen=True, repr=False)
class Locator:
    code: str
    county: str
    logrecno: int


@dataclass(frozen=True, repr=False)
class RosterEntry:
    family: str
    position: int
    logrecnos: tuple
    declared_county: str | None
    codes: tuple | None


@dataclass(frozen=True, repr=False)
class PriorRoles:
    stock: tuple = field(repr=False)
    discovery: tuple = field(repr=False)
    confirmation: tuple = field(repr=False)
    old_stock_key_sha256: str


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def sealed(path, digest, size):
    require(type(digest) is str and HEX.fullmatch(digest), "untrusted membership authority fingerprint")
    mode = path.parent.lstat()
    require(stat.S_ISDIR(mode.st_mode) and mode.st_uid == os.geteuid()
            and stat.S_IMODE(mode.st_mode) in (0o700, 0o2700), "private role directory required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        st = os.fstat(file.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o600
                and 0 < st.st_size <= size, "untrusted private role file")
        raw = file.read(size+1)
    require(len(raw) == st.st_size and sha(raw) == digest, "exact protected membership fingerprint differs")
    return raw


def pairs(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate protected membership key")
    return result


def family_shape(row, names):
    return type(row) is dict and set(row) == set(names.split())


def id_word(value, pattern):
    return type(value) is str and pattern.fullmatch(value) is not None


def integer(value, lo, hi):
    return type(value) is int and lo <= value < hi


def parse_old_family_locators(raw, study, count):
    """Verify the fixed JSON framing and selectively decode roster locators only."""
    suffix = b',"study":'+json.dumps(study).encode("ascii")+b'}\n'
    require(raw.startswith(b'{"rows":[') and raw.endswith(suffix) and raw.count(RAW_FAMILIES) == 1,
            "historical orientation has unexpected exact framing")
    family_bytes = raw.split(RAW_FAMILIES, 1)[1][:-len(suffix)]
    projected, removed = POPULATION_KEY.subn(rb'\g<1>null', family_bytes)
    require(removed == 8*count, "owner population fields did not stay outside the locator projection")
    families = json.loads(projected, object_pairs_hook=pairs)
    require(type(families) is list and len(families) == count, "the exact enrolled source family count differs")
    output = []
    for row in families:
        require(family_shape(row, "family position county carrier_rows foil_row")
                and id_word(row["family"], HEX) and id_word(row["county"], COUNTY)
                and integer(row["position"], 0, 4)
                and type(row["carrier_rows"]) is list and len(row["carrier_rows"]) == 3,
                "unexpected source family or repeated selection")
        codes, references = [], []
        for member in (*row["carrier_rows"], row["foil_row"]):
            require(family_shape(member, "county code geoid logrecno header_population segment_population")
                    and member["header_population"] is None and member["segment_population"] is None
                    and member["county"] == row["county"] and id_word(member["code"], TRACT)
                    and member["code"][:5] == row["county"] and member["geoid"] == "1400000US" + member["code"]
                    and integer(member["logrecno"], 1, 10**7), "source locator fails publisher identity")
            codes.append(member["code"])
            references.append(member["logrecno"])
        output.append(RosterEntry(row["family"], row["position"], tuple(references), row["county"], tuple(codes)))
    return verify_roster(tuple(output), count)


def parse_confirmation_locators(raw):
    value = json.loads(raw, object_pairs_hook=pairs)
    require(family_shape(value, "study rows") and value["study"] == CONFIRM_STUDY
            and type(value["rows"]) is list and len(value["rows"]) == 24, "unexpected confirmation pointer envelope")
    output = []
    for row in value["rows"]:
        require(family_shape(row, "family_id target_row member_logrecnos geometry_sha256")
                and id_word(row["family_id"], HEX) and integer(row["target_row"], 0, 4)
                and type(row["member_logrecnos"]) is list and len(row["member_logrecnos"]) == 4
                and all(integer(n, 1, 10**7) for n in row["member_logrecnos"])
                and id_word(row["geometry_sha256"], HEX), "confirmation reservation contains nonlocator material")
        output.append(RosterEntry(row["family_id"], row["target_row"], tuple(row["member_logrecnos"]), None, None))
    return verify_roster(tuple(output), 24)


def verify_roster(rows, count):
    require(tuple(sorted(row.family for row in rows)) == tuple(row.family for row in rows)
            and len({row.family for row in rows}) == count and len(rows) == count
            and len({n for row in rows for n in row.logrecnos}) == count*4
            and all(sum(row.position == p for row in rows) == count//4 for p in range(4)),
            "prior Texas roster lost distinct source handles, locators or position balance")
    return rows


def load_prior_roles(stock_dir, causal_dir):
    stock = json.loads(sealed(stock_dir / "issuance.safe.json", STOCK_RECEIPT, 65536), object_pairs_hook=pairs)
    causal = json.loads(sealed(causal_dir / "issuance.safe.json", CAUSAL_RECEIPT, 65536), object_pairs_hook=pairs)
    require(stock["study"] == "kam-census-texas-answer-prefill-held-issuance-v1" and stock["job_id"] == "54255246"
            and stock["view_count"] == 1728 and stock["geometry_pass"] is True and stock["model_run"] is False
            and stock["geometry"]["matched_position_counts"] == [12]*4
            and stock["artifacts"]["owner_orientation_sha256"] == STOCK_OWNER
            and id_word(stock["geometry"]["owner_key_sha256"], HEX),
            "old Texas stock issuance does not authenticate its exact reserved source")
    require(causal["study"] == "kam-census-texas-causal-source-issuance-v1" and causal["job_id"] == "54259736"
            and causal["geometry_pass"] is True and causal["model_run"] is False and causal["excluded_prior_counties"] == 48
            and causal["prior_issuance_sha256"] == STOCK_RECEIPT and causal["prior_orientation_sha256"] == STOCK_OWNER
            and causal["geometry"]["owner_key_sha256"] == CAUSAL_KEY
            and causal["discovery_families_by_position"] == causal["confirmation_families_by_position"] == [6]*4
            and causal["confirmation_views_issued"] == 0 and causal["confirmation_worker_wire_written"] is False
            and causal["committed_artifacts"]["discovery_orientation_sha256"] == DISCOVERY_OWNER
            and causal["committed_artifacts"]["confirmation_reservation_sha256"] == CONFIRM_RESERVATION,
            "old Texas causal issuance does not authenticate both disjoint memberships")
    first = parse_old_family_locators(sealed(stock_dir / "owner" / "orientation.private.json", STOCK_OWNER, 1<<20),
                                      STOCK_STUDY, 48)
    discovery = parse_old_family_locators(sealed(causal_dir / "discovery-owner" / "orientation.private.json",
                                                  DISCOVERY_OWNER, 1<<20), DISCOVERY_STUDY, 24)
    confirmation = parse_confirmation_locators(sealed(causal_dir / "confirmation-owner" / "reservation.private.json",
                                                       CONFIRM_RESERVATION, 1<<20))
    return PriorRoles(first, discovery, confirmation, stock["geometry"]["owner_key_sha256"])


def resolve(rosters, locators, causal_dispatch, old_causal_key):
    """Resolve locator rows into counties without using any population field."""
    require(len(rosters.stock) == 48 and len(rosters.discovery) == len(rosters.confirmation) == 24,
            "incomplete reserved source histories")
    require(causal_dispatch.STUDY == CAUSAL_DOMAIN and type(old_causal_key) is bytes and len(old_causal_key) == 32,
            "prior source handle scope does not match the committed role")
    reserved = set()
    previous_geometry = []
    for index, role in enumerate((rosters.stock, rosters.discovery, rosters.confirmation)):
        before = len(reserved)
        for row in role:
            selected = tuple(locators[n] for n in row.logrecnos)
            require(len({p.code for p in selected}) == 4 and len({p.county for p in selected}) == 1
                    and tuple(p.logrecno for p in selected) == row.logrecnos, "prior four-row locator moved or crossed county")
            county = selected[0].county
            if index < 2:
                require(county == row.declared_county and tuple(p.code for p in selected) == row.codes,
                        "old typed source locator differs from exact publisher identity")
            if index:
                require(causal_dispatch.opaque(old_causal_key, "causal-family", county) == row.family,
                        "old locator does not recompute its independent causal county handle")
            require(county not in reserved, "previous research roles contain overlapping source counties")
            reserved.add(county)
        previous_geometry.append(len(reserved)-before)
    require(previous_geometry == [48, 24, 24] and len(reserved) == 96, "three protected predecessor county roles overlap")
    return frozenset(reserved)
