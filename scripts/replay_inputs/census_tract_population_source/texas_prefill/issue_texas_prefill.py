"""Owner-only, one-format Texas enrollment from the qualified 2020 Census archive."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

sys.dont_write_bytecode = True

ANCESTORS = {
    "ohio_projection": "af7b8a2a88fdf14f884309843d5d4122aea97a2a7accfa690e145a799a05075d",
    "ohio_roles": "5569863192f9e9a2160e0ab06f65e0d0b3ad6b2c8023ac1afc85a69c4dd46fab",
    "issue_ohio_engineering": "fc3d38a7256c0d3d6ac3f6d354be115bb7958a5b7a5ec813a42a375a28bf9261",
    "llama_tokenizer_canary": "5f722585353b4bf65119305add459b736bad22c4ae4ca829ab5dc863d790d76e",
    "numerical_formats": "b3f97daefbbc96c7e59d776f3b726f068cd9955142e75713856bbf05f00a270c",
}
OHIO_GRADE_SHA = "c6b2b83a923d8760068438b04429ea4841d9e74c0f07b11c2aced02143f77d3d"
OHIO_PROTOCOL_SHA = "b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b"
WIRE_STUDY = "kam-census-texas-answer-prefill-held-wire-v1"
OWNER_STUDY = "kam-census-texas-answer-prefill-held-orientation-v1"
STUDY = "kam-census-texas-answer-prefill-held-issuance-v1"
SCOPE = "Texas publisher-state holdout conditional on fixed Answer: prefix"
ARCHIVE = "tx2020.pl.zip"
MEMBERS = {"geo_header": "txgeo2020.pl", "segment_01": "tx000012020.pl"}
FIPS = "48"
POSITION_QUOTAS = (12, 12, 12, 12)
FAMILIES, VIEWS, CANDIDATE_LIMIT, MAX_TOKENS = 48, 1728, 8, 160
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
EXPECTED_HEADER = "Read the supplied table and answer using A, B, or C.\nGEOID | Persons\n"
EXPECTED_QUESTION = "According to the displayed table, how many persons are in tract GEOID "


@dataclass(frozen=True, repr=False)
class TexasProjection:
    tracts: tuple
    audit: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read_signed(path, expected):
    content = path.read_bytes()
    require(type(expected) is str and PIN.fullmatch(expected) and sha(content) == expected, "signed authority differs")
    return content


def check_stage(args):
    stage = args.stage_manifest.parent.resolve()
    raw = read_signed(args.stage_manifest, args.stage_sha256).decode("ascii", "strict")
    members = {}
    for line in raw.splitlines():
        field = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", line, re.ASCII)
        require(field is not None and field[2] not in members and field[2] not in (".", ".."), "invalid stage checksum member")
        members[field[2]] = field[1]
    files = {Path(__file__).resolve(): sha(Path(__file__).read_bytes()), args.protocol.resolve(): args.protocol_sha256,
             args.history.resolve(): args.history_sha256}
    require(len(files) == 3 and all(path.parent == stage and members.get(path.name) == pin for path, pin in files.items()),
            "separate Texas stage does not bind its issue code, prospect and history")
    for name, pin in members.items():
        path = stage / name
        require(path.is_file() and not path.is_symlink(), "stage checksum member is not an ordinary file")
        read_signed(path, pin)


def approved_source(name):
    spec = find_spec(name)
    require(spec is not None and spec.origin, "missing registered source dependency")
    path = Path(spec.origin)
    return path, read_signed(path, ANCESTORS[name])


def load_dependencies():
    for name in ANCESTORS:
        approved_source(name)
    import ohio_projection
    import issue_ohio_engineering
    import llama_tokenizer_canary
    import numerical_formats
    return ohio_projection, issue_ohio_engineering, llama_tokenizer_canary, numerical_formats


def texas_roles():
    """Reuse the pinned renderer and matching algorithms in a separate namespace."""
    path, data = approved_source("ohio_roles")
    name = "_kam_texas_trusted_role_algorithms"
    scope = ModuleType(name)
    scope.__file__ = str(path)
    prior = sys.modules.get(name)
    require(prior is None, "create one independently scoped role renderer per process")
    sys.modules[name] = scope
    try:
        exec(compile(data, str(path), "exec"), scope.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    require(scope.HEADER == EXPECTED_HEADER and scope.QUESTION == EXPECTED_QUESTION,
            "original authored user instruction or question changed")
    scope.STUDY = WIRE_STUDY
    scope.GEOID = re.compile(r"48[0-9]{9}\Z", re.ASCII)
    scope.COUNTY = re.compile(r"48[0-9]{3}\Z", re.ASCII)
    scope.ROW = re.compile(r"(48[0-9]{9}) \| ([1-9][0-9]*)\Z", re.ASCII)
    return scope


def texas_archive_projection(ancestor, original, amended, archive_stream, state, schema):
    """Run the unchanged ZIP/member/record contract on Texas alone."""
    require(state["state_fips"] == FIPS and state["state_abbreviation"] == "TX"
            and state["archive_name"] == ARCHIVE and state["opened_members"] == MEMBERS,
            "state/member authority escaped the Texas registry")
    by_member = {filename: role for role, filename in MEMBERS.items()}
    audits, selected = {}, []
    counter = original.county_capacity

    def records(stream, width, expected_bytes, delimiter):
        role = by_member.get(stream.name)
        require(role is not None and role not in audits, "nonregistered or repeated Texas member")
        audits[role] = amended.empty_audit()
        return amended.projected_records(stream, width, expected_bytes, delimiter, audits[role])

    def capture(geo, segment, authority, schema_used):
        require(authority == state and not selected, "Texas projection authority drifted")
        safe, tracts = ancestor.census_projection(original, counter, geo, segment, authority, schema_used)
        selected.extend(tracts)
        return safe

    with patch.object(original, "records", records), patch.object(original, "county_capacity", capture):
        counts = original._capacity(archive_stream, state, schema)
    require(bool(selected) and set(audits) == set(MEMBERS), "complete Texas source projection failed")
    return tuple(selected), counts, audits


def project_texas(archive_dir, acquisition, capacity_receipt, ancestor):
    original, amended = ancestor.load_ancestors()
    prior = original._signed_json(capacity_receipt.read_bytes(), ancestor.CAPACITY_SHA256)
    require(prior["source_only"] is True and prior["capacity_passed"] is True
            and prior["completed_model_forwards"] == 0 and prior["model_role_created"] is False
            and prior["source_lock_sha256"] == ancestor.LOCK_SHA256
            and prior["owner_acquisition_sha256"] == ancestor.ACQUISITION_SHA256
            and prior["projection_amendment"]["protocol_sha256"] == ancestor.AMENDMENT_SHA256,
            "prior Texas receipt is not the sealed projected census")
    lock = amended._bindings()
    state = lock["states"]["Texas"]
    sources = original._acquisition(acquisition, ancestor.ACQUISITION_SHA256, lock)
    require(state["archive_name"] == ARCHIVE and state["archive_bytes"] == 99593751,
            "Texas archive identity or exact declared bytes differ")
    with original._owner_file(archive_dir / ARCHIVE, state["archive_bytes"]) as (stream, info):
        original._authenticate_archive(stream, info, state, sources["Texas"])
        rows, counts, audits = texas_archive_projection(ancestor, original, amended, stream, state, lock["schema"])
        require(original._snapshot(os.fstat(stream.fileno())) == original._snapshot(info),
                "Texas archive changed during exact projection")
    require(counts == prior["state_capacities"]["Texas"]
            and audits == prior["projection_amendment"]["members_by_state"]["Texas"]
            and counts["county_families_with_distinct_same_digit_width_triad_plus_foil"] == 156,
            "Texas paired rows do not exactly reproduce the prior safe source capacity")
    return TexasProjection(rows, {"state": "Texas", "source_capacity": counts, "member_audits": audits,
                                  "archive_sha256": sources["Texas"]["archive_sha256"],
                                  "source_lock_sha256": ancestor.LOCK_SHA256,
                                  "capacity_sha256": ancestor.CAPACITY_SHA256,
                                  "acquisition_sha256": ancestor.ACQUISITION_SHA256,
                                  "ohio_archive_opened": False, "model_run": False})


def check_ohio_grade(path, codec_authority):
    safe = json.loads(read_signed(path, OHIO_GRADE_SHA))
    summary = safe["by_format"]["answer_prefill_abc"]
    all_views = summary["all_views"]
    require(safe["study"] == "kam-census-ohio-numerical-response-aggregate-v1"
            and safe["protocol_sha256"] == OHIO_PROTOCOL_SHA and safe["families"] == 24
            and safe["views_per_format"] == 864 and safe["prefill_available"] is True
            and safe["texas_role_authorized"] is False and safe["individual_records_exported"] is False
            and safe["model_identity"]["receipt_sha256"] == codec_authority.MODEL_RECEIPT_SHA256
            and safe["model_identity"]["tokenizer_sha256"] == codec_authority.TOKENIZER_SHA256
            and safe["model_identity"]["tokenizer_config_sha256"] == codec_authority.TOKENIZER_CONFIG_SHA256
            and all(all_views[key] == {"correct": 864, "total": 864} for key in (
                "strict_menu", "unrestricted_exact_first_token", "strict_menu_and_exact_first_token"))
            and summary["complete_36_exact_families"] == {"correct": 24, "total": 24},
            "Ohio development motivation receipt differs")


def check_history(path, pin, roles):
    history = json.loads(read_signed(path, pin))
    require(type(history) is dict and set(history) == {"version", "scope", "county_exclusions", "tract_exclusions",
            "project_history"} and history["version"] == 1 and history["scope"] == SCOPE,
            "wrong fixed Texas history role")
    for field, regex in (("county_exclusions", roles.COUNTY), ("tract_exclusions", roles.GEOID)):
        ids = history[field]
        require(type(ids) is list and len(ids) == len(set(ids)) and all(type(code) is str and regex.fullmatch(code)
                                                                      for code in ids), "invalid reserved Texas keys")
    require(type(history["project_history"]) is dict and set(history["project_history"]) == {
            "prior_tract_roles", "related_place_roles", "known_scope_limit"}, "undocumented Texas history coverage")
    return history


def nominate(roles, projection, history, codec, key):
    selection = roles.select_ohio(projection.tracts, owner_key=key, codec=codec, candidate_limit=CANDIDATE_LIMIT,
                                  max_tokens=MAX_TOKENS, county_exclusions=history["county_exclusions"],
                                  tract_exclusions=history["tract_exclusions"], quotas=POSITION_QUOTAS)
    require(selection.audit["state"] == "Ohio", "the inherited selection report shape changed")
    audit = {**selection.audit, "state": "Texas"}
    selected = {nominee.candidate.county for _, nominee in selection.assigned}
    reserved = set(history["county_exclusions"]) | {tract[:5] for tract in history["tract_exclusions"]}
    require(not selected.intersection(reserved) and len(selected) == len(selection.assigned),
            "qualified Texas role overlaps a reserved county")
    return roles.Selection(selection.assigned, audit)


def prefill_payload(roles, selection, codec, key, numerical, codec_authority):
    require(selection.audit["source_passed"] is True and len(selection.assigned) == FAMILIES
            and selection.audit["matched_position_counts"] == list(POSITION_QUOTAS),
            "an exactly position-balanced Texas role is required")
    require(numerical.PREFILL_LITERAL == "Answer:" and numerical.PREFILL_WORDS == (16533, 25)
            and numerical.PREFILL_OPTIONS == (362, 426, 356), "the Ohio-fixed response format changed")
    wire, _, orientation = roles.role_payload(selection, key, codec.option_ids)
    original_ids = {row["input_ids"]: row["id"] for row in wire["rows"]}
    require(len(original_ids) == VIEWS, "complete blinded Texas views have duplicate prompts")
    prefills, failures = {}, 0
    for position, nominee in selection.assigned:
        for item in nominee.positions[position]:
            require(item.ids[-len(codec_authority.ASSISTANT_SUFFIX):] == codec_authority.ASSISTANT_SUFFIX,
                    "the ordinary chat suffix differs from Ohio")
            try:
                tokens = codec.prefill(item.source.text, item.ids)
                if not (tokens == item.ids + numerical.PREFILL_WORDS and len(tokens) <= MAX_TOKENS):
                    raise numerical.PrefillUnavailable("texas_fixed_prefill_prefix_or_width")
            except numerical.PrefillUnavailable:
                failures += 1
                continue
            _, _, _, answer = roles.independent_read(item.source.text)
            require(answer == item.source.answer_index, "owner typed answer drifted after prefill")
            prefills[original_ids[item.ids]] = (tokens, numerical.PREFILL_OPTIONS[answer])
    if failures:
        return None, failures
    order = [row["id"] for row in wire["rows"]]
    require(len(prefills) == VIEWS and set(prefills) == set(order)
            and [row["id"] for row in orientation["rows"]] == order, "Texas view and orientation commitments differ")
    worker = {"study": WIRE_STUDY, "rows": [{"id": identifier, "input_ids": prefills[identifier][0]} for identifier in order]}
    owner = {"study": OWNER_STUDY, "source_families": orientation["source_families"],
             "rows": [row | {"answer_token_id": prefills[row["id"]][1]} for row in orientation["rows"]]}
    return (worker, owner), 0


def publish(args, base, source, selection, members, failures):
    base.owner_dir(args.out)
    finished = args.out / f"texas-prefill-role-{args.job}"
    require(not os.path.lexists(finished), "fresh Texas role output required")
    with TemporaryDirectory(prefix=".texas-issuance-", dir=args.out) as temporary:
        pending = Path(temporary) / "sealed"
        pending.mkdir(mode=0o700)
        artifacts = {}
        if members is not None:
            worker, owner = members
            require(worker["study"] == WIRE_STUDY and owner["study"] == OWNER_STUDY
                    and len(worker["rows"]) == len(owner["rows"]) == VIEWS and len(owner["source_families"]) == FAMILIES,
                    "complete Texas model role dimensions differ")
            for name in ("worker", "owner"):
                (pending / name).mkdir(mode=0o700)
            artifacts["worker_wire_sha256"] = base.exclusive_write(pending / "worker" / "wire.private.json", worker)
            artifacts["owner_orientation_sha256"] = base.exclusive_write(pending / "owner" / "orientation.private.json", owner)
        status = members is not None
        reason = None if status else "fixed_prefill_geometry" if failures else "balanced_county_capacity"
        public = {"study": STUDY, "job_id": args.job, "protocol_sha256": args.protocol_sha256,
                  "stage_sha256": args.stage_sha256, "history_authority_sha256": args.history_sha256,
                  "ohio_development_grade_sha256": OHIO_GRADE_SHA, "scope": SCOPE,
                  "source_projection": source.audit, "geometry": selection.audit,
                  "format": {"assistant_prefix": "Answer:", "prefix_token_ids": [16533, 25],
                             "choice_token_ids": [362, 426, 356], "max_prompt_tokens": MAX_TOKENS,
                             "unchanged_original_body": True, "unavailable_prefill_views": failures},
                  "model_run": False, "held_outcomes_opened": False, "any_individual_records_exported": False,
                  "geometry_pass": status, "view_count": VIEWS if status else 0, "artifacts": artifacts,
                  "failure_category": reason}
        pin = base.exclusive_write(pending / "issuance.safe.json", public)
        os.rename(pending, finished)
    return finished / "issuance.safe.json", pin


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("archive-dir", "acquisition", "source-receipt", "model-root", "protocol", "history", "key", "out", "ohio-grade", "stage-manifest"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("stage-sha256", "protocol-sha256", "key-sha256", "history-sha256", "job"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    step = "fixed authorities"
    try:
        require(JOB.fullmatch(args.job), "expected a registered CPU job")
        read_signed(args.protocol, args.protocol_sha256)
        check_stage(args)
        source_ancestor, custody, codec_authority, numerical = load_dependencies()
        roles = texas_roles()
        custody.owner_dir(args.out)
        history = check_history(args.history, args.history_sha256, roles)
        check_ohio_grade(args.ohio_grade, codec_authority)
        key = custody.signed_key(args.key, args.key_sha256)
        step = "approved tokenizer"
        codec = numerical.NumericalCodec(args.model_root)
        step = "Texas source-only projection and geometry"
        projected = project_texas(args.archive_dir, args.acquisition, args.source_receipt, source_ancestor)
        selection = nominate(roles, projected, history, codec, key)
        members, failures = (prefill_payload(roles, selection, codec, key, numerical, codec_authority)
                             if selection.audit["source_passed"] else (None, 0))
        step = "sealed role publication"
        output, pin = publish(args, custody, projected, selection, members, failures)
        print(pin, output.name)
    except (OSError, TypeError, KeyError, UnicodeError, ValueError) as error:
        raise SystemExit(f"Texas source-only stop at {step} ({type(error).__name__})") from None


if __name__ == "__main__":
    main()
