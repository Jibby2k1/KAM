"""Matched Ohio response formats and strict numeric grading; no model execution."""

from dataclasses import replace
from hashlib import sha256
import json
import re

import ohio_roles as original
from ohio_projection import Tract, load_ancestors, require
from llama_tokenizer_canary import ApprovedLlamaCodec, ASSISTANT_SUFFIX, OPTION_IDS


STUDY = "kam-census-ohio-numerical-response-development-v1"
PRIOR_ISSUANCE_SHA256 = "0c6e7f14e516e5d70957490e8108b5f69070ac2657bfd478f68fd019a8199d92"
PRIOR_GRADE_SHA256 = "aae97d84356be484c727ac5603b754b7c01b80279fec1c852946f650fd85f36e"
PRIOR_PROTOCOL_SHA256 = "0264d6b14b01ea2291465f62991078a91eac9603e8502025d37042906726d89a"
PRIOR_OWNER_SHA256 = "450565be6c0a59a94d9f9422151b947b67248719f4cd110e845eb7e774fe85bc"
ABC, PREFILL, DIRECT = "original_abc", "answer_prefill_abc", "direct_decimal"
PREFILL_LITERAL, PREFILL_WORDS = "Answer:", (16533,25)
PREFILL_CONTINUATIONS, PREFILL_OPTIONS = (" A", " B", " C"), (362,426,356)
DIRECT_INSTRUCTION = "Read the supplied table and answer with only the correct population as digits.\n"
ORIGINAL_INSTRUCTION = original.HEADER.splitlines(keepends=True)[0]
STOP_TOKENS = (128001,128009)
MAX_NUMERIC_TOKENS, MAX_PROMPT_TOKENS = 10, 160
ROLE_QUOTAS = (6,6,6,6)
CANDIDATE_LIMIT = 8
ASCII_INTEGER = re.compile(r"[1-9][0-9]{0,8}\Z", re.ASCII)
VOCAB_SIZE = 128256


class PrefillUnavailable(ValueError):
    """The assistant continuation canary failed, so omit the whole prefill arm."""


class NumericalCodec(ApprovedLlamaCodec):
    def prefill(self, bare, original_ids):
        """Append the exact literal and verify three one-token continuations."""
        text = self.wrap(bare) + PREFILL_LITERAL
        prefixed = tuple(self.raw(text).ids)
        if prefixed != original_ids + PREFILL_WORDS:
            raise PrefillUnavailable("fixed_answer_prefill_changed_original_prefix")
        if any(tuple(self.raw(text+continuation).ids) != prefixed+(token,)
               for continuation, token in zip(PREFILL_CONTINUATIONS, PREFILL_OPTIONS, strict=True)):
            raise PrefillUnavailable("prefilled_letter_not_one_stable_token")
        return prefixed

    def decode_numeric_suffix(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def verify_special_tokens(self):
        require(tuple(self.tokenizer.token_to_id(text) for text in ("<|end_of_text|>", "<|eot_id|>")) == STOP_TOKENS,
                "numeric terminal tokens differ from the pinned reader")


def _read_pinned_receipt(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "prior engineering receipt SHA changed")
    return json.loads(raw)


def enrolled_counties(orientation, *, count=24):
    """Exclude whole counties of all enrolled roles, irrespective of scores."""
    require(type(orientation) is dict and set(orientation) == {"study","rows","source_families"}
            and orientation["study"] == original.STUDY and type(orientation["source_families"]) is list
            and len(orientation["source_families"]) == count and len(orientation["rows"]) == 36*count,
            "prior enrolled Ohio role lost its complete source roster")
    counties, handles = set(), set()
    for family in orientation["source_families"]:
        require(type(family) is dict and set(family) == {"family","position","county","carrier_rows","foil_row"}
                and type(family["county"]) is str and original.COUNTY.fullmatch(family["county"])
                and family["family"] not in handles and family["county"] not in counties
                and type(family["carrier_rows"]) is list and len(family["carrier_rows"]) == 3,
                "prior enrolled Ohio county namespace or membership changed")
        rows = [Tract(**row) for row in (*family["carrier_rows"],family["foil_row"])]
        original.validate_candidate(original.TupleCandidate(tuple(rows[:3]),rows[3]))
        require(all(row.county == family["county"] for row in rows), "prior enrolled tract escaped its county")
        counties.add(family["county"])
        handles.add(family["family"])
    counts = {handle:0 for handle in handles}
    for row in orientation["rows"]:
        require(type(row) is dict and row.get("family") in counts, "prior enrolled worker view had no source family")
        counts[row["family"]] += 1
    require(all(n == 36 for n in counts.values()), "prior enrolled family did not retain 36 views")
    return frozenset(counties)


def admit_prior_reservations(issuance_path, grade_path, owner_orientation_path):
    """Owner only. Authenticate exact enrollment without opening a stock score tape."""
    issuance = _read_pinned_receipt(issuance_path, PRIOR_ISSUANCE_SHA256)
    grade = _read_pinned_receipt(grade_path, PRIOR_GRADE_SHA256)
    require(issuance["protocol_sha256"] == grade["role_protocol_sha256"] == PRIOR_PROTOCOL_SHA256
            and grade["source_issuance_sha256"] == PRIOR_ISSUANCE_SHA256
            and issuance["geometry_pass"] is True and issuance["geometry"]["selected_families"] == 24
            and issuance["artifacts"]["owner_label_sha256"] == PRIOR_OWNER_SHA256
            and grade["technical_checks_passed"] is True and grade["texas_role_opened"] is False,
            "prior issuance and grade do not bind the same Ohio role")
    authority, _ = load_ancestors()
    with authority._owner_file(owner_orientation_path, 2*1024**2) as (file, info):
        raw = file.read(info.st_size+1)
    require(len(raw) == info.st_size, "prior owner orientation size changed")
    orientation = authority._signed_json(raw, PRIOR_OWNER_SHA256)
    return enrolled_counties(orientation), issuance["geometry"]["owner_key_sha256"]


def nominate_fresh(tracts, *, old_counties, old_key_sha256, fresh_key, codec,
                   additional_counties=(), additional_tracts=(), quotas=ROLE_QUOTAS,
                   enforce_old_count=24):
    """Select on original geometry only, then use exactly that role in every format."""
    counties = frozenset(old_counties)
    require(len(counties) == enforce_old_count and type(fresh_key) is bytes and len(fresh_key) == 32
            and bool(re.fullmatch(r"[0-9a-f]{64}", old_key_sha256))
            and sha256(fresh_key).hexdigest() != old_key_sha256,
            "fresh Ohio role needs the full old county reservation and an independent key")
    selection = original.select_ohio(tracts, owner_key=fresh_key, codec=codec, candidate_limit=CANDIDATE_LIMIT,
                max_tokens=MAX_PROMPT_TOKENS, county_exclusions=counties.union(additional_counties),
                tract_exclusions=additional_tracts, quotas=quotas)
    observed = {nominee.candidate.county for _, nominee in selection.assigned}
    require(not counties.intersection(observed), "fresh engineering role reused an enrolled Ohio county")
    return selection


def direct_source(view):
    require(view.text.startswith(ORIGINAL_INSTRUCTION), "the original A/B/C prompt header changed")
    delta = len(DIRECT_INSTRUCTION)-len(ORIGINAL_INSTRUCTION)
    converted = DIRECT_INSTRUCTION + view.text[len(ORIGINAL_INSTRUCTION):]

    def shift(span):
        return span[0]+delta, span[1]+delta

    return replace(view, text=converted, value_spans=tuple(map(shift,view.value_spans)),
                   menu_spans=tuple(map(shift,view.menu_spans)), question_span=shift(view.question_span),
                   option_start=view.option_start+delta)


def verify_direct_pair(base, changed, codec):
    """The only user-content edit is the equal-token-width instruction line."""
    original_view, direct_view = base.source, changed.source
    original_end, direct_end = len(ORIGINAL_INSTRUCTION), len(DIRECT_INSTRUCTION)
    require(original_view.text[original_end:] == direct_view.text[direct_end:]
            and original.independent_read(ORIGINAL_INSTRUCTION+direct_view.text[direct_end:])
            == original.independent_read(original_view.text), "direct format changed source, question, or menus")
    require((len(base.ids),base.value_words,base.menu_words,base.preoption)
            == (len(changed.ids),changed.value_words,changed.menu_words,changed.preoption),
            "decimal instruction failed equal-token geometry")
    base_encoding, changed_encoding = (codec.encode(view.text) for view in (original_view,direct_view))
    first_original = next((i for i, offset in enumerate(base_encoding.offsets)
                           if offset is not None and offset[0] == original_end),None)
    first_direct = next((i for i, offset in enumerate(changed_encoding.offsets)
                         if offset is not None and offset[0] == direct_end),None)
    require(first_original is not None and first_original == first_direct
            and base.ids[first_original:] == changed.ids[first_direct:],
            "response-format edit shifted or altered the exact source suffix")


def assemble_formats(selection, key, codec):
    """Return private worker and owner documents plus safe counts in memory."""
    codec.verify_special_tokens()
    anchored, _, orientation = original.role_payload(selection,key,codec.option_ids)
    rows_by_tokens = {row["input_ids"]:row["id"] for row in anchored["rows"]}
    require(len(rows_by_tokens) == len(anchored["rows"]), "old rendering generated a repeated blind prompt")
    formats, labels, prefill_failures = {}, {}, 0
    for physical, nominee in selection.assigned:
        old = nominee.positions[physical]
        new = original.qualify_grid(tuple(direct_source(entry.source) for entry in old),codec,max_tokens=MAX_PROMPT_TOKENS)
        for before, after in zip(old,new,strict=True):
            verify_direct_pair(before,after,codec)
            require(before.ids[-len(ASSISTANT_SUFFIX):] == ASSISTANT_SUFFIX, "stock assistant header differs")
            identifier = rows_by_tokens[before.ids]
            _, _, options, answer = original.independent_read(before.source.text)
            require(answer == before.source.answer_index, "owner typed answer differs across formats")
            formats[identifier] = {"id":identifier, ABC:before.ids, DIRECT:after.ids}
            labels[identifier] = {"numeric_population":options[answer], "prefill_abc_token_id":PREFILL_OPTIONS[answer]}
            try:
                prefix = codec.prefill(before.source.text,before.ids)
                if len(prefix) > MAX_PROMPT_TOKENS:
                    raise PrefillUnavailable("assistant_prefill_would_exceed_native_width")
                formats[identifier][PREFILL] = prefix
            except PrefillUnavailable:
                prefill_failures += 1
    if prefill_failures:
        for row in formats.values():
            row.pop(PREFILL,None)
        for row in labels.values():
            del row["prefill_abc_token_id"]
    order = [row["id"] for row in anchored["rows"]]
    require(set(order) == set(formats) == set(labels) and len(order) == 36*len(selection.assigned),
            "compared response formats do not cover the exact same blind role")
    worker = {"study":STUDY,"rows":[formats[identifier] for identifier in order]}
    owner = {"study":STUDY,"source_families":orientation["source_families"],"rows":[
        row | labels[row["id"]] for row in orientation["rows"]]}
    safe = {"study":STUDY,"complete_families":len(selection.assigned),"views_per_format":len(order),
            "prefill_available":prefill_failures == 0,"unavailable_prefill_views":prefill_failures,
            "abc_option_ids":list(OPTION_IDS),"prefill_option_ids":list(PREFILL_OPTIONS) if not prefill_failures else None,
            "decimal_max_new_tokens":MAX_NUMERIC_TOKENS,"decimal_stop_ids":list(STOP_TOKENS),
            "same_source_question_and_menu_tokens":True,"texas_role_issued":False,"model_run":False}
    return worker,owner,safe


def canonical_decimal(generated, codec):
    """Grade a complete generated suffix, never substrings or a clipped prefix."""
    if type(generated) not in (tuple,list) or len(generated) > MAX_NUMERIC_TOKENS or any(
            type(token) is not int or not 0 <= token < VOCAB_SIZE for token in generated):
        return None,"invalid_token_trace"
    if not generated or generated[-1] not in STOP_TOKENS:
        return None,"missing_native_terminal"
    payload = generated[:-1]
    if any(token in STOP_TOKENS for token in payload):
        return None,"token_after_terminal"
    if any(token >= 128000 for token in payload):
        return None,"reserved_token_inside_reply"
    text = codec.decode_numeric_suffix(payload)
    if ASCII_INTEGER.fullmatch(text) is None:
        return None,"not_canonical_ascii_integer"
    return int(text),"exact_integer_reply"
