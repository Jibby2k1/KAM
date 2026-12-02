"""Two independent streaming projections for bounded OSM change XML."""
from collections import Counter, deque
from codecs import getincrementaldecoder
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
import json
import re
from typing import NamedTuple
from unicodedata import normalize
from xml.parsers import expat

CLASSES = {("amenity", "library"): "library", ("tourism", "museum"): "museum",
           ("leisure", "park"): "park", ("railway", "station"): "railway_station",
           ("amenity", "townhall"): "town_hall"}
ELEMENTS = {"node", "way", "relation"}
ACTIONS = {"create", "modify", "delete"}
CHILDREN = {"node": {"tag"}, "way": {"nd", "tag"}, "relation": {"member", "tag"}}
SIG_TEXT = " \r\n\t"
RETAINED_ATTRIBUTES = ("id", "version", "timestamp", "changeset", "visible", "lat", "lon")
POSITIVE = re.compile(r"[0-9]{1,20}\Z")
UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
COORD = re.compile(r"([+-]?)([0-9]+)(?:\.([0-9]{1,7}))?\Z")
SCALE = 10_000_000


class ProjectionStop(Exception):
    pass


class Observation(NamedTuple):
    node: int
    version: int
    action: str
    edit_utc: str
    changeset: int
    visible: bool
    lat: object
    lon: object
    semantic_class: str
    name: str
    ref: object
    tags_sha256: str
    nonidentity_sha256: str
    exclusion: str


def need(ok, reason):
    if not ok:
        raise ProjectionStop(reason)


def pos_primary(text):
    return int(text) if POSITIVE.fullmatch(text) and 0 < int(text) < 2 ** 63 else 0


def wall_primary(value):
    if UTC.fullmatch(value) is None:
        return ""
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
        return value
    except ValueError:
        return ""


def coord_primary(text, limit):
    m = COORD.fullmatch(text)
    if m is None:
        return None
    sign, left, fraction = m.groups()
    left = left.lstrip("0") or "0"
    if len(left) > 3:
        return None
    magnitude = int(left) * SCALE + int((fraction or "").ljust(7, "0"))
    return (magnitude if sign != "-" else -magnitude) if magnitude <= limit * SCALE else None


def fingerprint_tags(tags):
    return sha256(json.dumps(tags, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def project_primary(attrs, tags, action):
    identity = pos_primary(attrs.get("id", ""))
    version = pos_primary(attrs.get("version", ""))
    edit = wall_primary(attrs.get("timestamp", ""))
    if not identity or not version or not edit:
        return None, "invalid_node_identity_version_or_clock"
    visible_token = attrs.get("visible", "true")
    visible = action != "delete" and visible_token == "true"
    lat = coord_primary(attrs.get("lat", ""), 90)
    lon = coord_primary(attrs.get("lon", ""), 180)
    tags_sorted = tuple(sorted(tags))
    unique = {k: v for k, v in tags}
    observed = [(k, v) for k, v in tags if (k, v) in CLASSES]
    semantic_class = CLASSES[observed[0]] if len(observed) == 1 else ""
    raw_name = unique.get("name", "")
    name = " ".join(normalize("NFKC", raw_name).casefold().split())
    ref = unique.get("ref")
    reason = ""
    if action != "modify":
        reason = "not_modify_action"
    elif not visible:
        reason = "not_visible"
    elif len(unique) != len(tags) or any(not k for k, _ in tags):
        reason = "invalid_node_tags"
    elif not semantic_class:
        reason = "unlisted_or_multiple_classes"
    elif not name or len(("x" + raw_name + "x").splitlines()) != 1:
        reason = "invalid_normalized_name"
    elif ref is not None and (not ref.strip() or len(("x" + ref + "x").splitlines()) != 1):
        reason = "invalid_exact_ref"
    elif lat is None or lon is None:
        reason = "invalid_coordinates"
    identity_keys = {"name", "ref"}
    if semantic_class:
        identity_keys.add(observed[0][0])
    tags_nonidentity = tuple((k, v) for k, v in tags_sorted if k not in identity_keys)

    item = Observation(identity, version, action, edit, pos_primary(attrs.get("changeset", "")), visible,
                       lat, lon, semantic_class if not reason else "", name if not reason else "",
                       ref if not reason else None, fingerprint_tags(tags_sorted),
                       fingerprint_tags(tags_nonidentity), reason)
    return item, reason


class ExpatProjector:
    def __init__(self, emit):
        self.emit = emit
        self.stack = []
        self.attrs = self.tags = None
        self.parser = expat.ParserCreate("UTF-8")
        self.parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
        self.parser.StartElementHandler = self.start
        self.parser.EndElementHandler = self.end
        self.parser.CharacterDataHandler = self.text
        self.parser.StartDoctypeDeclHandler = self.forbid
        self.parser.EntityDeclHandler = self.forbid
        self.parser.UnparsedEntityDeclHandler = self.forbid
        self.parser.ExternalEntityRefHandler = self.forbid
        self.parser.XmlDeclHandler = self.declaration

    def forbid(self, *_):
        raise ProjectionStop("xml_a_DTD_or_entity_forbidden")

    def declaration(self, version, encoding, _standalone):
        need(version == "1.0" and (encoding or "UTF-8").casefold() == "utf-8",
             "xml_a_non_UTF8_or_XML_version")

    def text(self, contents):
        need(not contents.strip(SIG_TEXT), "xml_a_nonempty_element_text")

    def start(self, tag, attrs):
        level = len(self.stack)
        if level == 0:
            need(tag == "osmChange" and attrs.get("version") == "0.6", "xml_a_not_OSM_change_06")
        elif level == 1:
            need(tag in ACTIONS, "xml_a_action_unsupported")
        elif level == 2:
            need(tag in ELEMENTS, "xml_a_element_unsupported")
            if tag == "node":
                self.attrs = {field: attrs[field] for field in RETAINED_ATTRIBUTES if field in attrs}
                self.tags = []
        elif level == 3:
            parent = self.stack[-1]
            need(tag in CHILDREN[parent], "xml_a_child_unsupported")
            if parent == "node":
                need("k" in attrs and "v" in attrs, "xml_a_node_tag_missing_key_or_value")
                self.tags.append((attrs["k"], attrs["v"]))
        else:
            raise ProjectionStop("xml_a_nested_value_outside_scope")
        self.stack.append(tag)

    def end(self, tag):
        current = self.stack.pop()
        need(current == tag, "xml_a_nesting_disagreement")
        if tag == "node":
            action = self.stack[-1]
            item, reason = project_primary(self.attrs, self.tags, action)
            self.emit(action, item, reason)
            self.attrs = self.tags = None

    def feed(self, raw, *, final=False):
        try:
            self.parser.Parse(raw, final)
        except expat.ExpatError:
            raise ProjectionStop("xml_a_invalid_markup_or_reference") from None


XML_NAME = re.compile(r"[A-Za-z_:][A-Za-z0-9_.:-]*")
XML_QUOTED = re.compile(r"""(?:"[^"]*"|'[^']*')""")
REF = re.compile(r"&([^&;\s]*);")
XML_PREDEFINED = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'"}
WALL_PUNCTUATION = {4: "-", 7: "-", 10: "T", 13: ":", 16: ":", 19: "Z"}
MARKUP_VALUE_DELIMITER = re.compile(r"""["'>]""")


def pos_reference(s):
    if not 1 <= len(s) <= 20 or any(c not in "0123456789" for c in s):
        return 0
    n = 0
    for digit in s:
        n = 10 * n + ord(digit) - ord("0")
    return n if 0 < n < 2 ** 63 else 0


def wall_reference(s):
    if len(s) != 20:
        return ""
    for i, ch in enumerate(s):
        if i in WALL_PUNCTUATION:
            if ch != WALL_PUNCTUATION[i]:
                return ""
        elif ch not in "0123456789":
            return ""
    try:
        date(int(s[:4]), int(s[5:7]), int(s[8:10]))
    except ValueError:
        return ""
    return s if int(s[11:13]) < 24 and int(s[14:16]) < 60 and int(s[17:19]) < 60 else ""


def coord_reference(s, limit):
    if not s:
        return None
    if s[0] in "+-":
        sign, magnitude = s[0], s[1:]
    else:
        sign, magnitude = "", s
    whole, dot, right = magnitude.partition(".")
    if not whole or (dot and not 1 <= len(right) <= 7):
        return None
    if any(ch not in "0123456789" for ch in whole + right):
        return None
    minimal = whole.lstrip("0") or "0"
    if len(minimal) > 3:
        return None
    value = Decimal(sign + minimal + ("." + right if dot else ""))
    return int(value * SCALE) if abs(value) <= limit else None


def project_reference(attributes, properties, action):
    node = pos_reference(attributes.get("id", ""))
    version = pos_reference(attributes.get("version", ""))
    when = wall_reference(attributes.get("timestamp", ""))
    if not (node and version and when):
        return None, "invalid_node_identity_version_or_clock"
    present = not (action == "delete" or attributes.get("visible", "true") != "true")
    lat = coord_reference(attributes.get("lat", ""), 90)
    lon = coord_reference(attributes.get("lon", ""), 180)
    field_values, class_memberships = {}, []
    malformed_tags = False
    for field, value in properties:
        malformed_tags |= not field or field in field_values
        field_values[field] = value
        membership = CLASSES.get((field, value))
        if membership is not None:
            class_memberships.append((field, membership))
    class_key, category = class_memberships[0] if len(class_memberships) == 1 else ("", "")
    old_label = field_values.get("name", "")
    name = " ".join(normalize("NFKC", old_label).casefold().split())
    ref = field_values.get("ref")
    multiline_characters = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    conditions = (
        (action == "modify", "not_modify_action"), (present, "not_visible"),
        (not malformed_tags, "invalid_node_tags"), (bool(category), "unlisted_or_multiple_classes"),
        (bool(name) and not any(ch in old_label for ch in multiline_characters), "invalid_normalized_name"),
        (ref is None or (bool(ref.strip()) and not any(ch in ref for ch in multiline_characters)),
         "invalid_exact_ref"),
        (not (lat is None or lon is None), "invalid_coordinates"),
    )
    rejection = next((code for ok, code in conditions if not ok), "")
    all_tags = sorted(properties)
    filter_keys = {"name", "ref"}
    if class_key:
        filter_keys.add(class_key)
    other_tags = [p for p in all_tags if p[0] not in filter_keys]
    return Observation(node, version, action, when, pos_reference(attributes.get("changeset", "")), present,
                       lat, lon, category if not rejection else "", name if not rejection else "",
                       ref if not rejection else None, fingerprint_tags(all_tags),
                       fingerprint_tags(other_tags), rejection), rejection


def entity_decode(raw):
    value = raw.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("\t", " ")
    need("<" not in value, "xml_b_literal_lt_in_attribute")
    if "&" not in value:
        return value

    def decode(match):
        label = match.group(1)
        if label in XML_PREDEFINED:
            return XML_PREDEFINED[label]
        if label.startswith("#x"):
            digits, base = label[2:].lstrip("0") or "0", 16
            alphabet = "0123456789abcdefABCDEF"
        elif label.startswith("#"):
            digits, base = label[1:].lstrip("0") or "0", 10
            alphabet = "0123456789"
        else:
            raise ProjectionStop("xml_b_nonstandard_reference")
        need(len(digits) <= 8 and all(c in alphabet for c in digits)
             and len(label) > (2 if base == 16 else 1), "xml_b_malformed_numeric_reference")
        number = int(digits, base)
        need(number in (9, 10, 13) or 32 <= number <= 0xD7FF or 0xE000 <= number <= 0xFFFD
             or 0x10000 <= number <= 0x10FFFF, "xml_b_numeric_reference_outside_XML")
        return chr(number)

    parts = []
    tail = 0
    for match in REF.finditer(value):
        unescaped = value[tail:match.start()]
        need("&" not in unescaped, "xml_b_malformed_reference")
        parts.extend((unescaped, decode(match)))
        tail = match.end()
    need("&" not in value[tail:], "xml_b_malformed_reference")
    parts.append(value[tail:])
    return "".join(parts)


def reference_attrs(text, after_name):
    i, found = after_name, {}
    limit = len(text)
    while i < limit:
        old = i
        while i < limit and text[i] in SIG_TEXT:
            i += 1
        if i == limit:
            break
        need(i > old, "xml_b_attribute_spacing_invalid")
        attr = XML_NAME.match(text, i)
        need(attr is not None, "xml_b_attribute_name_invalid")
        key = attr.group()
        need(key not in found, "xml_b_duplicate_attribute")
        i = attr.end()
        while i < limit and text[i] in SIG_TEXT:
            i += 1
        need(i < limit and text[i] == "=", "xml_b_attribute_assignment_invalid")
        i += 1
        while i < limit and text[i] in SIG_TEXT:
            i += 1
        quoted = XML_QUOTED.match(text, i)
        need(quoted is not None, "xml_b_attribute_quotes_invalid")
        found[key] = entity_decode(quoted.group()[1:-1])
        i = quoted.end()
    return found


class ReferenceProjector:
    """Independent UTF-8 tokenizer and shallow OSC state machine."""
    def __init__(self, emit):
        self.emit = emit
        self.decoder = getincrementaldecoder("utf-8-sig")("strict")
        self.buffer = ""
        self.offset = 0
        self.quote = ""
        self.parents = []
        self.root_seen = False
        self.current_node = None

    def end_token(self, name):
        need(bool(self.parents) and name == self.parents[-1], "xml_b_invalid_nesting")
        self.parents.pop()
        if name == "node":
            action, fields, tags = self.current_node
            row, reason = project_reference(fields, tags, action)
            self.emit(action, row, reason)
            self.current_node = None

    def token(self, token):
        name_match = XML_NAME.match(token, 2 if token.startswith("</") else 1)
        need(name_match is not None, "xml_b_tag_name_invalid")
        name = name_match.group()
        if token.startswith("</"):
            need(not token[name_match.end():-1].strip(SIG_TEXT), "xml_b_trailing_close_markup")
            self.end_token(name)
            return
        self_closed = token.endswith("/>")
        fields = reference_attrs(token[: -2 if self_closed else -1], name_match.end())
        if not self.parents:
            need(not self.root_seen and name == "osmChange" and fields.get("version") == "0.6",
                 "xml_b_not_OSM_change_06")
            self.root_seen = True
        elif len(self.parents) == 1:
            need(name in ACTIONS, "xml_b_unrecognized_change_action")
        elif len(self.parents) == 2:
            need(name in ELEMENTS, "xml_b_unrecognized_map_element")
            if name == "node":
                kept = {k: v for k, v in fields.items() if k in RETAINED_ATTRIBUTES}
                self.current_node = self.parents[-1], kept, []
        elif len(self.parents) == 3:
            owner = self.parents[-1]
            need(name in CHILDREN[owner], "xml_b_unrecognized_child")
            if owner == "node":
                if "k" not in fields or "v" not in fields:
                    raise ProjectionStop("xml_b_missing_tag_attribute")
                self.current_node[2].append((fields["k"], fields["v"]))
        else:
            raise ProjectionStop("xml_b_nested_value_outside_scope")
        self.parents.append(name)
        if self_closed:
            self.end_token(name)

    def candidate_end(self, buffer, start):
        for hit in MARKUP_VALUE_DELIMITER.finditer(buffer, start + self.offset):
            ch = hit.group()
            if self.quote:
                if ch == self.quote:
                    self.quote = ""
            elif ch == ">":
                return hit.end()
            else:
                self.quote = ch
        self.offset = len(buffer) - start
        return None

    def feed(self, raw, *, final=False):
        try:
            buffer = self.buffer + self.decoder.decode(raw, final)
        except UnicodeError:
            raise ProjectionStop("xml_b_non_UTF8") from None
        start = 0
        while start < len(buffer):
            if buffer[start] != "<":
                position = buffer.find("<", start)
                if position < 0:
                    position = len(buffer)
                need(not buffer[start:position].strip(SIG_TEXT), "xml_b_nonempty_element_text")
                start = position
                continue
            if len(buffer) - start < 4 and any(mark.startswith(buffer[start:]) for mark in ("<!--", "<?")):
                break
            if buffer.startswith("<!--", start):
                ending = buffer.find("-->", start + max(4, self.offset - 2))
                if ending < 0:
                    self.offset = len(buffer) - start
                    break
                start = ending + 3
            elif buffer.startswith("<?", start):
                ending = buffer.find("?>", start + max(2, self.offset - 1))
                if ending < 0:
                    self.offset = len(buffer) - start
                    break
                # Processing instructions are not interpreted or retained.
                start = ending + 2
            else:
                need(not buffer.startswith("<!", start), "xml_b_DTD_or_entity_forbidden")
                position = self.candidate_end(buffer, start)
                if position is None:
                    break
                self.token(buffer[start:position])
                start = position
            self.offset = 0
            self.quote = ""
        self.buffer = buffer[start:]
        if final:
            need(not self.buffer and not self.parents and self.root_seen, "xml_b_incomplete_document")


class CheckedProjection:
    def __init__(self, state_time, remaining_rows, accept):
        self.state_time, self.remaining_rows, self.accept = state_time, remaining_rows, accept
        self.left, self.right = deque(), deque()
        self.actions, self.exclusions = Counter(), Counter()
        self.row_count = 0

        def receive_left(*item):
            self.left.append(item)

        def receive_right(*item):
            self.right.append(item)

        self.first = ExpatProjector(receive_left)
        self.second = ReferenceProjector(receive_right)

    def feed(self, raw, *, final=False):
        self.first.feed(raw, final=final)
        self.second.feed(raw, final=final)
        while self.left and self.right:
            a, b = self.left.popleft(), self.right.popleft()
            need(a == b, "independent_typed_projection_disagreement")
            action, item, reason = a
            self.row_count += 1
            need(self.row_count <= self.remaining_rows, "registered_node_row_limit")
            self.actions[action] += 1
            if reason:
                self.exclusions[reason] += 1
            if item is not None:
                need(item.edit_utc <= self.state_time, "node_edit_time_beyond_companion_state")
                self.accept(item)
        if final:
            need(not self.left and not self.right, "independent_typed_row_count_disagreement")
