"""Generated Ohio records, assignment geometry, fake tokenization and balanced roles."""

from collections import Counter
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import ohio_projection as project
import ohio_roles as role


KEY = bytes(range(32))


class ToyCodec:
    """Invented one-token-per-character codec, not a Llama tokenizer."""

    bos_id = 128000
    option_ids = 32, 33, 34

    def encode(self, text):
        return role.Tokenized((self.bos_id, *(1000+ord(c) for c in text), 20000),
                              (None, *((i,i+1) for i in range(len(text))), None))

    def user_text(self, ids):
        return "".join(chr(word-1000) for word in ids[1:-1])

    def continuation(self, text, letter):
        return self.encode(text).ids + (self.option_ids[role.LETTERS.index(letter)],)


class ChangingContinuation(ToyCodec):
    def continuation(self, text, letter):
        return super().continuation(text, letter)[:-1] + (31,)


class TruncatedOffsets(ToyCodec):
    def encode(self, text):
        result = super().encode(text)
        point = text.index(" | ", len(role.HEADER)) + 3
        changed = list(result.offsets)
        changed[point+1] = point-1, point+1
        return role.Tokenized(result.ids, tuple(changed))


def invented_county(index):
    county = f"39{index:03d}"
    rows = []
    for tract, population in enumerate((1357, 2468, 5162, 7273)):
        code = f"{county}{tract+1:06d}"
        rows.append(project.Tract(county, code, "1400000US"+code,
                                  100*index+tract+1, population, population))
    return tuple(rows)


class RoleTests(TestCase):
    def test_source_ancestor_census_parity_and_invalid_used_field(self):
        original, amended = project.load_ancestors()
        from fixture_census_capacity import mock_data
        from fixture_census_projected_capacity import encode, _new

        lock = amended._bindings()
        schema = lock["schema"]
        authority = lock["states"]["Ohio"] | {"county_metadata_ceiling": 3, "required_foil_county_families": 1}
        geo, segment = mock_data(schema)
        geo[3][87] = b"ignored_text_\xff"
        original_pair = (encode(geo), encode(segment))
        old_count, audit = _new(*original_pair, authority, schema)

        def capture(g, s):
            counts = {key: amended.empty_audit() for key in ("geo_header", "segment_01")}
            rows = [amended.projected_records(BytesIO(raw), schema[key]["fields"], len(raw), "|", counts[key])
                    for key, raw in zip(counts, (g, s), strict=True)]
            census, actual = project.census_projection(original, original.county_capacity, *rows, authority, schema)
            return census, actual, counts

        actual, tracts, members = capture(*original_pair)
        self.assertEqual((old_count, audit), (actual, members))
        self.assertEqual(len(tracts), old_count["tract_pop100_p0010001_exact"])
        self.assertTrue(all(row.header_population == row.segment_population for row in tracts))
        self.assertTrue(all(row.code.startswith("39") and len(row.code) == 11 for row in tracts))
        wrong = deepcopy(segment)
        wrong[3][5] = "12345"
        with self.assertRaisesRegex(ValueError, "pop100_segment01_disagreement"):
            capture(original_pair[0], encode(wrong))
        wrong[3][5] = b"1\xff"
        with self.assertRaises(amended.UsedFieldError):
            capture(original_pair[0], encode(wrong))
        with self.assertRaisesRegex(ValueError, "record_count_disagreement|member traversal"):
            capture(*[original_pair[0], encode(segment[:-1])])
        reverse = list(reversed(tracts))
        reverse.append(reverse[-1])
        with self.assertRaisesRegex(ValueError, "independent ancestor capacity"):
            project.reconcile_projection(reverse, old_count, "39")

    def test_complete_zip_owner_authentication_never_opens_texas_members(self):
        original, amended = project.load_ancestors()
        from fixture_census_capacity import mock_data
        from fixture_census_projected_capacity import encode, _new
        from zip_metadata import EOCD, parse_central, parse_tail

        inherited = amended._bindings()
        schema = inherited["schema"]
        g, s = mock_data(schema)
        ohio_fixture = inherited["states"]["Ohio"] | {"county_metadata_ceiling": 3, "required_foil_county_families": 1}
        counts, audits = _new(encode(g), encode(s), ohio_fixture, schema)

        def save_zip(root, row, pair):
            path = root / row["archive_name"]
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                for name, words in zip(row["opened_members"].values(), pair, strict=True):
                    archive.writestr(name, words)
                archive.writestr("excluded-member.pl", b"must never open")
            path.chmod(0o600)
            data = path.read_bytes()
            tail = data[-EOCD.size:]
            count, offset, width = parse_tail(tail, len(data))
            central = data[offset:offset+width]
            return row | {"archive_bytes": len(data), "directory_offset": offset, "directory_bytes": width,
                          "eocd_sha256": original.digest(tail), "directory_sha256": original.digest(central),
                          "members": parse_central(central, count, offset)}, original.digest(data)

        def write_json(path, document):
            path.write_text(json.dumps(document))
            path.chmod(0o600)
            return original.digest(path.read_bytes())

        with TemporaryDirectory() as location:
            root = Path(location)
            ohio, ohio_digest = save_zip(root, ohio_fixture, (encode(g), encode(s)))
            texas, texas_digest = save_zip(root, inherited["states"]["Texas"], (b"invalid unused", b"invalid unused"))
            lock = inherited | {"states": {"Ohio": ohio, "Texas": texas}}
            acquisition = root / "owner-acquisition.json"
            acquire_pin = write_json(acquisition, {"study": original.ACQUISITION, "source_lock_sha256": original.LOCK_SHA256,
                "record_members_opened": False, "states": {
                    name: {**{key: row[key] for key in ("archive_name", "archive_bytes", "last_modified")}, "archive_sha256": digest}
                    for name, row, digest in (("Ohio", ohio, ohio_digest), ("Texas", texas, texas_digest))}})
            prior = root / "amended-receipt.json"
            prior_pin = write_json(prior, {"source_only": True, "capacity_passed": True,
                "completed_model_forwards": 0, "model_role_created": False, "source_lock_sha256": original.LOCK_SHA256,
                "owner_acquisition_sha256": acquire_pin, "state_capacities": {"Ohio": counts},
                "projection_amendment": {"protocol_sha256": project.AMENDMENT_SHA256, "members_by_state": {"Ohio": audits}}})
            protocol = root / "prospect.md"
            protocol.write_text("Invented fixture only.")
            pin = original.digest(protocol.read_bytes())
            with patch.object(amended, "_bindings", return_value=lock), \
                 patch.object(project, "ACQUISITION_SHA256", acquire_pin), patch.object(project, "CAPACITY_SHA256", prior_pin):
                result = project.project_ohio(root, acquisition, prior, protocol_path=protocol, protocol_sha256=pin)
                self.assertEqual(result.audit["source_capacity"], counts)
                self.assertFalse(result.audit["texas_record_members_opened"])
                self.assertFalse(result.audit["model_run"])
                with self.assertRaisesRegex(ValueError, "supplied Ohio prospect"):
                    project.project_ohio(root, acquisition, prior, protocol_path=protocol, protocol_sha256="0"*64)
                texas_path = root / texas["archive_name"]
                data = texas_path.read_bytes()
                texas_path.write_bytes(data + b"tampered")
                with self.assertRaisesRegex(ValueError, "owner_file_required_or_size|owner_archive_digest_or_size"):
                    project.project_ohio(root, acquisition, prior, protocol_path=protocol, protocol_sha256=pin)

    def test_typed_assignment_geometry_and_shortcut_balance(self):
        rows = invented_county(1)
        candidate = role.TupleCandidate(rows[:3], rows[3])
        for position in range(4):
            with self.subTest(position=position):
                views = role.render_family(candidate, position, KEY)
                self.assertEqual(len(views), 36)
                self.assertEqual(Counter(view.answer_index for view in views), {0:12,1:12,2:12})
                typed = [role.independent_read(view.text) for view in views]
                self.assertTrue(all(list(table)[position] == query and table[rows[3].code] == 7273
                                    and 7273 not in options for table, query, options, _ in typed))
                self.assertEqual(sum(table == {row.code:row.population for row in rows} for table, _, _, _ in typed), 6)
                for i in range(3):
                    self.assertEqual(views[6*i].answer_index, views[18+6*i].answer_index)
                qualified = role.qualify_grid(views, ToyCodec(), max_tokens=512)
                self.assertTrue(all(len(entry.ids) == len(qualified[0].ids) for entry in qualified))
                self.assertTrue(all(entry.ids[0] == ToyCodec.bos_id for entry in qualified))
        corrupt = list(views)
        view = corrupt[0]
        corrupt[0] = role.TextView(view.text, view.value_spans, view.menu_spans, view.question_span,
                                   view.option_start, view.assignment_index, view.menu_order, 1-view.answer_index,
                                   view.foil_position)
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            role.verify_shortcuts(corrupt)
        with self.assertRaisesRegex(role.GeometryStop, "option_continuation_token_mismatch"):
            role.qualify_grid(views, ChangingContinuation(), max_tokens=512)
        with self.assertRaisesRegex(role.GeometryStop, "partial_or_noncontiguous_numeric_token"):
            role.qualify_grid(views, TruncatedOffsets(), max_tokens=512)
        with self.assertRaisesRegex(role.GeometryStop, "invalid_or_excessive_token_width"):
            role.qualify_grid(views, ToyCodec(), max_tokens=32)

    def test_county_matching_augments_and_protects_holdouts(self):
        rows = [row for county in range(1,7) for row in invented_county(county)]
        roles = [role.Nominee(role.TupleCandidate(group[:3], group[3]), dict.fromkeys(positions, ()))
                 for group, positions in zip((invented_county(i) for i in range(1,5)),
                                             ((0,1),(0,),(2,),(3,)), strict=True)]
        chosen = role.balanced_assign(roles, (1,1,1,1), KEY)
        self.assertEqual([position for position, _ in chosen], [0,1,2,3])
        self.assertEqual([n.candidate.county for _, n in chosen], ["39002", "39001", "39003", "39004"])
        options = dict(owner_key=KEY, codec=ToyCodec(), candidate_limit=1, max_tokens=512,
                       county_exclusions=("39005",), tract_exclusions=("39006000001",), quotas=(1,1,1,1))
        selected = role.select_ohio(rows, **options)
        self.assertTrue(selected.audit["source_passed"])
        self.assertEqual(selected.audit["counts"]["reserved_counties"], 2)
        self.assertEqual(selected, role.select_ohio(reversed(rows), **options))
        wire, geometry, owner = role.role_payload(selected, KEY, ToyCodec.option_ids)
        self.assertEqual(len(wire["rows"]), 144)
        ids = [row["id"] for row in wire["rows"]]
        self.assertEqual(len(set(ids)), 144)
        self.assertEqual(ids, [row["id"] for row in geometry["rows"]])
        self.assertEqual(ids, [row["id"] for row in owner["rows"]])
        self.assertEqual({family["county"] for family in owner["source_families"]}, {f"39{n:03d}" for n in range(1,5)})
        self.assertEqual(set(wire["rows"][0]), {"id", "input_ids"})
        self.assertEqual(set(geometry["rows"][0]), {"id", "width", "preoption", "value_spans"})
        self.assertNotIn("source_families", wire)
        self.assertEqual(Counter(row["answer_token_id"] for row in owner["rows"]), {32:48,33:48,34:48})
        with self.assertRaisesRegex(ValueError, "tokenizer identifiers"):
            role.role_payload(selected, KEY, (33,32,34))
        with self.assertRaisesRegex(ValueError, "tokenizer identifiers"):
            role.role_payload(selected, bytes(reversed(KEY)), ToyCodec.option_ids)
        stop = role.select_ohio(rows[:12], **options)
        self.assertFalse(stop.audit["source_passed"])
        self.assertEqual(stop.assigned, ())
        with self.assertRaisesRegex(ValueError, "balanced Ohio role"):
            role.role_payload(stop, KEY, ToyCodec.option_ids)
        with self.assertRaisesRegex(ValueError, "selection settings"):
            role.select_ohio(rows, **(options | {"candidate_limit":0}))
        with self.assertRaisesRegex(ValueError, "escaped Ohio"):
            role.select_ohio(rows, **(options | {"tract_exclusions":("48006000001",)}))


if __name__ == "__main__":
    main()
