"""Generated-only schema, role, transport, grouping and blind projection checks."""
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import patch

import project_e361 as src


def q(text, options, answer="GENERATED_PRIVATE_KEY_SENTINEL"):
    return {"question": text, "choice": options, "answer": answer}


def small_records():
    return [
        [["D: Ａzure    pallet.", "E: New rail."], [
            q("Which box moves east?", ["Copper", " Glass ", "Tin"]),
            q("Which route?", ["West", "North", "South"])], "PRIVATE_NATIVE_ID_00"],
        [["d: azure pallet.", "e: New rail."], [
            q("Which crate moves west?", ["Iron", "Nickel", "Lime"])], "PRIVATE_NATIVE_ID_01"],
        [["Q: Different track."], [
            q(" WHICH  CRATE MOVES WEST?", ["LIME", "Iron", "Nickel"])], "PRIVATE_NATIVE_ID_02"],
        [["F: Moss wall."], [
            q("Which route?", ["Above", "Above", "Below"])], "PRIVATE_NATIVE_ID_03"],
        [["E: New rail.", "D: Azure pallet."], [
            q("When do the cranes align?", ["Dawn", "Noon", "Dusk"])], "PRIVATE_NATIVE_ID_04"],
    ]


def breakable(call, reason):
    try:
        call()
    except src.Stop as issue:
        assert str(issue) == reason, (str(issue), reason)
    else:
        raise AssertionError(reason)


def small_checks():
    data = small_records()
    projection, components, sensitivity, counts = src.blind_records(data, 5, 6)
    assert components == [[0, 1, 2, 3], [4], [5]]
    assert sensitivity == [[0, 1, 2, 3, 4], [5]]
    assert counts["normalized_duplicate_dialogue_keys"] == 1
    assert counts["cross_dialogue_complete_item_duplicate_keys"] == 1
    assert counts["cross_dialogue_bare_question_duplicate_keys"] == 2
    assert counts["rows_with_repeated_exact_choice_text"] == 1
    assert projection[0] == {"ordinal": 0, "turns": data[0][0], "question": data[0][1][0]["question"],
                             "options": ["Copper", " Glass ", "Tin"]}
    assert [row["ordinal"] for row in projection] == list(range(6))
    assert all(set(row) == {"ordinal", "turns", "question", "options"} for row in projection)
    assert b"GENERATED_PRIVATE_KEY_SENTINEL" not in src.encode(projection)
    assert b"PRIVATE_NATIVE_ID" not in src.encode(projection)
    blind = deepcopy(data)
    for _, items, _ in blind:
        for item in items:
            item["answer"] = "Different staged answer or no source-option match"
    assert src.blind_records(blind, 5, 6) == (projection, components, sensitivity, counts)

    role = src.split_roles(components, sensitivity, counts=(1, 1, 1))
    assert role["status"] == "provisional_roles_need_dependence_review"
    assert role["role_counts"] == {"slope_fit": 1, "calibration": 1, "assessment": 1}
    assert src.split_roles(components, components, counts=(1, 1, 1))["status"] == "fixed_eligible_blind_role_roster"
    assert src.split_roles(components, components)["status"] == "closed_insufficient_primary_groups"
    assert src.split_roles(list(reversed(components)), sensitivity, counts=(1, 1, 1)) == role

    prompts = list(src.views(projection[0]))
    original = "Dialogue:\nD: Ａzure    pallet.\nE: New rail.\n\nQ: Which box moves east?\nA:"
    assert prompts[0] == ("full", 0, original, original + " Copper")
    assert prompts[1] == ("full", 1, original, original + "  Glass ")
    assert prompts[3] == ("hide-dialogue", 0, "Q: Which box moves east?\nA:", "Q: Which box moves east?\nA: Copper")
    assert [row[0] for row in prompts[6:]] == ["letter-012", "letter-021", "letter-102",
                                               "letter-120", "letter-201", "letter-210"]
    assert all(row[3] is None and row[2].endswith("\n\nAnswer:") for row in prompts[6:])
    assert all(sum(src.LAYOUTS[j][slot] == i for j in range(6)) == 2 for slot in range(3) for i in range(3))

    edits = [
        (lambda d: d.pop(), "official-development-dialogue-count-changed"),
        (lambda d: d[0][1].pop(), "official-development-question-count-changed"),
        (lambda d: d[0].append("alien record"), "invalid-native-dialogue-record"),
        (lambda d: d[0][0].clear(), "invalid-dialogue-turn-or-question-roster"),
        (lambda d: d[1].__setitem__(2, d[0][2]), "duplicate-author-dialogue-id"),
        (lambda d: d[0][1][0].__setitem__("label", 1), "unknown-question-fields"),
        (lambda d: d[0][1][0].__delitem__("answer"), "unknown-question-fields"),
        (lambda d: d[0][1][0].__setitem__("answer", 1), "co_located_answer_field_type_changed"),
        (lambda d: d[0][1][0]["choice"].append("Extra"), "incorrect-author-option-count"),
        (lambda d: d[0][1][0]["choice"].__setitem__(2, "   "), "invalid-native-text-field"),
        (lambda d: d[0][1][0]["choice"].__setitem__(2, "bad\0text"), "invalid-native-text-field"),
        (lambda d: d[0][1][0].__setitem__("question", "x" * 8193), "native-text-field-over-cap"),
        (lambda d: d[0][0].__setitem__(0, "\ud800"), "invalid-native-unicode-field"),
    ]
    for edit, reason in edits:
        broken = deepcopy(data)
        edit(broken)
        breakable(lambda: src.blind_records(broken, 5, 6), reason)
    for bad, reason in ((b'{"choice":1,"choice":2}', "duplicate-json-field"),
                        (b'{"choice":NaN}', "nonstandard-json-constant"),
                        (b'\xff', "invalid-source-json"),
                        (b'{', "invalid-source-json")):
        breakable(lambda: src.read_json(bad), reason)


def package_check(root):
    data = [
        [[f"D: Generated turn {i:d}."],
         [q(f"Generated question {i:d}a?", ["Cedar", "Maple", "Birch"])] +
         ([q(f"Generated question {i:d}b?", ["Top", "Bottom", "Side"])] if i < 752 else []),
         f"ORIGINAL_ID_{i:d}"] for i in range(1288)
    ]
    fake = src.encode(data)
    blob = root / "dev.json"
    blob.write_bytes(fake)
    blob.chmod(0o600)
    assert src.git_blob(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert src.read_exact_body(blob, len(fake), src.git_blob(fake)) == fake
    breakable(lambda: src.read_exact_body(blob, len(fake), "0" * 40), "dev-git-blob-identity-changed")
    breakable(lambda: src.read_exact_body(blob, len(fake) + 1, src.git_blob(fake)), "dev-blob-byte-count-changed")
    blob.chmod(0o644)
    breakable(lambda: src.read_exact_body(blob, len(fake), src.git_blob(fake)),
              "owner-private-regular-dev-blob-required")
    blob.chmod(0o600)
    link = root / "forbidden-symlink"
    link.symlink_to(blob)
    try:
        src.read_exact_body(link, len(fake), src.git_blob(fake))
    except OSError:
        pass
    else:
        raise AssertionError("accepted source symlink")

    out = root / "projected"
    args = Namespace(owner_blob=blob, output=out, authorization=src.AUTH)
    with patch.object(src, "read_exact_body", return_value=fake):
        reported = src.run(args)
    safe_path = out / "source.safe.json"
    receipt = src.read_json(safe_path.read_bytes())
    assert src.digest(safe_path.read_bytes()) == reported
    assert receipt["group_counts"]["questions"] == 2040 and receipt["group_counts"]["primary_components"] == 1288
    assert receipt["parity_role_counts"] == {"slope_fit": 192, "calibration": 384, "assessment": 712}
    assert receipt["author_answer_field_seen_by_trusted_parser"] is True
    assert receipt["native_key_derived_or_written"] is False
    assert {x.name for x in out.iterdir()} == {"owner-private", "source.safe.json"}
    owner = out / "owner-private"
    assert {x.name for x in owner.iterdir()} == {"blind-prompts.owner.json", "grouping.owner.json", "parity-roles.owner.json"}
    for file in [safe_path, *owner.iterdir()]:
        assert S_IMODE(file.stat().st_mode) == 0o600
        assert b"ORIGINAL_ID_" not in file.read_bytes()
        assert b"GENERATED_PRIVATE_KEY_SENTINEL" not in file.read_bytes()
    assert b"Generated turn" not in safe_path.read_bytes()
    assert S_IMODE(owner.stat().st_mode) == S_IMODE(out.stat().st_mode) == 0o700
    breakable(lambda: src.run(Namespace(owner_blob=blob, output=root / "bad", authorization="wrong")),
              "owner_local_projection_authorization_required")


if __name__ == "__main__":
    src.attest()
    small_checks()
    with TemporaryDirectory(prefix="e361-generated-") as directory:
        package_check(Path(directory))
    print("Generated 1,288/2,040-row package, 17 malformed schema fixtures, private body checks and six layouts passed.")
