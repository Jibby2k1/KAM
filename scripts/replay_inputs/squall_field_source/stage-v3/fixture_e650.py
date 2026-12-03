"""Invented data exercise the full capture, projection and decision paths."""
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import qualify_e650 as e650


def save(path, raw):
    path.write_bytes(raw)
    path.chmod(0o600)


def csv_bytes(matrix):
    stream = StringIO(newline="")
    csv.writer(stream, lineterminator="\n", quoting=csv.QUOTE_ALL, escapechar="\\",
               doublequote=False).writerows(matrix)
    return stream.getvalue().encode()


def case(qid, tbl, nonliteral=False, case_index=0, article=None, shared_utterance=None):
    first, second = tbl.split("_")
    context = f"csv/{first}-csv/{second}.csv"
    segment = f"page/{first}-page/{second}.json"
    article = article or f"Invented_Product_{case_index}"
    station = f"site{case_index}"
    value = "10"
    request_word = "altitude" if nonliteral else "Elevation"
    words = ["What", "is", "the", request_word, "at", station, "?"]
    utterance = f"What is the {request_word} at {station}?"
    if shared_utterance is not None:
        utterance = shared_utterance
    headers = ["Station", "Elevation", "Clearance", "Depth"]
    row = {
        "nt": qid, "tbl": tbl, "columns": [[v, [v], [], "label" if i == 0 else "scalar", ""]
                                           for i, v in enumerate(headers)],
        "nl": words, "tgt": [value], "sql": [
            ["Keyword", "select", []], ["Column", "c2", []], ["Keyword", "from", []],
            ["Keyword", "w", []], ["Keyword", "where", []], ["Column", "c1", []],
            ["Keyword", "=", []], ["Literal.String", station, [5,5]],
        ],
        "align": [[[3], [1]], [[5], [7]]],
    }
    matrix = [headers, [station, "10", "30", "50"], [f"{station}b", "20", "40", "60"],
              [f"{station}c", "70", "80", "90"], [f"{station}d", "14", "15", "16"]]
    metadata = {"url": "http://en.wikipedia.org/wiki/" + article, "title": article.replace("_", " ") + " - Wikipedia",
                "tableIndex": 0}
    return row, (qid, utterance, context, value), (context, csv_bytes(matrix)), (segment, e650.canonical_json(metadata))


def assert_stops(code, action):
    try:
        action()
    except e650.Stop as exc:
        assert str(exc) == code, (code, str(exc))
    else:
        raise AssertionError(f"expected {code}")


def publisher_render_url_fixture():
    base = "http://en.wikipedia.org/wiki?action=render&curid=123&oldid=456"
    def article(url, title):
        return e650.article_scope(e650.canonical_json({"url":url,"title":title,"tableIndex":0}))
    one = article(base, "Invented Region - Wikipedia")
    two = article(base.replace("456","789"), "Earlier County")
    three = article(base.replace("123","321"), "Earlier County")
    assert one == (("enwiki-page-id","123"),("title","invented region"))
    assert two == (("enwiki-page-id","123"),("title","earlier county"))
    assert three == (("enwiki-page-id","321"),("title","earlier county"))
    tables = {name:e650.Table(("I",),(("A",),),keys,name,name)
              for name, keys in (("a",one),("b",two),("c",three))}
    assert len(set(e650.source_components({},tables).values())) == 1
    for bad in (base.replace("http:", "https:"), base.replace("render", "edit"),
                base.replace("curid=123", "curid=0"), base + "&curid=123",
                base + "&foo=1", base + "#", base.replace("oldid=456", "oldid=-1")):
        assert_stops("wtq-page-render-url-query", lambda: article(bad, "Invented Region"))


def independently_verify_plans():
    table = e650.Table(("Index","East","West","North"), (("A","10","20","30"), ("B","11","21","31"),
                                                       ("C","12","22","32")), ("owner",), "ordered", "unordered")
    spec = e650.Lookup(1,"A",False,True)
    q = e650.Question("from an invented table", "unused", ("10",))
    plan = e650.source_plan(spec, ("label","type","type","type"), {"tgt": "10"}, q, table)
    assert plan == e650.Plan((0,1), 1, 2, (1,2), (2,3), True)
    payload = {i*3+j-1: table.values[i][j] for i in range(3) for j in range(1,4)}
    assert [payload[0],payload[3],payload[1],payload[4]] == ["10","11","20","21"]
    assert e650.exact_type_key("1234567890123456789012345678901234567890.00", True) == \
        "1234567890123456789012345678901234567890"
    numeric_table = e650.Table(("Index","Value"), (("1.00","A"), ("2","B")), ("none",), "o", "u")
    assert e650.lookup_coordinate(e650.Lookup(1,"1",True,False), numeric_table) == (0,"A")
    assert e650.unescape_tsv(r"line\pvalue\\n") == "line|value\\n"


def exercise(directory):
    inherited = json.loads(Path(__file__).with_name("SOURCE_LOCK_E650.json").read_text())
    lock = deepcopy(inherited)
    fixtures = [case(f"nt-{i}", f"200_{i}", i < 12, i) for i in range(48)]
    # This mechanically valid extra question shares the first component's page.
    fixtures += [case("nt-48", "200_48", False, 48, "Invented_Product_0")]
    # An ineligible question creates the only duplicate-question bridge from
    # a second table to source component 0. The bridge acts before filtering.
    duplicate = case("nt-49", "200_49", False, 49, "Invented_Product_48",
                     shared_utterance=fixtures[0][1][1])
    duplicate[0]["sql"] = [["Keyword","broken",[]]]
    fixtures += [duplicate]
    # One additional positive source has duplicate physical 4-corner values,
    # distinct table/question identity and a donor outside the wrong type.
    bad_corner = case("nt-50","200_50",False,50)
    bad_corner[0]["columns"][3][3] = "other-type"
    fixtures += [bad_corner]
    assert len(fixtures) == 51
    rows, tsv, table_blobs, page_blobs = map(list, zip(*fixtures))
    ids = [row["tbl"] for row in rows]
    # Authors can roster a real table with no annotation. It must stay in
    # the provenance graph, and it cannot create a candidate question.
    unannotated = case("nt-5151", "200_51", False, 51)
    ids.append("200_51")
    table_blobs.append(unannotated[2])
    page_blobs.append(unannotated[3])
    # Outside dev0, only tbl is interpreted. Its candidate row intentionally has
    # no native SQL shape and uses quotes/brackets inside an opaque JSON string.
    squall = e650.canonical_json([{"sql": {"opaque": '}] escaped " characters'}, "tbl": "777_9"}] + rows)
    tsv_bytes = (b"id\tutterance\tcontext\ttargetValue\n" +
                 b"nt-9000\t\xff\tignored-out-of-role\tignored\n" +
                 "".join("\t".join(x)+"\n" for x in tsv).encode())
    names = {"dev-0.ids": e650.canonical_json(ids), "squall.json": squall}
    for name, paper in names.items():
        save(directory / name, paper)
        lock["objects"][name].update(max_bytes=len(paper), exact_bytes=len(paper), git_blob=e650.blob(paper))
    lock["wtq_training_member"].update(exact_bytes=len(tsv_bytes), git_blob=e650.blob(tsv_bytes))
    lock.update(squall_all_rows=52, wtq_training_all_rows=52)
    zip_path = directory / "wtq-v1.0.2.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
        prefix = lock["wtq_zip_prefix"]
        archive.writestr(prefix + "data/training.tsv", tsv_bytes)
        archive.writestr(prefix + "data/pristine-unseen-tables.tsv", b"\xff test body must stay closed")
        archive.writestr(prefix + "page/777-page/9.json", b"\xff excluded table metadata")
        archive.writestr(prefix + "csv/777-csv/9.csv", b"\xff excluded table body")
        archive.writestr(prefix + "page/200-page/0.html", b"\xff HTML body must stay closed")
        for path, data in table_blobs + page_blobs:
            archive.writestr(prefix + path, data)
    zip_path.chmod(0o600)
    manifest = {"study": e650.STUDY, "scope": e650.SCOPE, "objects": {
        name: {"url": pin["url"], "bytes": (directory/name).stat().st_size,
               "sha256": e650.file_digest(directory/name)} for name,pin in lock["objects"].items()}}
    wire = e650.canonical_json(manifest)
    manifest_path = directory / "source-manifest.json"
    save(manifest_path, wire)
    opened, scanned = e650.authenticate_capture(directory, e650.digest(wire), lock)
    assert scanned == manifest
    report = e650.census(opened, lock)
    assert report["dev0_questions"] == 51
    assert report["member_opens"] == {"original_training_tsv":1, "dev0_table_csv":52, "dev0_page_metadata":52, "other":0}
    assert report["dev0_tables_without_squall_annotations"] == 1
    assert report["dev0_source_components_before_eligibility"] == 50
    assert report["mechanically_eligible_questions"] == 49
    assert report["mechanically_eligible_components"] == 48
    assert report["nonliteral_column_components"] == 12
    assert report["optimistic_structure_floor_passed"]
    assert not (report["raw_rows_emitted"] or report["human_review_complete"] or
                report["scorer_or_remote_run_authorized"])
    assert_stops("capture-manifest-pin", lambda: e650.authenticate_capture(directory, "0"*64, lock))
    bad = deepcopy(manifest)
    bad["objects"]["squall.json"]["url"] += "?param=extra"
    altered = e650.canonical_json(bad)
    save(manifest_path, altered)
    assert_stops("capture-object-contract", lambda: e650.authenticate_capture(directory, e650.digest(altered), lock))
    assert_stops("duplicate-squall-row-key", lambda: list(e650.outer_records(b'[{"tbl":"2_3","tbl":"2_4"}]')))
    assert_stops("dev0-roster-schema", lambda: e650.scoped_squall(squall, b'["200_1","200_1"]', 52))
    return report


if __name__ == "__main__":
    independently_verify_plans()
    publisher_render_url_fixture()
    with TemporaryDirectory() as path:
        summary = exercise(Path(path))
    print(e650.canonical_json(summary | {"independent_generated_only": True}).decode(), end="")
