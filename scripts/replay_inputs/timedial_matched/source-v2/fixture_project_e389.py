"""Generated tests for source, blinded layout, tokenizer geometry and custody binding."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import stat

from project_e389 import (
    ANSWER_IDS, AUTH, BOS, MODES, PROTOCOL_PIN, SOURCE_BYTES, STUDY, Stop,
    artifact_bundle, build, check_stage, digest, encode, geometry, git_blob, layouts, load_tokenizer,
    original_bytes, parse, project, prompt, token_prefix,
)


def failing(fn, reason):
    try:
        fn()
    except Stop as exc:
        assert str(exc) == reason, (str(exc), reason)
    else:
        raise AssertionError(reason)


def sample():
    def r(uid, turns, opts, rules=("Rule 1","Rule 2")):
        return {"id":uid,"conversation":turns,"correct1":opts[0],"correct2":opts[1],
                "incorrect1":opts[2],"incorrect2":opts[3],"incorrect1_rule":rules[0],"incorrect2_rule":rules[1]}
    return [
        r(10,["X: The blue color returns after ten bells.", "Y: We stopped at <MASK>."],
          ["two circles","two round loops","one circle","three circles"]),
        r(20,["X: The blue color returns after <MASK>.", "Y: We stopped at two circles."],
          ["ten bells","10 bells","one beat","eleven beats"]),
        r(30,["X: Hidden red meteor line.", "Y: We stopped at <MASK>."],
          ["two circles","two round loops","one circle","three circles"], ("Rule 3","unrecognized synthetic")),
        r(40,["D: We work until <MASK>.", "E: Final café line."],
          ["midday","noon","yesterday","midday"]),
        r(50,["D: Extra row at <MASK>."], ["now"," NONE ","never","always"]),
    ]


def check_source():
    rows = sample()
    parsed, form = parse(encode(rows),4,1)
    assert form == "array" and len(parsed)==4
    assert parse(encode({str(r["id"]):r for r in rows}),4,1)[1]=="integer-id-object"
    failing(lambda: parse(encode({"999":rows[0]}),1,0),"object-index-binding")
    failing(lambda: parse(encode(rows[:-1]),4,1),"full-author-denominator")
    blank = deepcopy(rows)
    blank[0]["conversation"].extend(("", "   "))
    assert parse(encode(blank),4,1)[0][0].turns[-2:] == ("", "   ")
    cases=(
        (lambda d:d[0].update(id=True),"author-id"),
        (lambda d:d[1].update(id=d[0]["id"]),"author-id"),
        (lambda d:d[0].update(test_label="yes"),"author-record-fields"),
        (lambda d:d[0].update(conversation=["bad","bad again"]),"carrier-mask"),
        (lambda d:d[0].update(conversation=["<MASK> and <MASK>"]), "carrier-mask"),
        (lambda d:d[0].update(conversation="not a list"),"author-turn-array"),
        (lambda d:d[0].update(correct1="\x00"),"text-field-boundary"),
        (lambda d:d[0].update(correct2=""),"empty-or-nonstring-field"),
        (lambda d:d[0].update(correct2="none"),"paper-extra-partition"),
        (lambda d:d[0].update(incorrect1_rule=True),"empty-or-nonstring-field"),
    )
    for change, reason in cases:
        altered=deepcopy(rows)
        change(altered)
        failing(lambda: parse(encode(altered),4,1),reason)
    for data, reason in ((b'{"x":1,"x":2}',"duplicate-json-key"),
                         (b'{"x":NaN}',"non-json-number"), (b"\xff","source-json")):
        failing(lambda: parse(data,4,1),reason)
    assert git_blob(b"hello\n")==hashlib.sha1(b"blob 6\x00hello\n").hexdigest()
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        data=root/"original"
        data.write_bytes(b"generated wrong-length marker")
        data.chmod(0o600)
        failing(lambda: original_bytes(data),"raw-source-custody")
        data.write_bytes(b"x"*SOURCE_BYTES)
        failing(lambda: original_bytes(data),"raw-source-authentication")
        data.chmod(0o644)
        failing(lambda: original_bytes(data),"raw-source-custody")
    return parsed


def check_real_tokenizer(parsed, path):
    lock=check_stage()
    tokenizer, files = load_tokenizer(path,lock)
    nonce = bytes(range(32))
    result=list(layouts(parsed,nonce))
    by_id={row.uid:(order, cov, r) for order,row,cov,r in result}
    assert by_id[10][2]["original_component"] == by_id[20][2]["original_component"]
    assert by_id[10][2]["original_component"] != by_id[30][2]["original_component"]
    assert by_id[10][2]["component"] == by_id[20][2]["component"] == by_id[30][2]["component"]
    assert by_id[40][2]["component"] != by_id[30][2]["component"]
    assert by_id[40][2]["duplicate_literals"] is True
    assert list(layouts(list(reversed(parsed)),nonce)) == result
    assert list(layouts(parsed,bytes(reversed(nonce)))) != result
    for ordinal,row, choices, key in result:
        assert [i for i,r in enumerate(key["negative_rules"]) if r is None] == key["gold"]
        full, mirror, hide, hide_mirror=(prompt(row,choices,m) for m in MODES)
        assert full.split("Options:",1)[1]==hide.split("Options:",1)[1]
        assert mirror.split("Options:",1)[1]==hide_mirror.split("Options:",1)[1]
        assert hide.split("\n")[2]==json.dumps(row.turns[row.masked_turn],ensure_ascii=False)
        assert mirror.split("Options:",1)[1].split("\n")[1]=="A. "+json.dumps(choices[2],ensure_ascii=False)
        assert full.split("Options:",1)[1].split("\n")[1]=="A. "+json.dumps(choices[0],ensure_ascii=False)
        assert all(marker not in item for marker in ("correct1","incorrect1_rule","Rule 1")
                   for item in (full,mirror,hide,hide_mirror))
        assert ordinal == key["ordinal"]
    wire,key=build(parsed,nonce,tokenizer)
    assert len(wire)==16 and all(row["tokens"][0]==BOS for row in wire)
    assert all(tuple(map(int, ANSWER_IDS))==(362,426,356,423) for _ in [0])
    cells=geometry(wire,4)
    assert sum(r["rows"] for r in cells)==16 and set(r["mode"] for r in cells)==set(MODES)
    broken=deepcopy(wire)
    broken[0]["tokens"][0]=0
    failing(lambda:geometry(broken,4),"wire-tokens")
    broken=deepcopy(wire)
    broken[0]["mode"]=MODES[-1]
    failing(lambda:geometry(broken,4),"wire-coordinate")
    failing(lambda:token_prefix(tokenizer,"Answer: <|eot_id|>"),"reader-token-overflow-or-special")
    failing(lambda:token_prefix(tokenizer," hi"*2400 + "\nAnswer:"),"reader-token-overflow-or-special")

    bd=artifact_bundle("1"*64,"array",wire,key,nonce,files,questions=4,extras=1)
    public, raw, reader,key_raw,custody=map(json.loads,bd)
    assert set(reader)=={"study","protocol_sha256","source_lock_sha256","source_sha256","source_git_blob_sha1",
                        "tokenizer_files","answer_token_ids","rows","wire_sha256","geometry","answer_key_transferred"}
    assert reader["rows"]==16 and reader["wire_sha256"]==digest(bd[1]) and reader["answer_key_transferred"] is False
    assert custody["grade_key_sha256"]==digest(bd[3]) and all(r["ordinal"]==i for i,r in enumerate(key_raw["rows"]))
    assert public["source_records"]==5 and public["native_questions"]==4
    assert all(set(row)=={"ordinal","mode","tokens"} for row in raw)
    assert "component" not in bd[2].decode() and "nonce_hex" not in bd[2].decode()
    assert custody["reader_receipt_sha256"]==digest(bd[2]) and custody["source_receipt_sha256"]==digest(bd[0])
    return files


def check_custody(path):
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        output=root/"fresh"
        args=SimpleNamespace(authorization="invalid",output=output,input=root/"unread",tokenizer=path)
        with patch("project_e389.original_bytes",side_effect=AssertionError("native file was opened")):
            failing(lambda:project(args),"owner-authorization")
        assert not output.exists()
        args.authorization=AUTH
        with patch("project_e389.original_bytes",return_value=encode(sample())), \
             patch("project_e389.parse",side_effect=lambda b:parse(b,4,1)), \
             patch("project_e389.artifact_bundle",
                   side_effect=lambda *a:artifact_bundle(*a,questions=4,extras=1)):
            receipt=project(args)
        assert stat.S_IMODE(output.stat().st_mode)==0o700
        assert {p.name for p in (output/"reader-stage").iterdir()}=={"blind-wire.json","reader-receipt.json"}
        assert {p.name for p in (output/"owner-private").iterdir()}=={"grade-key.private.json","custody.private.json"}
        assert all(stat.S_IMODE(p.stat().st_mode)==0o600 for p in output.rglob("*.json"))
        assert receipt==digest((output/"owner-private/custody.private.json").read_bytes())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--tokenizer",type=Path,required=True)
    args=cli.parse_args()
    parsed=check_source()
    check_real_tokenizer(parsed,args.tokenizer)
    check_custody(args.tokenizer)
    print("E389 generated projection passed: strict JSON and source identity, both layout and hide boundaries, "
          "exact real-tokenizer A/B/C/D + BOS, source proxy grouping, custody and blinded wire geometry.")
