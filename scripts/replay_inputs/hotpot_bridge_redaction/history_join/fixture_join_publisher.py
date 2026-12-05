"""Generated two-row-group check for the historical source join."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

import cohort
from join_publisher import scan


def main():
    rows=[
        {"id":"left", "question":"Unused origin?",
         "context":{"title":["Reserved only if selected"],"sentences":[["Unused first text."]]}},
        {"id":"focus", "question":"Which year?",
         "context":{"title":["Alpha (History)","Banner"],"sentences":[
             ["An old sentence checked at the precise word limit."],["A short separate passage."]]}},
        {"id":"right", "question":"Another unused origin?",
         "context":{"title":["Hidden late"],"sentences":[["Unused late text."]]}},
    ]
    known={cohort.token("id","focus"),cohort.token("question","which year"),
           cohort.token("display","alpha history an old sentence checked at the precise word limit")}
    with TemporaryDirectory() as tmp:
        name=Path(tmp)/"generated.parquet"
        pq.write_table(pa.Table.from_pylist(rows),name,row_group_size=1)
        result=scan(pq.ParquetFile(name),known)
        empty=scan(pq.ParquetFile(name),set())
    assert result["matched_ids"]==[cohort.token("id","focus")]
    assert result["direct_displays"]==[cohort.token("display","alpha history an old sentence checked at the precise word limit")]
    assert result["counts"]=={"contexts":1,"context_articles":2,"context_sentences":2,
                              "original_question_hash_recovered":1,"direct_display_rows":1}
    assert cohort.token("title","alpha") in result["reserve_keys"]
    assert cohort.token("sentence","an old sentence checked at the precise word limit") in result["reserve_keys"]
    assert cohort.token("title","hidden late") not in result["reserve_keys"]
    assert empty["reserve_keys"]==[] and empty["counts"]["contexts"]==0
    print("Metadata-first row-group filtering, aliases, sentences and exact display join passed.")


if __name__=="__main__":
    main()
