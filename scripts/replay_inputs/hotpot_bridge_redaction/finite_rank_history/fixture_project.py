"""Establish exact source-row joins and a fails-closed title/body mismatch."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from project_rank_history import article_rows


def main():
    with TemporaryDirectory() as root:
        source=Path(root)/"fixture.parquet"
        pq.write_table(pa.table({"title":["A","B","C"],"text":["First","Second","Third"]}),source,row_group_size=1)
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, title TEXT, body TEXT)")
            db.executemany("INSERT INTO docs VALUES (?,?,?)",[(0,"A","First"),(1,"B","Second"),(2,"C","Third")])
            assert list(article_rows(pq.ParquetFile(source),db,[0,2]))==[("A","First"),("C","Third")]
            db.execute("UPDATE docs SET body='wrong' WHERE id=2")
            try:
                list(article_rows(pq.ParquetFile(source),db,[0,2]))
            except ValueError:
                pass
            else:
                raise AssertionError("The join admitted an ordinal with mismatched article text.")
    print("Exact publisher row and SQLite agreement, including corruption rejection, passed.")


if __name__=="__main__":
    main()
