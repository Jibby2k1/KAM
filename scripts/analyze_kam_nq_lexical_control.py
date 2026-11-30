#!/usr/bin/env python3
"""Run label-free matched-length lexical controls on Natural Questions."""

from argparse import ArgumentParser
from collections import Counter
from math import fsum, log1p
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, stable, words
from eval_kam_squad_answerability_transfer import LABELS, article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_natural_router import title_key
from prepare_kam_qasper_sufficiency import read


WIDTH, STRIDE = 128, 64
STOP = frozenset("a an and are as at be by did do does for from had has have how in is it of on or that the to was were what when where which who whose will with".split())


def windows(body):
    tokens = words(body)
    end = len(tokens)-WIDTH
    assert end >= 0
    starts = sorted(set(range(0,end+1,STRIDE)) | {end})
    return [Counter(tokens[i:i+WIDTH]) for i in starts]


def score(blocks, question, frequency, total):
    query = sorted(set(words(question))-STOP)
    idf = {t:log1p((total-frequency[t]+.5)/(frequency[t]+.5)) for t in query}
    denom = fsum(idf.values())
    if not denom:
        return {"max_window_bm25":0., "document_query_coverage":0.}
    # Equal-width windows share the length normalization factor.
    maximum = max(fsum(idf[t]*block[t]*2.2/(block[t]+1.2) for t in query) for block in blocks)
    found = {t for t in query if any(t in block for block in blocks)}
    return {"max_window_bm25":maximum/denom, "document_query_coverage":fsum(idf[t] for t in sorted(found))/denom}


def run(paths, calibration, test, output):
    import pyarrow.parquet as pq

    cal, holdout = (read(p) for p in (calibration,test))
    assert cal["reserved_test_manifest_sha256"] == digest(test)
    joined = {item[label]["id"]:item[label] for panel in (cal,holdout) for item in panel["pairs"] for label in LABELS}
    assert len(joined) == 2*(len(cal["pairs"])+len(holdout["pairs"]))
    records = {}
    for path in paths:
        assert digest(path) == holdout["sources"][path.name]["sha256"]
        columns = ["id","document.title","document.tokens.token","document.tokens.is_html","question.text"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=columns):
            for row in batch.to_pylist():
                id_ = row["id"]
                if id_ not in joined:
                    continue
                doc, q = row["document"], row["question"]["text"]
                hashes = stable(title_key(doc["title"])), stable(" ".join(words(q)))
                assert hashes == (joined[id_]["title_sha256"],joined[id_]["question_sha256"])
                raw = doc["tokens"]
                body = " ".join(t for t,is_html in zip(raw["token"],raw["is_html"],strict=True) if not is_html)
                records[id_] = (q,windows(body))
    assert joined.keys() == records.keys()
    calibration_blocks = [block for pair in cal["pairs"] for label in LABELS for block in records[pair[label]["id"]][1]]
    frequency = Counter(t for block in calibration_blocks for t in block)
    out = {}
    for panel, name in ((cal,"calibration"),(holdout,"test")):
        numeric = {item[label]["id"]:score(records[item[label]["id"]][1],records[item[label]["id"]][0],frequency,
                                          len(calibration_blocks)) for item in panel["pairs"] for label in LABELS}
        titles = np.array([p["supported"]["title_sha256"] for p in panel["pairs"]])
        ranking = {}
        for measure in ("max_window_bm25","document_query_coverage"):
            gaps = np.array([numeric[p["supported"]["id"]][measure]-numeric[p["unanswerable"]["id"]][measure]
                             for p in panel["pairs"]])
            ranking[measure] = article_ci(((gaps>0)+.5*(gaps==0))[None,:],titles)
        out[name] = {"pairs":len(titles),"ranking":ranking,"scores":numeric}
    write_json(output,{"protocol":"kam-nq-label-free-lexical-control-v1","idf_calibration_windows":len(calibration_blocks),
                       "width":WIDTH,"stride":STRIDE,"calibration_sha256":digest(calibration),"test_sha256":digest(test),**out})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("path","calibration","test","output"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--additional-file",action="append",type=Path,default=[])
    a = cli.parse_args()
    run([a.path,*a.additional_file],a.calibration,a.test,a.output)
