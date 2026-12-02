"""Exercise the TORQUE terminal-first numerical seal without benchmark content."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

from read_e399 import CODEBOOK, LOCK, METRIC, PROTOCOL, REGISTRY, SLOTS, SOURCE_BLOB, STUDY, TECHNICAL, WIDTHS, bound, write
import seal_e399


def check():
    with TemporaryDirectory() as base:
        root=Path(base)
        blind=root/"blind"
        out=root/"outputs"
        for folder in (blind,out):
            folder.mkdir(mode=0o700)
        (blind/"blind-wire.json").touch(mode=0o600)
        geom=[{"width":w,"rows":3 if i==0 else 0,"batches":int(i==0)} for i,w in enumerate(WIDTHS)]
        project=json.loads((Path(__file__).resolve().parent/"SOURCE_LOCK_E399.json").read_bytes())
        receipt={"study":STUDY,"protocol_sha256":PROTOCOL,"source_lock_sha256":LOCK,
                 "technical_sha256":TECHNICAL,"source_git_blob_sha1":SOURCE_BLOB,
                 "tokenizer_files":project["reader"]["tokenizer_files"],"codebook_sha256":CODEBOOK,
                 "metric_track":METRIC,"answer_key_transferred":False,"rows":3,"source_sha256":"a"*64,
                 "wire_sha256":"b"*64,"geometry":geom}
        args=Namespace(blind=blind,stage_sha256="c"*64,receipt_sha256=write(blind/"reader-receipt.json",receipt))
        memory={"peak_allocated_bytes":42,"peak_reserved_bytes":68}
        for slot,_model in enumerate(SLOTS):
            folder=out/f"run-{slot:02d}"
            folder.mkdir(mode=0o700)
            expected=bound(args,slot,receipt)
            admit=write(folder/"admission.json",expected|{"memory":memory,"projected_s":47.,
                  "native_wire_opened_before_admission":False,
                  "generated":{"passed":True,"widths":[{"width":w}|{n:True for n in seal_e399.GEN_GATES} for w in WIDTHS]}})
            data=write(folder/"predictions.json",expected|{"memory":memory,"application_s":46.,
                  "admission_sha256":admit,"checkpoint_registry_sha256":REGISTRY,
                  "adapter_sha256":str(slot)*64 if slot else None,"stock_fingerprint_sha256":"e"*64,
                  "rows":[{"ordinal":i,"positions":list(range(1,1+n)),"saturated":n==32} for i,n in enumerate((0,1,32))],
                  "by_width":[{"width":w,"batches":int(i==0),"physical_forwards":int(i==0)*12,
                                "summed_decode_s":int(i==0)*15.,"first_batch_replayed_exactly":i==0}
                              for i,w in enumerate(WIDTHS)]})
            write(folder/"terminal.json",expected|{"status":"complete","answer_key_accessed":False,"rows":3,
                    "admission_sha256":admit,"predictions_sha256":data})
        report=seal_e399.grade(out,args)
        assert all(row["saturated_rows"]==1 for row in report["readers"])
        assert report["terminals_checked_before_any_numeric_answer"]
        (out/"run-06"/"terminal.json").unlink()
        observed=[]
        original=seal_e399.read
        def trace(path,*extra):
            observed.append(path.name)
            return original(path,*extra)
        with patch.object(seal_e399,"read",trace):
            try:
                seal_e399.grade(out,args)
            except ValueError:
                assert observed==["terminal.json"]*6
            else:
                raise AssertionError("bad terminal admitted")
    print("E399 generated terminal-first all-reader seal and saturation census passed.")


if __name__=="__main__":
    check()
