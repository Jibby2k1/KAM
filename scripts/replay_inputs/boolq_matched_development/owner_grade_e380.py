"""Score only after an exact owner replay of the immutable seven-reader HPG seal."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "stage-v1"))
from project_e380 import (ANSWER, MODES, QUESTIONS, SOURCE_BYTES, SOURCE_SHA, STUDY, components,
                          digest, doc, encode, read, require, source, stage_key, write)
from read_e380 import SLOTS
from seal_e380 import seal


METRICS = "935d13ecfd276a6ad93404b056de937c48bcea3c3a1d7e88cdef3226c2eb34c8"
PROJECTED_SOURCE = "8a3ba493eb2140f492deeb016d799d57d6cbafda3a402275312b8ffac2fc257b"
STAGE = "5950960d9f483e8f580ebcc5b2fac373f2630c6e5bc3c5c2a5e3dcade0aae2f9"


def score(args):
    import numpy

    stage = HERE / "stage-v1"
    manifest = (stage / "E380_STAGE.sha256").read_bytes()
    require(digest(manifest) == STAGE and args.stage_sha256 == STAGE, "BoolQ scorer stage custody changed")
    for line in manifest.decode("ascii").splitlines():
        pin, filename = line.split(maxsplit=1)
        item = stage / filename
        require(item.resolve().parent == stage and not item.is_symlink()
                and digest(item.read_bytes()) == pin, "BoolQ scorer stage file changed")

    source_receipt, _ = doc(args.projection / "source.safe.json", 8192, PROJECTED_SOURCE)
    require(source_receipt["study"] == STUDY and source_receipt["protocol_sha256"] == stage_key()
            and source_receipt["questions"] == QUESTIONS and source_receipt["source_sha256"] == SOURCE_SHA
            and source_receipt["reader_receipt_sha256"] == args.receipt_sha256
            and source_receipt["native_key_retained_or_transferred"] is False, "BoolQ source scope changed")
    args.blind = args.projection / "blind"
    original = read(args.hpg_seal, 32_768, args.hpg_seal_sha256)
    safe, scores = seal(args, include_predictions=True)
    require(encode(safe) == original and safe["author_labels_accessed_or_exported"] is False,
            "owner replay of HPG BoolQ receipt is not byte-identical")

    metrics_root = (HERE / "metrics-v1").resolve()
    metamanifest = (metrics_root / "E380_METRICS.sha256").read_bytes()
    require(digest(metamanifest) == METRICS, "independent BoolQ metrics receipt changed")
    for line in metamanifest.decode("ascii").splitlines():
        pin, filename = line.split(maxsplit=1)
        item = metrics_root / filename
        require(item.resolve().parent == metrics_root and not item.is_symlink()
                and digest(item.read_bytes()) == pin, "BoolQ metrics stage file changed")
    sys.path.insert(0, str(metrics_root))
    grader = import_module("metrics_e380")
    require(Path(grader.__file__).resolve().parent == metrics_root
            and tuple(grader.MODELS) == SLOTS and tuple(grader.MODES) == MODES,
            "BoolQ score axes differ from the receipt")

    groups, _ = doc(args.projection / "owner" / "groups.private.json", 64*1024,
                    source_receipt["owner_grouping_sha256"])
    require(len(groups) == QUESTIONS and len(set(groups)) == source_receipt["components"],
            "BoolQ owner source denominator changed")
    native = source(read(args.author_development, SOURCE_BYTES, SOURCE_SHA), grade=True)
    require(components(native) == groups, "BoolQ original source and frozen groups do not join")
    answers = [row[ANSWER] for row in native]
    logits = numpy.asarray(scores, dtype=numpy.float64).reshape(7, QUESTIONS, 3, 2).transpose(0, 2, 1, 3)
    result = grader.grade(logits, answers, groups)
    report = {"study": STUDY, "protocol_sha256": stage_key(), "metrics_manifest_sha256": METRICS,
              "source_receipt_sha256": PROJECTED_SOURCE, "seven_reader_seal_sha256": args.hpg_seal_sha256,
              "owner_local_numeric_replay_exact": True, "author_keys_and_per_item_scores_exported": False,
              "metrics": result, "scoring_receipts": safe["readers"]}
    return write(args.output, report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("projection", "results", "hpg-seal", "author-development", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "receipt-sha256", "hpg-seal-sha256"):
        parser.add_argument("--" + name, required=True)
    print(score(parser.parse_args()))
