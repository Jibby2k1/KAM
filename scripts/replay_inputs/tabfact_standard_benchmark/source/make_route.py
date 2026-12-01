"""Recreate the exact private source transport manifest from author metadata only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
COMMIT="2ab782ba42b5808076ac91fec846473aa5315a79"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    base=a.prior_root/"metadata"
    meta=ROOT/"metadata"
    small=json.loads((base/"small_test_id.json").read_bytes())
    tree=json.loads((meta/"tree.json").read_bytes())
    assert not tree["truncated"]
    t={x["path"]:x for x in tree["tree"]}
    files=("collected_data/r1_training_all.json","collected_data/r2_training_all.json",
           "tokenized_data/full_cleaned.json","processed_datasets/tsv_data_horizontal/small_test.tsv",
           "processed_datasets/tsv_data_horizontal/meta.json","data/complex_test_id.json","data/simple_test_id.json")
    paths=[*files,*(f"data/all_csv/{x}" for x in small)]
    pins={k:{"git_blob":t[k]["sha"],"bytes":t[k]["size"]} for k in paths}
    assert len(pins)==len(paths)==305 and sum(v["bytes"] for v in pins.values())==34999737
    data={"commit":COMMIT,"tree_metadata_sha256":sha(meta/"tree.json"),"protocol_sha256":sha(ROOT/"PROTOCOL.md"),
          "installed_metadata_sha256":{n:sha(base/n) for n in ("small_test_id.json","val_id.json","train_id.json",
                    "test_id.json","table_to_page.json","run_BERT.py")},
          "official_new_code_sha256":{n:sha(meta/n) for n in ("preprocess_BERT.py","preprocess_data.py")},
          "source_byte_count":34999737,"files":pins}
    with a.output.open("x") as out:
        json.dump(data,out,sort_keys=True,indent=2);out.write("\n")
    assert sha(a.output)=="9d7472941f81b47f901aa3f0b4473bebf435b4769cc5977df7604d7d70592509"


if __name__=="__main__":
    main()
