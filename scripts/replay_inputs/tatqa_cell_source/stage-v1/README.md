# TAT-QA exact cell-source commissioning

E676 authenticates a small author development object and counts qualifying exact-cell comparisons. Its proposed floor is 24 observable components with both axis rivals and eight with two independently authored opposing-corner queries. Its source counts support a separately reviewed design decision. Report-level independence and cross-project report ancestry still require their own evidence.

## Read-only replay

Use Python 3.11+. Metadata replay reconstructs all 14 Git trees and independently authenticates publication metadata for the development object and official mapping reader. The fixture generates every label and table and includes the exact owner input and output seals.

```sh
shasum -a 256 -c E676_STAGE.sha256
python3.11 -B - <<'PY'
from pathlib import Path
from census_e676 import source_lock, verify_tree
print(verify_tree(source_lock(), Path('TATQA_GIT_TREE.metadata.json').read_bytes()))
PY
python3.11 -B fixture_e676.py
```

## Owner-only commissioning

After reviewing the source protocol, capture the single author development file to an owner-only directory. The procedure uses the pinned development URL and requires HTTP 200, exact length and exact Git blob. It does not require a repository clone or any other split.

```sh
umask 077
curl --disable --silent --show-error --fail --proto '=https' --max-time 30 \
  --max-filesize 1637431 --write-out '%{http_code}\n' \
  --output tatqa-dev.private.json \
  'https://raw.githubusercontent.com/NExTplusplus/TAT-QA/870accc41953dcde885aabeb963d94aabdc0fbc3/dataset_raw/tatqa_dataset_dev.json'
shasum -a 256 tatqa-dev.private.json E676_STAGE.sha256
python3.11 -B census_e676.py --stage-sha256 EXACT_STAGE_SHA256 \
  --development tatqa-dev.private.json --development-sha256 OWNER_CAPTURE_SHA256 \
  --output development-source.safe.json
```

The census first authenticates the exact edition and the author denominator of 278 contexts with 1,668 questions. It then reports rectangular layout, exact author coordinate/literal agreement, observed component size and both-axis and opposed-corner counts. Review rate-limiting geometry and source lineage before planning a later run. A source count is neither model performance nor cross-report generalization.

Other candidates were screened from primary descriptions. KorWikiTQ offers Korean matrices with article links and a CC BY-SA release. Its documented answers do not establish original coordinates. MultiHiertt provides author table evidence indices in hierarchical HTML, with a more involved cell reconstruction and a span-selection cap in annotation design. AIT-QA offers explicit row and column header paths and an airline-domain source. Its public response labels are answer text and its 116 tables come from a small set of reporting issuers. HiTab's publisher family was previously used in E475 source qualification. [KorWikiTQ release](https://github.com/LG-NLP/KorWikiTableQuestions) · [MultiHiertt author paper](https://aclanthology.org/2022.acl-long.454/) · [AIT-QA release](https://github.com/IBM/AITQA)
