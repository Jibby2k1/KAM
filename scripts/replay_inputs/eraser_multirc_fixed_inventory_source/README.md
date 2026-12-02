# Free-form MultiRC question evidence qualification

ERASER publishes MultiRC rationale spans at the question level and repeats them over answer options. The qualification retains originally ordered full sentences as candidates. It requires exact support assignment agreement across positive options and across released evidence groups. Two questions qualify as a strict pair if both demand exclusive support from the one unchanged document. Conservative connected components bind exact and normalized document copies and normalized repeated questions across roles before pairing. The reader options are neither features nor extra evidence labels in the proposed ranking task. [Author paper](https://aclanthology.org/2020.acl-main.408/) · [Locked source selection](final-v3/PROSPECTIVE_E435.md)

| Role | Eligible units | Scope |
| --- | ---: | --- |
| Original train, fit | 2,466 questions across 297 components | Disjoint from tuning and both held splits |
| Original train, tuning | 779 questions across 95 components | Model selection only |
| Publisher validation | 54 strict pairs | Held from fit and tuning |
| Publisher test | 79 strict pairs | One below the 80-component primary floor |
| Validation and test pooled | 133 strict pairs | Exploratory shared-inventory study |

The authenticated public archive contains 400 train, 56 validation and 83 test documents. No source document or exact normalized question joins the released roles after the frozen diagnostics. A first parser stopped on the publisher's document basenames with spaces and the archive's `.gitignore` metadata. The limited header update accepted those exact path classes. A second stop identified three blank answer options, all in training. The final replay kept them in source identity checks and excluded their affected question groups from eligibility. These amendments preserve the original test gate, rationale rule and train-only split. The exact input archive and all three source versions remain independently verifiable. [Safe source census](receipts/e435-multirc-source-census-v3.safe.json) · [Final replay](final-v3/README.md)
