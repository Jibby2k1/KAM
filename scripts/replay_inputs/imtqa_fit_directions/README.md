# E670 common and specialist fit directions

The diagnostic authenticates the already selected E668 ranker v2, fit lock and full original fit carrier. It re-encodes only that fit role with the unchanged E665 reader and requires the entire E668 fit feature receipt to match. No optimizer is invoked. No tune or assessment role path, label, score or owner key is accepted. The prior fit seal contains tune provenance, but the procedure never opens a tune carrier or score file.

The positive direction used in the report is descent `d = −g₀`. The two cases use the original stored base margins or replace those margins by zero for the initial derivative only. For row and column directions compute their mean c and half-difference h. Report signed parallel projection onto the unit c, orthogonal norm, and projection along the part of h orthogonal to c. Initial descent fractions use the arm's own descent norm. Saved fit fractions use the registered fit radius. A normalization with nonpositive certified lower norm produces a null diagnostic. The internal vectors stay private. The reported first-order proxy is the exact linear model's maximizing radius-r vector in each initial descent direction. The proxy distance, cosine and linearized gain are descriptions of the frozen endpoints.

The fixture and owner computation independently verify the exact two-question diagonal dyad identity on every scalar coordinate using stored E5 binary32 values as rationals. For the original responsibility pair p,q and feature contrasts x,y, the weighted row-minus-column descent is proportional to `((p+q)/2)(x−y)+((p−q)/2)(x+y)`. The second norm describes the term present because the two responsibilities differ. Its size alone does not identify specialization or a hidden-model mechanism. Initial anchored norm and switch certificates are matched against the enclosed parent values. Bounds and alignments use the authenticated parent chart and the same outward interval helpers.

## Verification

~~~sh
sh check.sh /absolute/python3.11 /absolute/e668/ranker-v2
~~~

The generated suite includes equal and unequal within-query anchor margins, a zero common direction, a corrupted exact feature witness, and full fit geometry with 47,616 independent scalar two-switch checks. It also verifies a separate scenario of approved and rejected authorization shapes without owner resources. Timing of generated checks is descriptive.

## Owner-local invocation

Create a dedicated owner-mode-0700 output parent. The authority document must be mode 0600 and contain these exact fields, with the documented digests supplied for the independently authenticated fit.

~~~json
{"study":"kam-e670-imtqa-fit-direction-v1","status":"approved-owner-local-fit-direction-only","protocol_sha256":"<E670 prospect digest>","stage_sha256":"<E670 stage digest>","e668_ranker_stage_sha256":"054a2ddce433cb8fa34a371bb814d405143a5d062d7ac52ed92af9a4677ac7cd","fit_lock_sha256":"65855363c108ce51270a01f8e642005c9640da2b45850ca83a72d7b30c426880","fit_role_receipt_sha256":"<fit receipt digest>","fit_worker_encoding_allowed":true,"optimizer_allowed":false,"tune_or_assessment_access_allowed":false}
~~~

~~~sh
python3.11 -B run_e670.py \
  --protocol "$PROSPECT" --protocol-sha256 "$PROSPECT_SHA" \
  --authorization "$AUTHORIZATION" --authorization-sha256 "$AUTHORIZATION_SHA" \
  --stage-sha256 "$E670_STAGE_SHA" --e668-ranker "$E668_RANKER_V2" \
  --source-stage "$E668_SOURCE_V2" --e665-stage "$E665_STAGE" --assets "$E665_ASSETS" \
  --fit-dir "$E668_FIT_DIR" --fit-lock-sha256 "$E668_FIT_SHA" \
  --fit-worker "$FIT_WORKER" --fit-role-receipt-sha256 "$FIT_ROLE_SHA" \
  --output "$FRESH_SAFE_PATH"
~~~

The sealed E670 prospect leaves native role access to the authorized owner. This package itself contains only code, public pins and generated output.
