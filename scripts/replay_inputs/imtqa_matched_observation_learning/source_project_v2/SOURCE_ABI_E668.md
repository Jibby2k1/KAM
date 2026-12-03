# E668 source packet ABI

Source study `kam-e668-imtqa-native-learning-projection-v1`. All files are owner-local. Directories are mode 0700. Serialized files are compact UTF-8 JSON with a single terminating LF and mode 0600. The primary source owner command authenticates the complete E666 capacity receipt, all six referenced original source objects, exact inherited ancestry, and the owner authorization before materializing anything. It independently replays the source census and matched scheduling.

## Worker

Each `worker/<fit|tune|assessment>` holds exactly `role.safe.json` and `candidates.private.json`. Fit and tune also hold `supervision.private.json`. Assessment has no supervision file or key. The source reader refuses extra files or claims in the role directory.

The role receipt keys are `study,status,role,source_stage_sha256,protocol_sha256,authorization_sha256,e666_stage_sha256,e666_capacity_sha256,e665_stage_sha256,geometry,candidates,supervision,owner_key_in_worker,held_truth_in_worker`. Status is `sealed-owner-local-role`. Both truth flags are false. Geometry is exactly `{banks,requests,candidate_occurrences,gadgets}`; gadgets is null only for assessment. Role receipt object claims are `{file,bytes,sha256}`. The supervision claim is null for assessment.

| Role | Banks | Requests | Candidate occurrences | Gadgets |
|---|---:|---:|---:|---:|
| fit | 119 | 248 | 10,082 | 124 |
| tune | 34 | 68 | 2,350 | 34 |
| assessment | 74 | 152 | 6,706 | null |

The candidate object has `banks` and `requests` lists. Bank rows have exactly `{bank,passages}`. Request rows have exactly `{request,bank,query}`. Both lists are separately sorted by lowercase opaque 64-hex HMAC handle. Each request links to exactly one complete bank. All passages are in original first-occurrence logical cell order. Every passage is the frozen E665 true-carrier `passage: ` document, and every query is exact `query: ` plus the original Mandarin utterance. Passage documents contain exactly the original scalar cell value and the answer-independent row/column attachments. Semantics such as pure-data target eligibility are absent from these packets.

The supervision object has exactly `{gadgets,endpoints}`. Gadget rows are in the frozen E666 whole-gadget mixed digest order and have `{requests,gold,row_rivals,column_rivals,mixed_lane}`. The four coordinate fields are pairs of 0-based integers. The request pair indexes the sorted request array and follows the original query occurrence order within the gadget. Gold and rival values index each complete bank's original logical cell order. The two queries share the same bank. Row-rival and column-rival pairs reverse the same two negative ordinals. The four original gold and negative ordinals are distinct. The mixed lane is `row` for the first half, `column` for the second half. Endpoint rows in request order have `{target,row_rivals,column_rivals}` with complete strictly qualified physical lane lists in ascending original candidate ordinal. These endpoint rows are present only for fit/tune.

Use `load_worker(directory, receipt_sha256, *, role, source_stage_sha256, protocol_sha256)` directly from `project_e668.py`. It returns the authenticated role receipt, candidate payload and fit/tune supervision or null. `candidate_geometry(payload)` supplies ordered maps of widths keyed by bank and request. `supervision_edges(candidates, supervised)` expands the three arms to `[query,gold,negative]` lists in exact gadget execution order. Its keys are `row-rival-only`, `column-rival-only` and `mixed`. It checks per-gadget and aggregate exposure equality and distinct query–negative bindings. Exact token collisions are a later numerical encoder responsibility.

## Local held grader

`owner/assessment` has exactly `key.safe.json` and `key.private.json`. The key is a list aligned to the complete opaque assessment request order. Each row is exactly `{request,component,target,row_rivals,column_rivals}`. Components are independent role-domain HMAC handles for the frozen project grouping. The worker's bank handle is the exact table identity for table weighting. Every case in one bank has the same component. None of the owner source IDs appear in this key.

The assessment owner receipt fields are `study,status,role,source_stage_sha256,protocol_sha256,authorization_sha256,e666_stage_sha256,e666_capacity_sha256,e665_stage_sha256,geometry,assessment_worker_receipt_sha256,assessment_candidates_sha256,assessment_components,grade_key,allowed_worker_input`. Status is `sealed-owner-only-assessment-key`. Role is assessment and component count is 52. `grade_key` is the usual exact object claim. `allowed_worker_input` is false.

After authenticating complete score artifacts and the assessment worker packet, call `load_held_owner(directory, key_receipt_sha256, worker_receipt, worker_receipt_sha256, candidates)` from the separate owner grader. It returns the authenticated local receipt and key rows. Neither the role reader nor the model scorer calls this owner-only path.

The projection root `projection.safe.json` contains only digest links and checks. The separate mode-0600 `owner/native-reference.private.json` commits exact original role/file digests, table IDs, source question IDs and ordinals, reference labels, logical bank order and chosen native gadgets. This private crosswalk is unnecessary for scoring or grading. Its commitment and a hash of the per-run HMAC secret appear only in the owner projection receipt. The unmodified source parent and prospect are separately verified.
