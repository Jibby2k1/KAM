# Natural Questions training-source recovery from the official converted archive

The original Google Cloud objects could not currently be verified from HiPerGator. Source-only recovery uses the public `default/train-*` members of `google-research-datasets/natural_questions` at commit `e8103d566bef4154c2c12b17c6095ec5275840cc`. That revision is the source repository's migration from its loader to Parquet. Its public metadata contains 287 train objects and seven distinct validation objects. The train split has 307,373 examples, with 55,505,138,617 compressed object bytes. The repository follows CC BY-SA 3.0. The validation files and any treatment or benchmark results are excluded from new acquisition. [Exact repository metadata](https://huggingface.co/api/datasets/google-research-datasets/natural_questions/revision/e8103d566bef4154c2c12b17c6095ec5275840cc) · [Training member tree](https://huggingface.co/api/datasets/google-research-datasets/natural_questions/tree/e8103d566bef4154c2c12b17c6095ec5275840cc/default) · [Google dataset license and releases](https://ai.google.com/research/NaturalQuestions/download)

## Source equivalence and archive scope

The immediate predecessor commit `19ba7767b174ad046a84f46af056517a3910ee57` contains the original loader with SHA-256 `cbc82dfc900370d6675c08c762f18d6b89a4c51347f444e60d729b92f840a2b0`. It reads the 50 Google `v1.0/train/nq-train-{00..49}.jsonl.gz` files, retains original raw HTML, title, URL, document token words and UTF-8 byte offsets, long-candidate coordinates and selected candidate index. It converts publisher IDs to decimal strings, preserves question words, stores `NONE` as the missing class `−1`, and stores a convenience short-answer text derived from HTML. Restore the integer IDs and candidate/short coordinates, recover `−1`/`0`/`1` as `NONE`/`NO`/`YES`, and use the original raw HTML/annotation/token coordinates to reconstruct the answer. The generated convenience text is ignored. The prospective check relies on structure retained by this official conversion and verifies represented byte and token geometry in each qualifying row. There is no claim that a Parquet member identifies the same original compressed GCS object or reproduces the original shard boundaries. [Immediate predecessor builder](https://huggingface.co/datasets/google-research-datasets/natural_questions/blob/19ba7767b174ad046a84f46af056517a3910ee57/natural_questions.py) · [Official format](https://github.com/google-research-datasets/natural-questions#data-format)

Retain the original registered ASCII domain `kam:nq:publisher-train:fresh-source:v1:shard:` and sort the 287 official Parquet **basenames** by SHA-256 of the domain and basename. This defines a new source authority, with the same rank rule applied to the conversion's own train members. The metadata-only `hf-default-train.authority.v2.json` SHA-256 `e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739` records all exact Git LFS object SHA-256 and size pins. Authenticate each complete member before a Parquet footer, row-group projection, or per-row parse. The fixed prefix ladder is 6, 12 and 24 members. The first six already nominated remain unchanged. Fix the longer prefixes before any training rows or Parquet file footers are opened because the converted archive has substantially more and smaller shards than the Google Cloud release. The successive prefixes require exactly 1,143,087,311, 2,336,308,009 and 4,672,587,793 compressed bytes. The 24-member maximum is below the original 5,274,645,444-byte acquisition ceiling by 602,057,651 bytes. The official split-level row count implies about 1,071 records per shard on average. Individual ranked file counts remain unverified until the authorized source pass.

| Rank | TRAIN basename | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| 1 | `train-00256-of-00287.parquet` | 196722462 | `c8441ca32cf8ad9767b2eea8465ef8b9c917cae64c136329a0065a81f5a8a435` |
| 2 | `train-00121-of-00287.parquet` | 196952306 | `b4708aaea2660846b808965187b02994110a8e32b12b509c37484f6d19c5da2b` |
| 3 | `train-00191-of-00287.parquet` | 188012519 | `75d75aee5effbbe46e0a08ae9ad8a0dd853ab91e80c2ba90ab0d54d88ec0196d` |
| 4 | `train-00182-of-00287.parquet` | 187648214 | `6b08d47f05ccadea6e34bc0d337ff779fd63a6b716b1c43409614c55f37b231c` |
| 5 | `train-00251-of-00287.parquet` | 188092753 | `5a1f0ab27ef4d0c23f7c8a6c630cb3efd782d626a25ec66486ddbfa3002576bf` |
| 6 | `train-00195-of-00287.parquet` | 185659057 | `a1270370fe43b9735d1052c9d6c35ced522fe47fcaf6412c5867ca5f327ce015` |
| 7 | `train-00092-of-00287.parquet` | 193232414 | `df3573e8bc428f6377bb82345039654a210eebc8ac12475dd9e8922f4648cb6e` |
| 8 | `train-00056-of-00287.parquet` | 198777414 | `e108faabc14618acc9dbf231c49f52f4e366498c45824d639d76dff1b63a84d2` |
| 9 | `train-00190-of-00287.parquet` | 194553525 | `e92fcdaea412cdfa76acade17802cf7c1f4aaa2b8fa8f4411c86bb53a7d7eebc` |
| 10 | `train-00113-of-00287.parquet` | 203191279 | `0de54df657ab8ed0996506cf053e9b300277d7322f83fc4a7de8b53c8a2012d2` |
| 11 | `train-00264-of-00287.parquet` | 202515514 | `19688e557cc963326e148f8fd1f5fc2dd5a1f1c4abc5576c981012b0df2a76df` |
| 12 | `train-00278-of-00287.parquet` | 200950552 | `2e3b9991d15c5b73214e69f831871777206ff3469410c95c25e3050e2350255a` |
| 13 | `train-00086-of-00287.parquet` | 196154255 | `7a58add1cda2beec3a8105787e60c98b200ac9b799e94670bf0564711622b894` |
| 14 | `train-00155-of-00287.parquet` | 186425930 | `ec771a11f83486ef5887b9d6fb1acb0f07e0ee8e34965104341e516d9893547d` |
| 15 | `train-00060-of-00287.parquet` | 191383405 | `0a49de437af1912fbce7d360a7e1864df69ed6e6f3ae1e797413f47aa7f7d8c1` |
| 16 | `train-00257-of-00287.parquet` | 197736426 | `b14954d90eeb5d0fa5622fc25a4b2f2aeb0493f3ecc3dc8de684c53b08b1c632` |
| 17 | `train-00009-of-00287.parquet` | 196511899 | `4338fd98773dda7e647153ed49f3ab40cf0089f49741d6cc312a2a2f98730e8a` |
| 18 | `train-00091-of-00287.parquet` | 188521522 | `fb1c05cb82964bbd863a163666f9b6427e548756e134a9c8834399f1a3a5a7de` |
| 19 | `train-00252-of-00287.parquet` | 197549993 | `33c9989f7fbb567bf9cc44d0d9a5c1ff0cf57ad51a61bc7c174757c174edb82f` |
| 20 | `train-00176-of-00287.parquet` | 196522036 | `d97eea3a43319dc2fd878ad8790cb0606fe9d0bd88a2ebb97bc1445639644f0c` |
| 21 | `train-00149-of-00287.parquet` | 194551335 | `b5838d9d6d6106cf2345471f98bd41691fb482ca0d0b4d75edd01e126542af7c` |
| 22 | `train-00179-of-00287.parquet` | 199769517 | `a71ce13503ff619a545391d162a8f7cc9b64490cf2489f82c1253e93117f4747` |
| 23 | `train-00043-of-00287.parquet` | 191716668 | `4cfe680fe57b2c8a61fca7d994c81b8835b2ea8ad4fd61066933b5f48206a976` |
| 24 | `train-00123-of-00287.parquet` | 199436798 | `4fead5555e9ffc8a9c1d13570c6b38604d30c2f908a7b541a73dbec4713d4da9` |

The original two-pass graph and literal evidence-geometry rules apply to the recovered raw fields. Build identity closure over every admitted Parquet member before source qualification, use known historical coverage and record any unavailable extension, then count one exact independent component representative across both width bands. Complete-body equality is an exact source audit, while exact optimizer-window search and named historical body projections are independent layers when available. Stop at the first passing registered prefix with 56 candidates in each width band. Expand from six to twelve or from twelve to twenty-four only after the previous capacity check is below the fixed gate. A pass after six prohibits reading later files for this prospect, irrespective of whether they are present locally. A separate owner-only option seals the exact 8 engineering and 48 confirmation representatives per band. This source check supplies no scores, fitted mechanisms, inference or experiment outcomes.

## Lower-priority alternatives

The SaulLu HTML mirror lists all six original-looking training names under revision `2b12fc88f0c661409b85a55136dfd1f030a9cf67`. Their Git LFS objects range from about 324–345 MB and disagree with every registered original object in both size and digest. Its public metadata cannot distinguish repackaging from HTML filtering or other transformation. Do not assume correspondence. The artefactory raw listing documents a simplified training member and full development only. Neither artifact replaces the independently pinned official conversion. [SaulLu mirror metadata](https://huggingface.co/api/datasets/SaulLu/Natural_Questions_HTML/tree/2b12fc88f0c661409b85a55136dfd1f030a9cf67) · [Artefactory release notes](https://huggingface.co/datasets/artefactory/natural-questions/tree/main)

## Invocation for the owner stage

Include the exact driver, schema inverter, original parser/geometry/graph/manifest modules and recorded archive helper source on `PYTHONPATH`. Source files are local staged Parquets under their canonical basenames. Explicitly seal a new version of this prospect and its dependencies before running the real census. The verified model directory is used only for the original tokenizer files. Run a generated PyArrow fixture separately before acquisition or inference. Metadata collection and every fixture in this package use no real source rows.

The acquisition script installs only files whose public LFS SHA-256 and bytes match, runs at most two transfers simultaneously and reuses existing exact owner files without overwrite. On a failed capacity prefix, the same command may acquire the next already specified prefix.

```sh
bash acquire_hf_train.sh "$metadata_authority" "$parquet_owner_directory" 6
python -B run_hf_train_census.py \
  --protocol "$sealed_hf_prospect" --protocol-sha256 "$hf_prospect_sha" \
  --authority "$metadata_authority" --shard-root "$parquet_owner_directory" \
  --nq-manifests "$repo/results/general_benchmarks_evidence_loss" \
  --tokenizer-root "$registered_tokenizer_parent" --max-prefix 6 --out "$new_owner_output"
```

Optional extra ledger and provisional role-seal flags use the prior driver ABI. The wrapper authenticates the known authority, retains train-only checks and prints only its safe aggregate hash.
