# E176 source occupancy and audit replay

The prospective protocol distinguishes the 64-update endpoint, a measured
fit-time-matched endpoint and a dev-selected matched-acquisition endpoint.
There are no E176 model scores in this package. The local source phase
qualified 256 independently selected PG-19 books from publisher train
and 80 old source groups from the original released WikiText and
CodeSearchNet validation objects. Two windows are taken per fit book,
one from every other group. All 464 windows have 513 Llama tokens. This
study's dev and held PG-19 groups are withheld from E176 and from the
known project book reservations. The publisher's own evaluation splits
were left outside this new roster. Pretraining exposure is unverified.

The 29-page official metadata receipt pins 28,602 objects and the 304
immutable candidate/reserve rows by a private roster digest. The 256
primary source bodies were enough, at a combined 69,459,350 bytes.
The two old source members consumed 31,399,764 bytes. The old validation
capacity census left 28 Wiki articles and 260 Python repositories for
24 and 32 held selections respectively, after the normative prefix/role
cut. The exact scan found no matching 513-token window at 25,048,928
positions across the six verified historical PG-19 roles and E160 data.
This scan includes retokenized historical windows with checked publishers
and exact archived token arrays where available.

## Custody-host final verification

The local source seal flags anchor audit incomplete. The CPU-only
checker reads authenticated prepared source documents and nine original
tapes, requires the original anchor manifest, and writes only aggregate
counts and key-free provenance. The prepared anchor model weights and
past fit or benchmark outcomes are unnecessary. Supply both separate
private source directories, source-seal SHA, and the private code repo
mapping digest. Run on an authorized custody host with Python 3.11
and NumPy.

```sh
python -B check_anchor_tapes.py \
  --fit-source "$PRIVATE_FIT_DEVELOPMENT" --held-source "$PRIVATE_HELD" \
  --source-seal-sha "$EXPECTED_INITIAL_SOURCE_SEAL" \
  --anchor "$ORIGINAL_REGISTERED_ANCHOR" \
  --code-archive-repo-projection "$PRIVATE_VALIDATION_CODE_REPO_MAP" \
  --code-archive-repo-projection-sha "$EXPECTED_MAP_SHA" \
  --output "$NEW_COUNT_ONLY_ANCHOR_RECEIPT"
```

Confirm exact token and old-document family audit booleans are both true
before creating an admitted data seal. Use the two identical local source
seals as preregistered controls. Create the released source readiness seal
at a new destination to preserve provenance.

```sh
python -B finalize_source.py --preadmission "$PREADMISSION_SEAL" \
  --expected-preseal "$EXPECTED_INITIAL_SOURCE_SEAL" \
  --audit "$NEW_COUNT_ONLY_ANCHOR_RECEIPT" --expected-cpu-audit "$NEW_AUDIT_SHA" \
  --output "$ADMITTED_SOURCE_SEAL"
```

`anchor_checker_fixture.py` independently generates a clean admissible
configuration and two negative cases, one exact nonaligned token overlap
and one native Wiki family overlap. No original token rows, book IDs
or repository names are included in the safe package.

Sources: [PG-19 publisher release](https://github.com/google-deepmind/pg19),
[WikiText corpus documentation](https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset),
[CodeSearchNet author repository](https://github.com/github/CodeSearchNet).
