# Identity audit before the prefix experiment

On December 13, 2026 I compared the three inputs byte for byte with the preceding context experiment and their intake files. The intake builders, rosters and arrays passed their respective SEAL.sha256 digests. Every row contains 151 tokens. A permutation with no fixed points within each of the three arrays therefore assigns a different document to every row.

| Intake | Rows | Distinct first tokens | Distinct first four tokens | Distinct first eight tokens |
|---|---:|---:|---:|---:|
| CORDIS objectives | 1,024 | 558 | 1,021 | 1,024 |
| Seattle | 257 | 202 | 255 | 257 |
| Long Beach | 276 | 217 | 274 | 276 |

* For grants I checked every project ID and cleaned objective SHA-256 in the xpiecegenre-v1 roster for uniqueness. I reopened the CORDIS project archive and verified the digest of every corresponding cleaned objective and the presence of each decoded window in that objective.
* For meetings I verified unique meeting IDs, dates, video digests, item digests and decoded window digests within each city in xpiececityhold-v1. Every decoded window matched its corresponding roster SHA-256. These checks depend on the sealed intake for the meeting identities.
* The shared stream tokenizer SHA-256 was 2b1af91495ab50e0842ceb98b7fe2abbbdfb22f7bfb581134aa8a535815741d4. I decoded the token windows by reversing the two-index vocabulary shift and subtracting 256 from each encoded byte character.

This establishes document separation conditional on a valid within-array derangement. It does not imply topical independence. With nine preserved tokens ending at zero-based position i, the replaced prefix contains i−8 tokens. All positions from 16 onward necessarily change at least one token. Earlier replacements can be identical even with distinct documents.

## Input SHA-256

~~~
a19629f52522f41c0229b5ae8f1946ff70931b5b4da1c8b81fa8d4168372ba15  objectives.npy
db33cd81958d78bb7f1628012b660a993d69b0afbabf0c3e20d9f12197770d32  seattlecitycouncil.npy
f29c75a586bf9e7955275e28a2e5fbe2cc2aff103a3900bdedde567666a7615a  longbeachcc.npy
~~~
