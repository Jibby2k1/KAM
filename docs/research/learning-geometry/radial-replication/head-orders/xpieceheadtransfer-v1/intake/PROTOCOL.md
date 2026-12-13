# Qualification before extracting the transfer panel

Use only archived inputs. The candidate is a different institution and genre from PNNL, with new works and coordinator proxies within an earlier KAM source. It is a transfer test for the head intervention. Do not interpret the archive as a new publisher for the whole project. No model outputs, scoring, network access or adaptive selection.

## Frame and overlap

Read the 35,389 Horizon 2020 projects from the frozen European Commission CORDIS project and organisation export. Check the archived catalogue entry for the matching ZIP URL and COM_REUSE notice. Prior local inventory showed 6,109 distinct coordinator candidates with usable master call metadata after earlier family exclusions in one greedy scan. This is a feasibility estimate before text screening.

Use xpiecegenre-v1's corpus normalizer, family keys and frozen 2,046-ID tokenizer. Reject previous project IDs and coordinator IDs or normalized names from all 1,792 report projects and 1,024 earlier objective projects. Also exclude their normalized titles and full objective digests. Require no full digest match in known prior documents. Use the xpiecejointtransfer-v1 reference set and extend it by the entire xbank-journals-v1 applicant frame, the 1,024 actual journal windows, and full objectives for prior CORDIS families. Include prior PNNL, RFC and World Bank windows, training and development streams. No exactly shared 32-token spans within or across selected windows or with the reference set. Reject even a rolling-hash hit. Independently check exact sequences after extraction.

## Deterministic selection

Visit projects in ascending SHA-256 of UTF-8 "51623:" followed by project ID, breaking ties by ID. Require H2020, a master call, start date, grant DOI 10.3030/ followed by ID, normalized title and one identifiable coordinator. Keep only unique family keys, title and cleaned text digest. Exclude any explicit third-party notice matching the earlier copyright filter. Require at least 700 characters and six of the ten distinct English words used in xpiecegenre-v1. Require at least 64 distinct five-word sequences and strictly below 30% shared with the accumulated pool of all earlier report narratives, prior CORDIS objectives and already accepted candidates. Require byte-exact token roundtrip, then take 151 IDs at the midpoint, rounding the starting position down.

Reserve accepted candidates immediately, including all family, title, text, span and lexical exclusions. Limit each master call to 20 accepted candidates. Pair consecutive accepted candidates within each master call. Output adjacent pairs in the order in which the second member arrives. This fixes the donor as row index XOR 1. Stop at 512 completed pairs and leave pending singletons unused. If insufficient, stop and report. Record private family keys, call, start date and pairing. Supply fresh.npy and fresh-group.npy (sorted zero-based master call IDs, one per work). No release of text, author information or work-level arrays.

Report bounds on dependence from coordinator exclusion, repeated call membership, consortium overlap where observable, and one fixed pairing. Treat the master call as the minimum resampling unit. Changes in pairing, genre and institution can all affect generalization. No prospective forecasting claim.
