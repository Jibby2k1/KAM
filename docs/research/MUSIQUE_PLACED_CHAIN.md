# Can the native MuSiQue panel compare two and four hops away from block zero?

The lexical challenge identified 30 eligible linked four-hop questions before the placement, edit and title exclusions. It retained only seven. The 8K protected gain was also much smaller than at 4K on the available two-hop comparison. This follow-up checks how many fresh four-hop questions become evaluable when serialization guarantees that the whole earlier chain is outside block zero. [Original MuSiQue results](MUSIQUE_LEXICAL_CHALLENGE.md)

Use the same fingerprinted publisher train member as evaluation-only material for the HotpotQA-trained adapters. Exclude question IDs, normalized wording, source content and titles previously reserved, including all source documents and fillers from the 128-question lexical challenge. Retain naturally supplied distractors containing no gold answer alias. Use only the frozen lexical scorer to select similar foils. Keep linked and unlinked strata separate.

Build the two-hop and four-hop inputs with the same carrier format. Put 128 to 384 background tokens before the labeled earlier chain according to a fixed question-ID hash. Keep the endpoint choices, both answer orders and total token count fixed. Audit the bridge after tokenization and build an equally long background replacement for every removed earlier span. The first 64 tokens and endpoint suffix stay the same in the intact and edited inputs. The four-hop chain uses three earlier passages with the same 76-token per-passage budget from the lexical challenge. Report the distribution of realized earlier positions by depth.

Freeze no more than 64 examples per linked status and require at least 16 per status for each depth. A GPU comparison requires both depths and all four cells. Measure mirrored accuracy on the intact panels and report the matched earlier-versus-background effect separately for each depth, width and inference policy. The preparation job reads no neural predictions.

## Feasibility result

HPG CPU job 53268526 found 11 linked and 84 unlinked four-hop questions after lexical eligibility and the additional reservation of the previous challenge. The matched placement and replacement audit retained six linked and seven unlinked four-hop questions. Both two-hop groups reached 64. The four-hop panel failed its 16-per-status entry criterion and was left unscored. This gate calls for more source questions or a separately designed depth protocol. [Original eligibility receipt](../../results/general_benchmarks_evidence_loss/mu-placed-eligibility.json)
