# Keep the base probability when memory has no matching value

Let the count model assign the next byte distribution P. Earlier records emit a subset S of possible bytes. After grouping repeated values, the cache vote C is a probability distribution on S.

An unrestricted mixture spends a share g of total probability on C. It gives Q = (1−g)P + gC. Every byte outside S loses the same fraction of its base probability. Also, the mass of S can only rise when g increases. This is favorable if the shortcut tends to find the answer more often than the base distribution expects.

The support-preserving mixture spends a share g of P(S), the probability the base had already assigned to S. For a byte in S it uses Q = (1−g)P + gP(S)C. For a byte outside S it keeps Q = P. This keeps the distribution normalized and every outside-byte probability unchanged. It also declines all gains that require changing P(S).

For example, let the base probabilities of A, B and C be 25%, 15%, and 60%. Suppose the cache votes 85% for A and 15% for B. At a 50% gate, unrestricted mixing assigns 55%, 15%, and 30%. The support-preserving mix assigns 29.5%, 10.5%, and 60%. The interactive example lets you change g without altering either distribution. [Interactive example](https://www.raulv.dev/KAM/research-archive.html#support-preserving-cache)

If the actual byte is in S, the log-score gain splits into two factors. The model can improve the probability that the answer is anywhere in S, and it can improve the ranking conditional on the answer being in S. For a miss, the comparable event is whether the answer is outside the set. This decomposition follows by multiplying the conditional probability by the event probability and taking logs. The computed intervals pair the same source units. The proof concerns distributions and outcomes on a fixed set. Learning which records to include in S is a separate problem. [Seven Lean theorems](SupportPreservingRead.lean) · [Compiler audit](lean-verification.txt)

The base count model uses seven context bytes and 1,048,576 fixed WikiText training labels. Controllers see only historical WikiText validation articles, with document-level fitting and calibration roles. The evaluation uses sixteen fresh external documents, clear of the 128-byte intervals audited against earlier selected windows. The current study counts repeated record outputs once for base support mass. Training addresses remain exact, causal suffix matches. [Registered protocol](PROTOCOL.md) · [External window audit](external-receipt.json)
