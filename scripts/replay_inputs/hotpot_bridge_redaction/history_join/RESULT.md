# Recovering prior HotpotQA contexts

The publisher join recovered **4,080 of 4,080** historical questions and reproduced the exact normalized question hash for each. It identified **3,181** distinct full displayed articles whose hashes match the archive. The broader reservation adds **261,294** exact exclusion keys across question contexts, including title, body and sentence identities. [Registered protocol](PROTOCOL.md) · [Original history projection](../source/README.md#recovered-historical-scope)

| Publisher file | Matched questions | Context article occurrences | Context sentence occurrences |
| --- | ---: | ---: | ---: |
| Train shard 0 | 1,885 | 18,825 | 79,811 |
| Train shard 1 | 1,991 | 19,867 | 83,101 |
| Validation | 204 | 2,040 | 8,899 |

The conservative reservation covers all publisher articles associated with the matched questions. The directly verified displayed articles are a subset. The source does not establish which other context articles were shown, or recover exact boundaries for every previously displayed excerpt. The native bridge test keeps this historical role open for final exposure verification.

Two local validation projections reproduced the same private and public bytes. The two independent HPG CPU joins **54290553** and **54290555** authenticated both publisher train files and the local validation hash commitment. The jobs completed in 14 and 12 seconds and reproduced the aggregate SHA-256 `974e8800bed8c26b7c253288070883b35b55a26767189ea141f8364e5862a5c4`. No publisher text or case rows were copied off HPG. [Aggregate receipt](publisher-join.safe.json)
