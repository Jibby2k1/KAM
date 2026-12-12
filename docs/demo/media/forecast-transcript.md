# Can a better forecast teach a better model?

Silent film · 36 seconds · All gains are in millinats per total next-token prediction.

**00:00** The decoder predicts the next word. A second source can copy older words.

**00:04** Two gates see the same words, but use different clues to decide when to copy.

**00:08** We averaged their probabilities on 85 new lessons. Both gates lost to the blend.

**00:12** The gain over the better gate is the bonus minus half the gap between the gates.

**00:16** What happens when the next word is missing from memory?

**00:20** Those misses account for almost the entire gain over Peak.

**00:24** In a separate test we used the blend to teach a decoder, then removed memory.

**00:28** Compared with self-teaching, the student predicts group membership better.

**00:32** It loses more on the word within that group. Self-teaching wins overall.

The blend gained 3.400 over Peak on Programming Historian, with 3.392 coming from misses. The second experiment compares two teachers on three previously examined panels. The memory student lost 2.524, 2.035 and 1.715 against self-teaching on Web, APNIC and DataCite. All scores are averaged across three training seeds.
