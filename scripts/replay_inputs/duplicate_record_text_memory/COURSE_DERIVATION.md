# What counting a copy does to a prediction

Imagine one memory record favors the byte `A` and another favors `B`. Both have the same score. A flat softmax cache gives each byte half the mass. If four stored copies point to the same `A` record, this cache now gives `A` 4/5 of its mass. The source-aware cache still uses one record's worth of mass for `A`. A distinct earlier offset remains a distinct record, even if it also concludes with `A`.

Let the duplicated record have exponential score $a$ and value $v$. Let all the other records have pooled mass $r$ and average value $u$. The original read is $(av+ru)/(a+r)$. After the multiplicity becomes $k$, the read changes by

$$
\frac{(k-1)ar}{(ka+r)(a+r)}(v-u).
$$

With positive masses and more than one copy, the read moves toward $v$. If the other records all support the same byte, $u=v$ and the output cannot move. Taking the average instance mass within each exact-identity group divides the clone mass by $k$. This restores the original read regardless of which byte turns out to be correct. The result establishes redundancy invariance for exact record copies. It leaves open how much an approximate identity gate should merge near matches or independent sources. These identities are verified in Lean.

A change in expected accuracy can go either way on real text. A copy of a record that predicts the actual next byte improves that case's proper score. The same operation hurts when the copied record suggests a different byte. This is why the evaluation selects the record from the prefix, holds the text fixed, and reports both the change in the predicted distribution and log loss on independent books.
