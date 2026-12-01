# One answer view with a two-view fallback

For one claim, let $d_0=A_0-B_0$ and $d_1=B_1-A_1$ be aligned margins from the two option orders. The two-view reference is $m=(d_0+d_1)/2$. Fit a checkpoint-level bias $b$ as the median of $(d_0-d_1)/2$ on the fit components. The first score after correction is $c=d_0-b$.

For each calibration component, compute $R_g=\max_{i\in g}|c_i-m_i|$. Freeze $t$ as the 62nd smallest of the 64 maxima. For each new claim, compute only $d_0$ initially. When $|c|>t$, accept its sign. Otherwise compute $d_1$ and return the strict sign of $m$. A zero score is a tie. If the error bound $|c-m|\le t$ holds, the strict inequality rules out a sign reversal or a tie on the accepted branch. The empirical procedure can admit claims outside that bound, so it measures the actual disagreements on held groups.

For example, with $b=-1$ and $t=2$, a first margin $d_0=2$ gives $c=3$ and is accepted. A first margin $d_0=1$ gives $c=2$ and requires the second view. If $d_1=-1$ on that second claim, its mean is zero and the final decision ties.

Let $A_i$ be 1 when claim $i$ passes its one-view guard and 0 otherwise. The number of evaluated views after $n$ claims obeys
$$V_0=0,\qquad V_{n+1}=V_n+2-A_{n+1}.$$
The reference uses $2n$ views, so the observed fraction saved is $(2n-V_n)/(2n)=\sum_i A_i/(2n)$. A 40% acceptance rate is a 20% savings rate. Actual device time also depends on batch shapes, reuse, synchronization and fallback orchestration.
