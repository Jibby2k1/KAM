# E708 finite value transmission after key-moment refit

Let $U_p=\sum_i p_i v_i$ denote the value write from one fixed key and value bank. Assume $\sum_i p_i=\sum_i r_i=1$ and $\sum_i p_i k_i=\sum_i r_i k_i$. For any real-linear $C$ and constant $c$, let $e_i=v_i-c-Ck_i$, with $D\ge0$ an upper bound on $\lVert e_i-e_j\rVert$ for every pair. For strictly positive probability rows, Lean checks

$$
\lVert U_p-U_r\rVert
\le D\,\mathrm{TV}(p,r)
\le D\sqrt{\mathrm{KL}(p\|r)/2}.
$$

Here $\mathrm{TV}=\tfrac12\sum_i|p_i-r_i|$ and KL uses natural logarithms. Values live in an arbitrary real normed vector space. Keys require only a real-module structure.

## Proof

1. Equal mass cancels the constant payload $c$. Moment matching cancels $Ck_i$, since a linear map commutes with the finite weighted key sum. Thus every affine key payload writes identically under both rows. Equal-mass real weights suffice for this cancellation and the TV bound.
2. Set $a_i=(p_i-r_i)_+$, $b_i=(r_i-p_i)_+$ and $T=\mathrm{TV}(p,r)$. Both residual masses equal $T$. For $T>0$, the finite weights $\pi_{ij}=a_i b_j/T$ have marginals $a,b$ and total mass $T$. The proof checks the equivalent unnormalized double-sum identity and applies the triangle inequality, so the write gap is at most $DT$. If $T=0$, both residual parts vanish. Two constant-key sites with weights $(3/4,1/4)$ versus $(1/4,3/4)$ and values $(u,0)$ attain equality for any vector $u$.
3. With positive normalized rows, coarsen onto $S=\{i:p_i>r_i\}$ and its complement. For nonzero TV both are nonempty, their masses under both rows are positive, and $p(S)-r(S)=T$. Finite log-sum via $\log x\le x-1$ bounds KL below by the binary KL on that partition. Subtract $2(a-b)^2$ from binary KL with second argument fixed. The resulting function has zero value and derivative at $a=b$ and second derivative $(2a-1)^2/(a(1-a))\ge0$ on $(0,1)$. Mean-value reasoning proves the quadratic bound and then the finite square-root inequality. The zero-TV case uses the separately checked nonnegativity of KL.

A finite stationary forward-KL fixed-key softmax fit supplies the exact moment premise via its gradient in the manuscript's separate refit argument. The present proof concerns exact writes on the fixed finite bank. The entropy bound takes strictly positive rows, while the TV bound also applies to zero weights.

E692, Hidden Attention Mass, describes probability perturbations in the kernel of a fixed value write and its mass constraints. E708 bounds an observed write difference from a probability discrepancy after removing any affine key payload justified by exact moments.

## Replay

Run the check.sh script with the absolute paths to a built Mathlib v4.23.0 checkout and a Lean 4.23.0 executable, followed by an optional Python 3.11+ executable. The script verifies the manifest, builds with warnings treated as errors, compares the full axiom audit, and reruns the fixture in a temporary directory.

The 256 rational coupling cases check the exact algebra and the Euclidean bound after squaring norms. Separate cases cover zero variation and sharp two-site equality. A moment-matched four-site fixture reduces the squared diameter from 20,000 to 1 and attains equality for the residual TV bound. The 80-digit entropy diagnostics independently check log-sum and Pinsker on generated rows. Lean supplies the exact analytic verification.
