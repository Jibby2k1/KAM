# Separate sender mass from allocation within the sender set

At one query and head, take nonnegative normalized Flash and protected weights on the same fixed query, keys and values. Let $S$ be the sender set and hold the protected conditional mean on its complement fixed at $c$. Let $m_0,m_1$ be the protected and Flash masses on $S$ and $s_0,s_1$ their conditional value means on $S$. The four reads are

$$W_{ij}=(1-m_i)c+m_i s_j,\qquad i,j\in\{0,1\}.$$

The protected read is $W_{00}$ when both its conditional means exist. $W_{01}$ changes the allocation within the senders at the same total sender mass. $W_{10}$ changes sender mass at the same conditional allocation. $W_{11}$ changes both and retains the protected conditional complement. Every constructed row sums to one and has nonnegative weights when the chosen mass is in $[0,1]$ and the two reference groups have positive mass. [Lean definitions and theorems](EdgeFactorial.lean) · [Compiler audit](edge-factorial-lean-audit.txt)

Write $\Delta m=m_1-m_0$ and $\Delta s=s_1-s_0$. The mass-only change is $\Delta m(s_0-c)$ and the within-sender change is $m_0\Delta s$. The interaction $W_{11}-W_{10}-W_{01}+W_{00}$ equals $\Delta m\Delta s$. These terms sum to $W_{11}-W_{00}$. A sender set with constant value $v_i=a$ gives the same conditional mean $a$ under either allocation. If the sender and complement means agree, changing the sender mass preserves the whole read.

An ordinary normalized row with $0<m<1$ admits both conditional means directly. A constructed cell can use endpoint mass 0 or 1 with fixed reference conditionals whose denominators are positive. A protected mask that assigns $S$ zero mass leaves its sender conditional mean undefined. Record that coverage separately before attempting a complete four-cell comparison. The formulas apply coordinatewise at fixed operands. Changes after propagating an intervention through later layers need their own measurements. The current WikiSQL development run uses the earlier contribution splice. [Earlier registered protocol](PROTOCOL.md) · [Raw and normalized splice identity](EdgeMass.lean)

## CPU grouped-query attention fixture

For each fixed mask, one value probe uses two coordinates for the sender and complement indicators. The resulting two read coordinates are their attention masses. Separate full-width reads supply the two weighted value numerators. A masked-out group has exact zero mass and an unavailable conditional mean. The fixture uses two sequences, 32 query heads, eight KV heads, 48 tokens and 128 coordinates. Both groups and both sender allocations exist in 2,367 of 3,072 query-head rows. One protected row masks every key. Unchanged-mask reads and their defined conditional means agree exactly between policies. [Fixture](fixture_edge_factorial.py) · [Aggregate receipt](edge-factorial-cpu.safe.json)

The float64 cells agree with explicit probability-weighted reads to a maximum absolute error of $3.56\times10^{-15}$. CPU BF16 is compared with float64 using the same BF16-rounded input operands. Maximum absolute errors are 0.00195 for mass, 0.02036 for a conditional mean, 0.01511 for a factorial cell, and 0.00468 for the interaction. These measurements use the PyTorch CPU math backend and generated operands.
