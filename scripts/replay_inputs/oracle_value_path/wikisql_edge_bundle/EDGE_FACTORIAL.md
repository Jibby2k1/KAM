# Separate sender mass from allocation within the sender set

At one query and head, take nonnegative normalized Flash and protected weights on the same fixed query, keys and values. Let $S$ be the sender set and hold the protected conditional mean on its complement fixed at $c$. Let $m_0,m_1$ be the protected and Flash masses on $S$ and $s_0,s_1$ their conditional value means on $S$. The four reads are

$$W_{ij}=(1-m_i)c+m_i s_j,\qquad i,j\in\{0,1\}.$$

The protected read is $W_{00}$ when both its conditional means exist. $W_{01}$ changes the allocation within the senders at the same total sender mass. $W_{10}$ changes sender mass at the same conditional allocation. $W_{11}$ changes both and retains the protected conditional complement. Every constructed row sums to one and has nonnegative weights when the chosen mass is in $[0,1]$ and the two reference groups have positive mass. [Lean definitions and theorems](EdgeFactorial.lean) · [Compiler audit](edge-factorial-lean-audit.txt)

Write $\Delta m=m_1-m_0$ and $\Delta s=s_1-s_0$. The mass-only change is $\Delta m(s_0-c)$ and the within-sender change is $m_0\Delta s$. The interaction $W_{11}-W_{10}-W_{01}+W_{00}$ equals $\Delta m\Delta s$. These terms sum to $W_{11}-W_{00}$. A sender set with constant value $v_i=a$ gives the same conditional mean $a$ under either allocation. If the sender and complement means agree, changing the sender mass preserves the whole read.

An ordinary normalized row with $0<m<1$ admits both conditional means directly. A constructed cell can use endpoint mass 0 or 1 with fixed reference conditionals whose denominators are positive. A protected mask that assigns $S$ zero mass leaves its sender conditional mean undefined. Record that coverage separately before attempting a complete four-cell comparison. The formulas apply coordinatewise at fixed operands. Changes after propagating an intervention through later layers need their own measurements. The current WikiSQL development run uses the earlier contribution splice. [Earlier registered protocol](PROTOCOL.md) · [Raw and normalized splice identity](EdgeMass.lean)
