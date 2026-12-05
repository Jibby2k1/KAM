# Which interactions can the six observed Texas states identify?

Order the three bits by colon \(A\), prompt \(P\) and assistant bridge \(B\). The earlier colon comparison measured \(000,100,011,111\). The prompt/bridge partition added \(010,001\). A value is the donor-minus-host margin of the frozen suffix at the stated mixed residual. The only missing corners are \(110\) and \(101\). [Completed partition](../../propagation_partition/RESULT.md)

The earlier colon-versus-complement interaction
\[
f_{111}-f_{100}-f_{011}+f_{000}
\]
is exactly \(J_{AP\mid B=0}+J_{AB\mid P=0}+K\), where \(K\) is the change in the prompt–bridge interaction as the colon moves from stock to early-edited state. Thus the completed six values identify that sum even while each term remains free. To realize any two pairwise interactions \(p,b\) in an unrestricted table, set \(f_{110}=p+f_{100}+f_{010}-f_{000}\) and \(f_{101}=b+f_{100}+f_{001}-f_{000}\). This leaves the observed six numbers fixed and gives \(K=J_{A,(P,B)}-p-b\). In particular, any sign of \(K\) can agree with the six measurements absent restrictions on the two unmeasured values.

The proof concerns exact scalar outputs of the specified interventions. The two missing values are needed to identify these effects without a model for the unobserved suffix responses. A verified replay of the six existing corners guards against interpreting changes in model state or data as new interaction. [Three-region protocol](../PROSPECT.md)

Lean 4.23.0 and Mathlib v4.23.0 check the bundle identity and both completion results with warnings treated as errors. Only the three standard axioms appear in the audit. [Lean source](PrefixCube.lean) · [Axiom audit](lean-axioms.txt)
