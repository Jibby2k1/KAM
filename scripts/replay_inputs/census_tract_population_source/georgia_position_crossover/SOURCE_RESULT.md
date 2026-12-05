# The same Georgia table can be evaluated at each row position

The exact frozen Llama tokenizer accepts all **3,456** rotated inputs. Moving the four nine-token blocks gives the same sequence as moving the four written table rows and encoding the full prompt again. Every input retains its **105-token** width. The original view order, question, answer choices, and response prefix stay fixed. The accumulated geometry checks cover **5,184** native source pairs across 24 counties and four rotations. The unrotated blind payload reproduces the original exact digest. [Registered contrast and verification boundary](PROSPECT.md) · [Aggregate](row-rotation.safe.json)

The previous comparison by printed row involved different counties. This crossover lets each county contribute a first-row contrast against its own three later positions. The four Lean declarations show why any constant county offset cancels, verify that each original row reaches each position exactly once, and give an example where comparing different counties reverses the direction of the effect. Lean 4.23.0 and Mathlib accepted the proofs with warnings treated as errors. [Proofs](PositionCrossover.lean) · [Axiom audit](lean-axioms.txt)

This verifies source and intervention geometry. It uses the blind source without opening the answer orientation or running model inference.
