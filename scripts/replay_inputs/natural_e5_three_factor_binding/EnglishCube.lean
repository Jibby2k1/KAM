import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.EnglishCube

structure Cube where
  x000 : ℝ
  x001 : ℝ
  x010 : ℝ
  x011 : ℝ
  x100 : ℝ
  x101 : ℝ
  x110 : ℝ
  x111 : ℝ

noncomputable def triple (q : Cube) : ℝ :=
  (q.x000 - q.x001 - q.x010 + q.x011 - q.x100 + q.x101 + q.x110 - q.x111) / 8

noncomputable def map (f : ℝ → ℝ) (q : Cube) : Cube :=
  ⟨f q.x000, f q.x001, f q.x010, f q.x011, f q.x100, f q.x101, f q.x110, f q.x111⟩

noncomputable def add (p q : Cube) : Cube :=
  ⟨p.x000+q.x000, p.x001+q.x001, p.x010+q.x010, p.x011+q.x011,
   p.x100+q.x100, p.x101+q.x101, p.x110+q.x110, p.x111+q.x111⟩

/-- A fixed linear reader measures only the component of the encoded third-order
coefficient that it sees. In one coordinate its operand is a scalar weight. -/
theorem fixed_reader_triple (q : Cube) (k : ℝ) :
    triple (map (fun x => k*x) q) = k * triple q := by
  unfold triple map
  dsimp
  ring

theorem triple_add (p q : Cube) : triple (add p q) = triple p + triple q := by
  unfold triple add
  dsimp
  ring

theorem separate_cues_no_triple (a b c d : ℝ) :
    triple ⟨d+a+b+c, d+a+b-c, d+a-b+c, d+a-b-c, d-a+b+c, d-a+b-c, d-a-b+c, d-a-b-c⟩ = 0 := by
  unfold triple
  dsimp
  ring

/-- Correct rank in all eight query surfaces requires a positive signed cubic
score coefficient. A positive coefficient by itself is weaker. -/
theorem strict_parity_requires_positive_triple (q : Cube)
    (h0 : 0 < q.x000) (h1 : q.x001 < 0) (h2 : q.x010 < 0) (h3 : 0 < q.x011)
    (h4 : q.x100 < 0) (h5 : 0 < q.x101) (h6 : 0 < q.x110) (h7 : q.x111 < 0) :
    0 < triple q := by
  unfold triple
  linarith

theorem positive_triple_can_miss_a_surface :
    ∃ q : Cube, 0 < triple q ∧ q.x000 < 0 := by
  refine ⟨⟨-1, -1, -1, 1, -1, 1, 1, -1⟩, ?_, ?_⟩
  · norm_num [triple]
  · norm_num

end KAM.EnglishCube

#print axioms KAM.EnglishCube.fixed_reader_triple
#print axioms KAM.EnglishCube.triple_add
#print axioms KAM.EnglishCube.separate_cues_no_triple
#print axioms KAM.EnglishCube.strict_parity_requires_positive_triple
#print axioms KAM.EnglishCube.positive_triple_can_miss_a_surface
