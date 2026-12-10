import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace ComponentCredit

structure Cube where
  l000 : ℝ
  l001 : ℝ
  l010 : ℝ
  l011 : ℝ
  l100 : ℝ
  l101 : ℝ
  l110 : ℝ
  l111 : ℝ

/-- Each expression counts the six complete insertion orders. A first
    or last insertion occurs twice and the two middle cases once each. -/
noncomputable def inputCredit (c : Cube) : ℝ :=
  (2*(c.l000-c.l100)+(c.l001-c.l101)+(c.l010-c.l110)+2*(c.l011-c.l111))/6

noncomputable def decoderCredit (c : Cube) : ℝ :=
  (2*(c.l000-c.l010)+(c.l001-c.l011)+(c.l100-c.l110)+2*(c.l101-c.l111))/6

noncomputable def outputCredit (c : Cube) : ℝ :=
  (2*(c.l000-c.l001)+(c.l010-c.l011)+(c.l100-c.l101)+2*(c.l110-c.l111))/6

theorem exact_total (c : Cube) :
    inputCredit c + decoderCredit c + outputCredit c = c.l000 - c.l111 := by
  unfold inputCredit decoderCredit outputCredit
  ring

/-- The net pair-and-higher-order interaction is exactly the excess of
    the intact gain over the sum of single transfers. -/
theorem total_interaction (c : Cube) :
    (c.l000 - c.l111) - ((c.l000-c.l100)+(c.l000-c.l010)+(c.l000-c.l001)) =
      c.l100+c.l010+c.l001-2*c.l000-c.l111 := by
  ring

end ComponentCredit

#print axioms ComponentCredit.exact_total
#print axioms ComponentCredit.total_interaction
