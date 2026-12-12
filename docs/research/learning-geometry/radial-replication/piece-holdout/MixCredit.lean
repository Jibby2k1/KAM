import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace MixCredit
-- Each vertex is loss. 0 = current, 1 = delayed.
structure Cube where
  ccc : ℝ
  ccd : ℝ
  cdc : ℝ
  cdd : ℝ
  dcc : ℝ
  dcd : ℝ
  ddc : ℝ
  ddd : ℝ
noncomputable section
variable (f : Cube)
def training := (2*(f.dcc-f.ccc)+(f.dcd-f.ccd)+(f.ddc-f.cdc)+2*(f.ddd-f.cdd))/6
def earlier := (2*(f.cdc-f.ccc)+(f.cdd-f.ccd)+(f.ddc-f.dcc)+2*(f.ddd-f.dcd))/6
def present := (2*(f.ccd-f.ccc)+(f.cdd-f.cdc)+(f.dcd-f.dcc)+2*(f.ddd-f.ddc))/6
def gain := f.ddd-f.ccc

theorem efficiency : training f + earlier f + present f = gain f := by
  unfold training earlier present gain
  ring

theorem majority : 0 < 2*present f - gain f ↔ training f + earlier f < present f := by
  constructor <;> intro h <;> linarith [efficiency f]

theorem unchanged (a : f.ccd=f.ccc) (b : f.cdd=f.cdc) (c : f.dcd=f.dcc) (d : f.ddd=f.ddc) :
    present f = 0 := by
  unfold present
  rw [a,b,c,d]
  ring

theorem uniformFloor (r : ℝ) (a : r ≤ f.ccd-f.ccc) (b : r ≤ f.cdd-f.cdc)
    (c : r ≤ f.dcd-f.dcc) (d : r ≤ f.ddd-f.ddc) : r ≤ present f := by
  unfold present
  linarith
end
end MixCredit
#print axioms MixCredit.efficiency
#print axioms MixCredit.majority
#print axioms MixCredit.unchanged
#print axioms MixCredit.uniformFloor
