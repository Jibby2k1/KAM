import Law

noncomputable section
namespace Shortcut

def reader (u c s t : ℝ) := 1 / 2 + u * s + c * t

theorem valid_reader {u c : ℝ} (h : |u| + |c| ≤ 1 / 2) (a b : Bool) :
    0 ≤ reader u c (sign a) (sign b) ∧ reader u c (sign a) (sign b) ≤ 1 := by
  cases a <;> cases b <;> norm_num [reader, sign] <;> constructor <;>
    linarith [le_abs_self u, neg_le_abs u, le_abs_self c, neg_le_abs c]

def direct (ρ δ u c : ℝ) :=
  mean ρ δ (fun s t y => (y - reader u c s t) * s)

def partialMoment (ρ δ u c : ℝ) :=
  mean ρ δ (fun s t y => (y - reader u c s t) * (s - ρ * t))

def brier (ρ δ u c : ℝ) :=
  mean ρ δ (fun s t y => (y - reader u c s t) ^ 2)

theorem direct_formula (ρ δ u c : ℝ) :
    direct ρ δ u c = δ - u - ρ * c := by
  rw [direct, four_cells]
  unfold cell reader
  ring

theorem direct_energy (ρ δ u c : ℝ) :
    direct ρ δ u c ^ 2 = (δ - u - ρ * c) ^ 2 := by
  rw [direct_formula]

theorem partial_formula (ρ δ u c : ℝ) :
    partialMoment ρ δ u c = (δ - u) * (1 - ρ ^ 2) := by
  rw [partialMoment, four_cells]
  unfold cell reader
  ring

theorem orthogonal (ρ δ : ℝ) :
    mean ρ δ (fun s t _ => (s - ρ * t) * t) = 0 ∧
    mean ρ δ (fun s t _ => (s - ρ * t) ^ 2) = 1 - ρ ^ 2 := by
  simp only [four_cells, cell]
  constructor <;> ring

theorem risk (ρ δ u c : ℝ) :
    brier ρ δ u c = (1 / 4 - δ ^ 2) + (δ - u) ^ 2 + c ^ 2 -
      2 * ρ * (δ - u) * c := by
  rw [brier, four_cells]
  unfold cell reader
  ring

#print axioms valid_reader
#print axioms direct_formula
#print axioms direct_energy
#print axioms partial_formula
#print axioms orthogonal
#print axioms risk

end Shortcut
