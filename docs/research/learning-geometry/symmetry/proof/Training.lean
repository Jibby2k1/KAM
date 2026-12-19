import Roles
open Finset Real
noncomputable section
namespace Roles
variable {I C E : Type*} [LinearOrder I]

def weighted (w f : Term I) (q r a b : I) := w q r a b * f q r a b
def rev (w : Term I) (q r a b : I) := w r q a b

omit [LinearOrder I] in
theorem rev_involution (w : Term I) : rev (rev w) = w := rfl

theorem imbalance (c : Finset I) (w : Term I) (s g : MatrixOn I) :
    total c (weighted w (query s g)) - total c (weighted w (reference s g)) =
      total c (weighted (fun q r a b => w q r a b - rev w q r a b) (query s g)) := by
  have h : (fun q r => weighted w (reference s g) r q) = weighted (rev w) (query s g) := by
    funext q r a b
    simp only [weighted, rev, ← exchange_roles]
  rw [← total_swap c (weighted w (reference s g)), h]
  simp only [total, weighted, sub_mul, sum_sub_distrib]

theorem weighted_equal (c : Finset I) (w : Term I) (hw : rev w = w) (s g : MatrixOn I) :
    total c (weighted w (query s g)) = total c (weighted w (reference s g)) := by
  apply sub_eq_zero.mp
  rw [imbalance, hw]
  simp [total, weighted]

variable [Fintype C]

def rowCount (cells : C → Finset I) := ∑ i, (cells i).card
def train (cells : C → Finset I) (f : Term I) :=
  (∑ i, total (cells i) f / (arrangements (cells i).card : ℝ)) /
    (rowCount cells : ℝ)

theorem train_equal (cells : C → Finset I) (s g : MatrixOn I) :
    train cells (query s g) = train cells (reference s g) := by
  simp only [train, total_roles]

def qFit (cells : C → Finset I) (s : E → MatrixOn I) (g : MatrixOn I) (θ : E) :=
  train cells (query (s θ) g)
def rFit (cells : C → Finset I) (s : E → MatrixOn I) (g : MatrixOn I) (θ : E) :=
  train cells (reference (s θ) g)
def blendFit (cells : C → Finset I) (s : E → MatrixOn I) (g : MatrixOn I)
    (α : E → ℝ) (θ : E) :=
  α θ * qFit cells s g θ + (1 - α θ) * rFit cells s g θ

theorem role_functions (cells : C → Finset I) (s : E → MatrixOn I) (g : MatrixOn I) :
    qFit cells s g = rFit cells s g := by
  funext θ
  exact train_equal cells (s θ) g

theorem blend_function (cells : C → Finset I) (s : E → MatrixOn I) (g : MatrixOn I)
    (α : E → ℝ) : blendFit cells s g α = qFit cells s g := by
  funext θ
  rw [blendFit, role_functions]
  ring

theorem mean_function (cells : C → Finset I) (s : E → MatrixOn I) (g : MatrixOn I) :
    (fun θ => (qFit cells s g θ + rFit cells s g θ) / 2) = qFit cells s g := by
  funext θ
  rw [role_functions]
  ring

variable [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem transfer_derivative (cells : C → Finset I) (s : E → MatrixOn I) (g : MatrixOn I)
    (α : E → ℝ) (θ : E) (D : E →L[ℝ] ℝ)
    (h : HasFDerivAt (qFit cells s g) D θ) :
    HasFDerivAt (rFit cells s g) D θ ∧ HasFDerivAt (blendFit cells s g α) D θ := by
  rw [blend_function, ← role_functions]
  exact ⟨h,h⟩

theorem derivative_functions (cells : C → Finset I) (s : E → MatrixOn I)
    (g : MatrixOn I) (α : E → ℝ) :
    fderiv ℝ (qFit cells s g) = fderiv ℝ (rFit cells s g) ∧
    fderiv ℝ (qFit cells s g) = fderiv ℝ (blendFit cells s g α) := by
  rw [blend_function, role_functions]
  exact ⟨rfl,rfl⟩

#print axioms rev_involution
#print axioms imbalance
#print axioms weighted_equal
#print axioms train_equal
#print axioms role_functions
#print axioms blend_function
#print axioms mean_function
#print axioms transfer_derivative
#print axioms derivative_functions

end Roles
