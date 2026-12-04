import Mathlib.Logic.Basic

/-!
At a decoder cut, reproduce the donor on a selected bank of positions.
A universal suffix-reproduction condition depends on which unmatched
positions can still reach the output.
-/

namespace KAM.PatchFrontier

variable {I A : Type*}

def ReachFrom (edges : ℕ → I → I → Prop) (frontier : I → Prop) : ℕ → I → Prop
  | 0, row => frontier row
  | n + 1, row => ∃ i, edges n i row ∧ ReachFrom edges frontier n i

def iterate (steps : ℕ → (I → A) → I → A) (input : I → A) : ℕ → I → A
  | 0 => input
  | n + 1 => steps n (iterate steps input n)

def Respects (steps : ℕ → (I → A) → I → A) (edges : ℕ → I → I → Prop) : Prop :=
  ∀ n row x y, (∀ i, edges n i row → x i = y i) → steps n x row = steps n y row

noncomputable def transplant (selected : I → Prop) (host donor : I → A) (row : I) : A :=
  @ite A (selected row) (Classical.propDecidable (selected row)) (donor row) (host row)

theorem transplant_exact_when_covered (selected : I → Prop) (host donor : I → A)
    (cover : ∀ i, ¬selected i → host i = donor i) :
    transplant selected host donor = donor := by
  classical
  funext i
  by_cases choose : selected i
  · simp [transplant, choose]
  · simp [transplant, choose, cover i choose]

/-- A surviving unmatched position is the only way donor equality can fail
through a local suffix respecting the declared dependency graph. -/
theorem donor_record_recovery (steps : ℕ → (I → A) → I → A) (edges : ℕ → I → I → Prop)
    (locality : Respects steps edges) (selected : I → Prop) (host donor : I → A) (depth : ℕ) :
    ∀ row, ¬ReachFrom edges (fun i => ¬selected i ∧ host i ≠ donor i) depth row →
      iterate steps (transplant selected host donor) depth row = iterate steps donor depth row := by
  classical
  induction depth with
  | zero =>
      intro row absent
      change transplant selected host donor row = donor row
      by_cases choose : selected row
      · simp [transplant, choose]
      · have agrees : host row = donor row :=
          Classical.byContradiction (fun failure => absent ⟨choose, failure⟩)
        simpa [transplant, choose] using agrees
  | succ n ih =>
      intro row absent
      apply locality
      intro i edge
      apply ih i
      intro reach
      exact absent ⟨i, edge, reach⟩

/-- Propagation by OR shows that an uncovered path can matter for some
local computation. It does not assert that the tested model uses the path. -/
def unionStep (edges : ℕ → I → I → Prop) (n : ℕ) (input : I → Prop) (row : I) : Prop :=
  ∃ i, edges n i row ∧ input i

theorem union_respects (edges : ℕ → I → I → Prop) : Respects (unionStep edges) edges := by
  intro n row x y agree
  apply propext
  constructor
  · rintro ⟨i, edge, result⟩
    exact ⟨i, edge, agree i edge ▸ result⟩
  · rintro ⟨i, edge, result⟩
    exact ⟨i, edge, (agree i edge).symm ▸ result⟩

theorem union_reaches (edges : ℕ → I → I → Prop) (initial : I → Prop) (depth : ℕ) :
    ∀ row, iterate (unionStep edges) initial depth row ↔ ReachFrom edges initial depth row := by
  induction depth with
  | zero => intro row; rfl
  | succ n ih =>
      intro row
      change (∃ i, edges n i row ∧ iterate (unionStep edges) initial n i) ↔
        (∃ i, edges n i row ∧ ReachFrom edges initial n i)
      constructor
      · rintro ⟨i, edge, active⟩
        exact ⟨i, edge, (ih i).mp active⟩
      · rintro ⟨i, edge, reach⟩
        exact ⟨i, edge, (ih i).mpr reach⟩

theorem uncovered_path_can_prevent_recovery (edges : ℕ → I → I → Prop)
    (selected changed : I → Prop) (depth : ℕ) (row : I)
    (path : ReachFrom edges (fun i => ¬selected i ∧ changed i) depth row) :
    ∃ (steps : ℕ → (I → Prop) → I → Prop) (host donor : I → Prop),
      Respects steps edges ∧ (∀ i, (host i ≠ donor i) ↔ changed i) ∧
      iterate steps (transplant selected host donor) depth row ≠ iterate steps donor depth row := by
  classical
  refine ⟨unionStep edges, changed, fun _ => False, union_respects edges, ?_, ?_⟩
  · intro i
    constructor
    · intro different
      exact Classical.byContradiction (fun no => different (propext ⟨no, False.elim⟩))
    · intro yes equality
      exact Eq.mp equality yes
  · have initial : transplant selected changed (fun _ => False) = fun i => ¬selected i ∧ changed i := by
      funext i
      by_cases pick : selected i <;> simp [transplant, pick]
    have reaches := (union_reaches edges _ depth row).mpr path
    rw [← initial] at reaches
    have never : ∀ n i, ¬ ReachFrom edges (fun _ => False) n i := by
      intro n
      induction n with
      | zero => intro i no; exact no
      | succ n ih =>
          intro i hit
          rcases hit with ⟨k, _, hit⟩
          exact ih k hit
    intro equal_state
    exact never depth row ((union_reaches edges _ depth row).mp (equal_state ▸ reaches))

end KAM.PatchFrontier

#print axioms KAM.PatchFrontier.transplant_exact_when_covered
#print axioms KAM.PatchFrontier.donor_record_recovery
#print axioms KAM.PatchFrontier.union_respects
#print axioms KAM.PatchFrontier.union_reaches
#print axioms KAM.PatchFrontier.uncovered_path_can_prevent_recovery
