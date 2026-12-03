import CausalDonorPrefix
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.TwoTokenDonor

open CausalDonorPrefix

abbrev Vector := ℝ × ℝ

def dot (q k : Vector) : ℝ := q.1*k.1+q.2*k.2

noncomputable def softmaxValue (q : Vector) (keys : List (KVRow Vector ℝ)) : ℝ :=
  (keys.map (fun item => Real.exp (dot q item.2.1)*item.2.2)).sum /
    (keys.map (fun item => Real.exp (dot q item.2.1))).sum

noncomputable def attention : Layer Vector Vector Vector ℝ where
  normalize := fun _ x => x
  query := fun _ x => (x.1,0)
  key := fun _ x => x
  value := fun _ x => x.2
  allow := fun _ _ => true
  update := fun _ h q kv => (h.1,h.2+softmaxValue q kv)

def embedding (_ : ℕ) (token : ℝ) : Vector := (1,token)

def tape (earlier : ℝ) : Tape ℝ := fun i => if i=0 then earlier else 0

theorem exact_two_visible_rows (earlier : ℝ) :
    visibleKeys attention (embed embedding (tape earlier)) 1 =
      [(0,(1,earlier),earlier),(1,(1,0),0)] := by
  have range : List.range (1+1) = [0,1] := by decide
  unfold visibleKeys
  rw [range]
  simp [attention, keyValue, embed, embedding, tape]

theorem shared_nonzero_logits (earlier : ℝ) :
    dot (1,0) (1,earlier) = 1 ∧ dot (1,0) (1,0) = 1 := by
  simp [dot]

theorem shared_softmax_weight_is_half :
    Real.exp 1 / (Real.exp 1+Real.exp 1) = (1/2 : ℝ) := by
  have nz : Real.exp 1 ≠ 0 := ne_of_gt (Real.exp_pos 1)
  field_simp [nz]
  ring

theorem exact_softmax_value (earlier : ℝ) :
    softmaxValue (1,0) [(0,(1,earlier),earlier),(1,(1,0),0)] = earlier/2 := by
  have score := shared_nonzero_logits earlier
  simp only [softmaxValue,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
    score.1,score.2,mul_zero,add_zero]
  have nz : Real.exp 1 ≠ 0 := ne_of_gt (Real.exp_pos 1)
  field_simp [nz]
  ring

theorem cue_residual_after_first_attention (earlier : ℝ) :
    advance attention (embed embedding (tape earlier)) 1 = (1,earlier/2) := by
  unfold advance
  rw [exact_two_visible_rows]
  simp only [attention,embed,embedding,tape,Nat.one_ne_zero,if_false,zero_add]
  exact congrArg (fun x => (1,x)) (exact_softmax_value earlier)

theorem layer_zero_cue_key_value_exact (earlier : ℝ) :
    keyValue attention (embed embedding (tape earlier)) 1 = ((1,0),0) := by
  simp [keyValue,attention,embed,embedding,tape]

theorem layer_one_cue_key_value_exact (earlier : ℝ) :
    keyValue attention (runLayers [attention] (embed embedding (tape earlier))) 1 =
      ((1,earlier/2),earlier/2) := by
  change keyValue attention (advance attention (embed embedding (tape earlier))) 1 = _
  change (advance attention (embed embedding (tape earlier)) 1,
    (advance attention (embed embedding (tape earlier)) 1).2) = _
  rw [cue_residual_after_first_attention]

theorem earlier_only_edit_changes_both_layer_one_projections :
    tape 0 1 = tape 2 1 ∧ tape 0 0 ≠ tape 2 0 ∧
    keyValue attention (embed embedding (tape 0)) 1 = keyValue attention (embed embedding (tape 2)) 1 ∧
    (keyValue attention (runLayers [attention] (embed embedding (tape 0))) 1).1 ≠
      (keyValue attention (runLayers [attention] (embed embedding (tape 2))) 1).1 ∧
    (keyValue attention (runLayers [attention] (embed embedding (tape 0))) 1).2 ≠
      (keyValue attention (runLayers [attention] (embed embedding (tape 2))) 1).2 := by
  simp only [layer_zero_cue_key_value_exact,layer_one_cue_key_value_exact]
  norm_num [tape]

end KAM.TwoTokenDonor
