import Mathlib.Data.List.Basic

/-! Canonical bounded framing for byte-exact revision transport.
The alphabet and domain admission are checked outside this byte layer. -/

namespace KAM.BoundedRevisionCodec

abbrev Byte := Fin 256

def lengthByte (width : Nat) (data : List Byte) (hlen : data.length ≤ width)
    (hwidth : width < 256) : Byte :=
  ⟨data.length, lt_of_le_of_lt hlen hwidth⟩

def paddedFrame (width : Nat) (data : List Byte) (hlen : data.length ≤ width)
    (hwidth : width < 256) : List Byte :=
  lengthByte width data hlen hwidth :: (data ++ List.replicate (width - data.length) 0)

def decodePadded (width : Nat) : List Byte → Option (List Byte)
  | [] => none
  | n :: tail =>
    if n.val ≤ width ∧ tail.length = width ∧
        tail.drop n.val = List.replicate (width - n.val) 0 then
      some (tail.take n.val)
    else none

@[simp] theorem padded_length (width : Nat) (data : List Byte) (hlen : data.length ≤ width)
    (hwidth : width < 256) : (paddedFrame width data hlen hwidth).length = width + 1 := by
  simp [paddedFrame, Nat.add_sub_of_le hlen]

@[simp] theorem padded_roundtrip (width : Nat) (data : List Byte) (hlen : data.length ≤ width)
    (hwidth : width < 256) : decodePadded width (paddedFrame width data hlen hwidth) = some data := by
  simp [decodePadded, paddedFrame, lengthByte, hlen, Nat.add_sub_of_le hlen]

theorem padded_injective (width : Nat) (hwidth : width < 256)
    (left right : List Byte) (hl : left.length ≤ width) (hr : right.length ≤ width)
    (h : paddedFrame width left hl hwidth = paddedFrame width right hr hwidth) : left = right := by
  simpa using congrArg (decodePadded width) h

theorem decoded_padded_is_canonical (width : Nat) (raw data : List Byte)
    (hwidth : width < 256) (h : decodePadded width raw = some data) :
    ∃ hlen : data.length ≤ width, paddedFrame width data hlen hwidth = raw := by
  cases raw with
  | nil => simp [decodePadded] at h
  | cons n tail =>
    by_cases hvalid : n.val ≤ width ∧ tail.length = width ∧
        tail.drop n.val = List.replicate (width - n.val) 0
    · simp [decodePadded, hvalid] at h
      have hn : n.val ≤ tail.length := by simpa [hvalid.2.1] using hvalid.1
      have hlen : data.length = n.val := by rw [← h, List.length_take, Nat.min_eq_left hn]
      have hbound : data.length ≤ width := by simpa [hlen] using hvalid.1
      refine ⟨hbound, ?_⟩
      have hhead : lengthByte width data hbound hwidth = n := Fin.ext hlen
      have htail : data ++ List.replicate (width - data.length) 0 = tail := by
        rw [hlen, ← hvalid.2.2, ← h, List.take_append_drop]
      rw [paddedFrame, hhead, htail]
    · simp [decodePadded, hvalid] at h

def wireFrame (width : Nat) (data : List Byte) (hlen : data.length ≤ width)
    (hwidth : width < 256) : List Byte :=
  lengthByte width data hlen hwidth :: data

@[simp] theorem wire_length (width : Nat) (data : List Byte) (hlen : data.length ≤ width)
    (hwidth : width < 256) : (wireFrame width data hlen hwidth).length = data.length + 1 := by
  simp [wireFrame]

def consumeWire (width : Nat) : List Byte → Option (List Byte × List Byte)
  | [] => none
  | n :: tail =>
    if n.val ≤ width ∧ n.val ≤ tail.length then
      some (tail.take n.val, tail.drop n.val)
    else none

@[simp] theorem wire_roundtrip_consumes_one (width : Nat) (data rest : List Byte)
    (hlen : data.length ≤ width) (hwidth : width < 256) :
    consumeWire width (wireFrame width data hlen hwidth ++ rest) = some (data, rest) := by
  simp [consumeWire, wireFrame, lengthByte, hlen]

inductive Codename where
  | sid
  | trixie
  deriving DecidableEq

def tag : Codename → Byte
  | .sid => 1
  | .trixie => 2

def codenameOf (value : Byte) : Option Codename :=
  if value = 1 then some .sid else if value = 2 then some .trixie else none

@[simp] theorem tag_roundtrip (code : Codename) : codenameOf (tag code) = some code := by
  cases code <;> decide

def keyFrame (code : Codename) (width : Nat) (name : List Byte)
    (hlen : name.length ≤ width) (hwidth : width < 256) : List Byte :=
  tag code :: paddedFrame width name hlen hwidth

def decodeKey (width : Nat) : List Byte → Option (Codename × List Byte)
  | [] => none
  | c :: tail => do
    let code ← codenameOf c
    let name ← decodePadded width tail
    pure (code, name)

@[simp] theorem key_length (code : Codename) (width : Nat) (name : List Byte)
    (hlen : name.length ≤ width) (hwidth : width < 256) :
    (keyFrame code width name hlen hwidth).length = width + 2 := by
  simp [keyFrame]

@[simp] theorem key_roundtrip (code : Codename) (width : Nat) (name : List Byte)
    (hlen : name.length ≤ width) (hwidth : width < 256) :
    decodeKey width (keyFrame code width name hlen hwidth) = some (code, name) := by
  simp [decodeKey, keyFrame]

theorem key_frame_injective (first second : Codename) (width : Nat) (hwidth : width < 256)
    (left right : List Byte) (hl : left.length ≤ width) (hr : right.length ≤ width)
    (h : keyFrame first width left hl hwidth = keyFrame second width right hr hwidth) :
    first = second ∧ left = right := by
  simpa using congrArg (decodeKey width) h

theorem vacant_tag_invalid (width : Nat) (rest : List Byte) : decodeKey width (0 :: rest) = none := by
  simp [decodeKey, codenameOf, show (0 : Byte) ≠ 1 by decide, show (0 : Byte) ≠ 2 by decide]

def decodeVersion (width : Nat) (frame : List Byte) : Option (Option (List Byte)) :=
  (decodePadded width frame).map fun data => if data = [] then none else some data

theorem absence_roundtrip (width : Nat) (hwidth : width < 256) :
    decodeVersion width (paddedFrame width [] (by simp) hwidth) = some none := by
  simp [decodeVersion]

theorem present_version_roundtrip (width : Nat) (data : List Byte) (hne : data ≠ [])
    (hlen : data.length ≤ width) (hwidth : width < 256) :
    decodeVersion width (paddedFrame width data hlen hwidth) = some (some data) := by
  simp [decodeVersion, hne]

def wireEvent (code : Codename) (keyWidth valueWidth : Nat) (name version : List Byte)
    (hname : name.length ≤ keyWidth) (hversion : version.length ≤ valueWidth)
    (hkey : keyWidth < 256) (hval : valueWidth < 256) : List Byte :=
  tag code :: (wireFrame keyWidth name hname hkey ++ wireFrame valueWidth version hversion hval)

def decodeEvent (keyWidth valueWidth : Nat) : List Byte → Option (Codename × List Byte × List Byte)
  | [] => none
  | c :: tail => do
    let code ← codenameOf c
    let (name, rest) ← consumeWire keyWidth tail
    let (version, trailer) ← consumeWire valueWidth rest
    if trailer = [] ∧ version ≠ [] then some (code, name, version) else none

theorem wire_event_roundtrip (code : Codename) (keyWidth valueWidth : Nat) (name version : List Byte)
    (hname : name.length ≤ keyWidth) (hversion : version.length ≤ valueWidth) (hne : version ≠ [])
    (hkey : keyWidth < 256) (hval : valueWidth < 256) :
    decodeEvent keyWidth valueWidth (wireEvent code keyWidth valueWidth name version hname hversion hkey hval) =
    some (code, name, version) := by
  have hsecond := wire_roundtrip_consumes_one valueWidth version [] hversion hval
  simp only [List.append_nil] at hsecond
  simp [decodeEvent, wireEvent, hsecond, hne]

theorem record_length (code : Codename) (keyWidth valueWidth : Nat) (name version : List Byte)
    (hname : name.length ≤ keyWidth) (hversion : version.length ≤ valueWidth)
    (hkey : keyWidth < 256) (hval : valueWidth < 256) :
    (keyFrame code keyWidth name hname hkey ++ paddedFrame valueWidth version hversion hval).length =
      keyWidth + valueWidth + 3 := by
  simp only [List.length_append, key_length, padded_length]
  omega

theorem allocation_partition (capacity occupied rowBytes : Nat) (h : occupied ≤ capacity) :
    occupied * rowBytes + (capacity - occupied) * rowBytes = capacity * rowBytes := by
  rw [← Nat.add_mul, Nat.add_sub_of_le h]

end KAM.BoundedRevisionCodec
