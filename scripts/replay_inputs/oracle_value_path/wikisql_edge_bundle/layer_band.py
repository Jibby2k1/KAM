"""Select and splice a registered layer-band action into local attention reads."""

from edge_read import receiver_edit, splice


BANDS = ((1, 8), (9, 16), (17, 24), (25, 32))
GLOBAL_ACTIONS = {
    "native_stock": "native",
    "all_layer_cut": "cut",
    "all_layer_rotated_removal": "rotate_removal",
}
BAND_ACTIONS = {
    "cut_band": ("cut", "native"),
    "rotated_band_cut": ("rotate_removal", "native"),
    "retain_band": ("native", "cut"),
    "rotated_band_add_back": ("rotate_add_back", "cut"),
}


def layer_action(arm, layer_idx, band=None):
    """Map a zero-based decoder layer to an action under a one-based band."""
    if type(layer_idx) is not int or not 0 <= layer_idx < BANDS[-1][1]:
        raise ValueError("expected a zero-based decoder layer from 0 to 31")
    if arm in GLOBAL_ACTIONS:
        if band is not None:
            raise ValueError("a global arm has no tested band")
        return GLOBAL_ACTIONS[arm]
    if arm not in BAND_ACTIONS or band not in BANDS:
        raise ValueError("expected a registered arm and one of the four full bands")
    inside, outside = BAND_ACTIONS[arm]
    first, last = band
    return inside if first <= layer_idx + 1 <= last else outside


def apply_layer_action(action, native, receiver, *, zeroed=None):
    """Issue a BF16 pre-projection receiver edit and return its local dose audit.

    The caller computes both reads from the current arm's queries, keys and
    values. The zeroed read changes only registered sender values. The caller
    can skip that read when the local action is native.
    """
    if action == "native":
        return native, {"action": action}
    if action not in ("cut", "rotate_removal", "rotate_add_back") or zeroed is None:
        raise ValueError("an active edit requires a registered action and a zeroed-sender read")

    from preoption_patch import sham_audit, sham_patch
    from residual_patch import cosine, patch_audit

    native_suffix = native[:, receiver:]
    cut_suffix = receiver_edit(native, zeroed, receiver)
    reference, target = native_suffix, cut_suffix
    reference_source, target_source = "F", "F0"
    if action == "rotate_add_back":
        reference, target = cut_suffix, native_suffix
        reference_source, target_source = "F0", "F"

    if action == "cut":
        edit = target
        geometry = patch_audit(reference, target, edit)
    else:
        edit, feasible = sham_patch(reference, target)
        geometry = sham_audit(reference, target, edit, feasible)
    reference_words = reference.double()
    raw_delta, issued_delta = target.double() - reference_words, edit.double() - reference_words
    geometry["raw_radial_cosine"] = cosine(reference_words, raw_delta)
    geometry["issued_radial_cosine"] = cosine(reference_words, issued_delta)
    geometry["cosine_to_target_delta"] = geometry.pop("cosine_to_flash_delta")
    heads_by_row = geometry.pop("changed_rows")
    geometry["changed_heads_by_receiver"] = heads_by_row
    geometry["changed_receiver_rows"] = [sum(count > 0 for count in row) for row in heads_by_row]
    geometry["changed_coordinates"] = issued_delta.flatten(1).count_nonzero(dim=1).tolist()
    result = splice(native, edit, receiver)
    audit = {"action": action, "reference": reference_source, "target": target_source, "geometry": geometry}
    return result, audit
