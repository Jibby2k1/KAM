"""Three-cell contextual key intervention, using the exact frozen E229 attention wrapper."""

from context_qk import FixedCausalQK

LAYER_CELLS = {
    'identity': ('identity', 'identity', 'identity'),
    'key-first': ('key', 'identity', 'identity'),
    'key-all': ('key', 'key', 'key'),
}


def install(model, cell):
    if model.memory_layers or len(model.blocks) != 3:
        raise ValueError('E243 expects the pinned three-block bank-free decoder')
    wrapped = (FixedCausalQK(block.attn, treatment)
               for block, treatment in zip(model.blocks, LAYER_CELLS[cell], strict=True))
    for block, attention in zip(model.blocks, list(wrapped), strict=True):
        block.attn = attention
    return model
