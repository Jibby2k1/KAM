"""Published experiment constants used by the full-distribution CPU fixture."""
SEEDS = (1101,1102,1103)
ONLINE = '1a85b58e5ae343c9af4c8f86dc6cd774a3e64e47279775f8bb45df7519418caf'
TRANSFER = 'c7bfab95bca650b71f8cab77526c30177087d46572f44f268a84320f0f2d4f17'
PARENT = '851344db19ec8456b5039f0357f4d6af2e9f2fd94ee69c68febb7902fa7750e8'
LIVE = ('full','diagonal','adam03','adam10')
SWAPS = tuple(k+'_stock' for k in (*LIVE,'native','scalar','metadata_affine'))
ARMS = ('stock','full','native',*SWAPS)
MAIN = 'full_stock'
PRIMARY = ('stock','full')
