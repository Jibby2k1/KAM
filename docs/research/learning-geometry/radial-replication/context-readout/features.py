import numpy as np,json
v=json.load(open('../xbyte-neural-v1/stream.json'))['model']['vocab']
freq=np.load('freq.npy')
out=np.zeros((2046,12),dtype=np.float32)
for k,i in v.items():
 if i<2:continue
 b=bytes(ord(c)-256 for c in k)
 out[i-2]=[freq[i-2]<10,b.isalpha(),b.isdigit(),b[-1:].isspace(),b[:1].isupper(),any(x>=128 for x in b),b'\n' in b,any(c in b for c in b'.!?'),any(c in b for c in b',;:'),any(c in b for c in b'()[]{}'),any(c in b for c in b'\x22\x27`'),len(b)]
np.save('shape.npy',out)
