"""Exact, piecewise-sampled quadratic gain curves. No empirical data."""
from pathlib import Path
items=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="404" viewBox="0 0 960 404" role="img"><title>Two quadratics, identical readings, opposite slope rankings</title><rect width="960" height="404" fill="#f8f8f4"/><g font-family="Arial,sans-serif" fill="#172c42">']
def label(x,y,s,n=14,b=400,color='#172c42'):
    items.append(f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{b}" fill="{color}">{s}</text>')
label(32,37,'The same two measurements can hide opposite starting slopes',24,700)
label(32,66,'Loss saved from a common origin   •   Quadratic examples only',15)
orange='#ab482b'
teal='#067873'
label(677,66,'O   Ordinary slots',14,700,orange)
label(817,66,'V   Edited slots',14,700,teal)
for j,(u,a) in enumerate([(2.25,1),(1.875,.25)]):
    x=68+j*468
    label(x,106,'O starts steeper   (2.25 vs 2)' if not j else 'V starts steeper   (2 vs 1.875)',17,700)
    for h in [0,1,1.5,1.75,2]:
        y=333-96*h
        items.append(f'<path d="M{x} {y}h370" stroke="#d4dcdf"/>')
        label(x-39,y+5,str(h),12)
    for t in [0,1,2]:
        items.append(f'<path d="M{x+164*t} 333v-205" stroke="#bcc8d2" stroke-dasharray="4 4"/>')
        label(x+164*t-4,353,t)
    label(x+100,384,'Adaptive step length',15)
    for g,k,col,n in [(2,1,teal,220),(u,a,orange,100)]:
        pts=' '.join(f'{x+164*t:.3f},{333-96*(g*t-k*t*t/2):.3f}' for t in [i/100 for i in range(n+1)])
        items.append(f'<polyline stroke="{col}" stroke-width="3" points="{pts}" fill="none"/>')
        for t in ([1,2] if col==teal else [1]):
            items.append(f'<circle cx="{x+164*t}" cy="{333-96*(g*t-k*t*t/2)}" r="5" fill="{col}" stroke="white"/>')
    label(x+107,151,'O  1.75',13,700,orange)
    label(x+179,208,'V  1.50',13,700,teal)
    label(x+338,138,'2.00',13,700,teal)
Path('crossing.svg').write_text('\n'.join(items+['</g></svg>']))
