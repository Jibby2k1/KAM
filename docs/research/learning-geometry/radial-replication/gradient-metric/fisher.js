(() => {
  const el = k => document.getElementById('fm-'+k);
  if (!el('demo')) return;
  function draw(){
    const p=+el('base').value/100, degrees=+el('angle').value, a=degrees*Math.PI/180;
    const u=Math.SQRT2*Math.cos(a),v=Math.SQRT2*Math.sin(a);
    const r=p*Math.exp(u)+(1-p)*Math.exp(v);
    const q=p*Math.exp(u)/r;
    const kl=Math.max(0, Math.log(r)-p*u-(1-p)*v);
    const approx=p*(1-p)*(u-v)**2/2;
    el('start').textContent=Math.round(100*p)+'%';
    el('degrees').textContent=degrees+'°';
    const text=(x,y,s)=>`<text x="${x}" y="${y}" font-size="15" fill="currentColor">${s}</text>`;
    let svg='<g stroke="currentColor" fill="none" opacity=".45"><circle cx="112" cy="108" r="80"/><path d="M12 108H212 M112 8V208 M55 165L169 51" stroke-dasharray="4 4"/></g>';
    const x=112+80*Math.cos(a),y=108-80*Math.sin(a);
    svg+=`<line x1="112" y1="108" x2="${x}" y2="${y}" stroke="#108680" stroke-width="4"/><circle cx="${x}" cy="${y}" r="6" fill="#108680"/>`;
    svg+=text(8,225,'Score shifts ('+u.toFixed(2)+', '+v.toFixed(2)+')');
    for (const [i,b] of [p,q].entries()){
      const top=63+i*85;
      svg+=text(265,top-12,(i?'After':'Before')+'   '+(100*b).toFixed(1)+'% for token one');
      svg+=`<rect x="265" y="${top}" width="335" height="27" fill="#97a8b4" rx="3"/><rect x="265" y="${top}" width="${335*b}" height="27" fill="#108680" rx="3"/>`;
    }
    el('figure').innerHTML=svg;
    el('text').textContent='Actual KL cost '+kl.toFixed(5)+' nats. Fisher estimate '+approx.toFixed(5)+' nats.';
  }
  el('angle').oninput=el('base').oninput=draw;
  draw();
  el('demo').hidden=false;
})();
