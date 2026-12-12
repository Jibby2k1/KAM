(() => {
  const get = id => document.getElementById("recipient-" + id);
  const control = get("shift");
  if (!control) return;
  const a = [3, 1, -2, -1, 2, -3];
  const energy = a.reduce((e, x) => e + x*x, 0);
  function draw() {
    const shift = Number(control.value);
    const b = a.map((_, i) => a[(i + a.length - shift) % a.length]);
    const dot = a.reduce((s, x, i) => s + x*b[i], 0);
    const dist = a.reduce((s, x, i) => s + (x-b[i])**2, 0);
    const bars = (values, offset, fill) => values.map((v, i) => {
      const x = 48 + 86*i + offset;
      const y = 105 - v*23;
      return '<rect x="'+x+'" y="'+Math.min(105,y)+'" width="23" height="'+Math.abs(105-y)+'" fill="'+fill+'"/>'+
        '<text x="'+(x+11.5)+'" y="'+(y+(v>0?-6:16))+'" text-anchor="middle" fill="currentColor">'+v+'</text>';
    }).join('');
    get("bars").innerHTML = bars(a,0,"#128477")+bars(b,26,"#cd6427");
    get("out").textContent = "Shift " + shift + " · Energy " + energy + " · Alignment " + dot + " · Squared distance " + dist;
  }
  control.addEventListener("input", draw);
  draw();
})();
