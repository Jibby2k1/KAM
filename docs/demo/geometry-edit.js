(() => {
  const el = key => document.getElementById("ge-" + key);
  function draw() {
    const t = Number(el("factor").value);
    const x = 60 + 32 * Math.sqrt(8);
    const y = 181 - 32 * Math.sqrt(6) * t;
    el("rem").setAttribute("d", "M" + x + " 181 V" + y);
    el("sum").setAttribute("d", "M60 181 L" + x + " " + y);
    el("dot").setAttribute("cx", x);
    el("dot").setAttribute("cy", y);
    el("number").textContent = t.toFixed(2);
    el("values").textContent = "(" + [2+t, -2+t, -2*t].map(v => v.toFixed(2)).join(", ") + ")";
    el("caption").textContent = (800/(8+6*t*t)).toFixed(1) + "% of squared length";
  }
  el("factor").addEventListener("input", draw);
  draw();
})();
