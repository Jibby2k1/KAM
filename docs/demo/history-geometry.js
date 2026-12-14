(() => {
  const node = name => document.getElementById("hg-" + name);
  const x = 9.005 / 10.010;
  function render() {
    const s = Number(node("shift").value) / 100;
    const a = 1 + 8 * s, b = 10 - a;
    const q = a * x * x + b * (1 - x) ** 2;
    node("percent").textContent = Math.round(100 * s) + "%";
    node("costs").textContent = "Costs per knob   " + a.toFixed(2) + "   /   " + b.toFixed(2);
    node("budget").setAttribute("rx", 240 * Math.sqrt(2.5 / a));
    node("budget").setAttribute("ry", 240 * Math.sqrt(2.5 / b));
    node("q").textContent = q.toFixed(2);
    node("bar").setAttribute("width", 35 * q);
    node("readout").textContent = "The learned step costs " +
      (100 * Math.abs(q / 2.5 - 1)).toFixed(1) + "% " +
      (q < 2.5 ? "less" : "more") + " than the shortest step. Both still produce one unit of response.";
  }
  node("shift").addEventListener("input", render);
  render();
})();
