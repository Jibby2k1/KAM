(() => {
  const byId = id => document.getElementById("fs-" + id);
  function render() {
    const eps = byId("eps").checked ? 0.1 : 1e-8;
    const g = Number(byId("grad").value) / 100;
    byId("value").textContent = g.toFixed(2);
    function draw(id, x) {
      const move = -x / (Math.abs(x) + eps);
      byId(id).setAttribute("x", 360 + Math.min(move * 200, 0));
      byId(id).setAttribute("width", Math.abs(move) * 200);
      return move;
    }
    const a = draw("a", 0.3), b = draw("b", g);
    const delta = Math.abs(a - b);
    byId("result").textContent = (g > 0 ? "Same direction." :
      g < 0 ? "Opposite directions." : "The second weight stays still.") +
      " The steps differ by " + (delta > 0 && delta < 0.001 ?
        delta.toExponential(3) : delta.toFixed(4)) + " times the learning rate.";
  }
  for (const id of ["grad", "eps"]) byId(id).addEventListener("input", render);
  render();
})();
