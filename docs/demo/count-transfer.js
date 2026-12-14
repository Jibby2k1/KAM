(() => {
  const el = id => document.getElementById("ct-" + id);
  const slider = el("ratio");
  function show() {
    const p = Number(slider.value);
    const m = (7 + p) / 8;
    const gain = Math.log(m);
    el("prob").textContent = el("p").textContent = p.toFixed(1) + "%";
    el("m").textContent = m.toFixed(3) + "%";
    el("count").setAttribute("width", 12*p);
    el("mix").setAttribute("width", 12*m);
    el("result").textContent = gain === 0 ? "The log loss stays the same." :
      "The mixture " + (gain > 0 ? "saves " : "costs ") + Math.abs(gain).toFixed(3) + " nats on this prediction.";
  }
  slider.addEventListener("input", show);
  show();
})();
