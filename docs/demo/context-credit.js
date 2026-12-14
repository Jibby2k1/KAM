(() => {
  const el = id => document.getElementById("cc-" + id);
  const slider = el("p");
  function show() {
    const p = Number(slider.value) / 100;
    const loss = -(Math.log(p) + Math.log1p(-p)) / 2;
    el("a").setAttribute("d", "M126 18H" + (126 + 340 * p));
    el("b").setAttribute("d", "M126 54H" + (466 - 340 * p));
    el("number").textContent = slider.value + "%";
    el("loss").textContent = loss.toFixed(3);
    el("gap").textContent = (loss - Math.LN2).toFixed(3);
  }
  slider.addEventListener("input", show);
  show();
})();
