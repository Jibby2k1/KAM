(() => {
  const observed = [51.5, 27.9, 22.6, 24.2, 19.0, 15.6, 14.2, 16.3, 14.5, 14.5, 16.7, 22.0, 22.1, 22.3, 26.3, 49.5];
  const pooled = 23.8;
  const slider = document.getElementById("motion-bin");
  const out = document.getElementById("motion-out");
  function update() {
    const i = Number(slider.value);
    out.textContent = `In bin ${i}, the training data give ${observed[i]}% probability of staying in that bin. The cyclic rule gives ${pooled}%.`;
  }
  slider.addEventListener("input", update);
  update();
})();
