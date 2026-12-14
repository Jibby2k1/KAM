(() => {
  const step = document.getElementById("tilt-step");
  function paint() {
    const t = Number(step.value);
    for (const [id, x, y] of [["raw", .25, -.25], ["flat", .10, -.30], ["fixed", .25, -.25]]) {
      const a = .75 * Math.exp(t * x);
      const b = .25 * Math.exp(t * y);
      const mass = id === "fixed" ? .5 : (a + b) / (1 + a + b);
      document.getElementById("tilt-" + id).textContent =
        (100 * mass).toFixed(2) + "% new · " + (100 * a / (a + b)).toFixed(2) + "% A among new";
      document.getElementById("bar-" + id).value = mass;
    }
    document.getElementById("tilt-label").textContent = t.toFixed(1);
  }
  step.addEventListener("input", paint);
  paint();
})();
