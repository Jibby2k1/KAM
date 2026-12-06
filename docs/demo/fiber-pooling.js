(() => {
  "use strict";

  const lab = document.getElementById("fiber-pooling");
  if (!lab) return;

  const weight = lab.querySelector("input");
  const shownWeight = lab.querySelector("[data-weight]");
  const probability = lab.querySelector("[data-record-value]");
  const bar = lab.querySelector("[data-record-bar]");

  function update() {
    const theta = Number(weight.value);
    const unnormalizedA = Math.cosh(theta);
    const fraction = unnormalizedA / (1 + unnormalizedA);
    shownWeight.textContent = theta.toFixed(2);
    probability.textContent = (100 * fraction).toFixed(1) + "%";
    bar.value = fraction;
  }

  weight.addEventListener("input", update);
  update();
  lab.hidden = false;
})();
