(() => {
  "use strict";

  const lab = document.getElementById("distant-reserve-lab");
  if (!lab) return;

  const input = lab.querySelector("input");
  const cacheShare = lab.querySelector("[data-cache-share]");
  const prediction = lab.querySelector("[data-prediction]");
  const shift = lab.querySelector("[data-shift]");
  const gamma = 0.03324692364810315;
  const baseline = (1 - gamma) * 0.02 + gamma * 0.10;

  function update() {
    const distant = Number(input.value);
    const difference = gamma * 0.25 * (distant - 0.10);
    cacheShare.textContent = (100 * distant).toFixed(0) + "%";
    prediction.textContent = (100 * (baseline + difference)).toFixed(3) + "%";
    shift.textContent = (difference >= 0 ? "+" : "") + (100 * difference).toFixed(3) + " percentage points";
  }

  input.addEventListener("input", update);
  update();
  lab.hidden = false;
})();
