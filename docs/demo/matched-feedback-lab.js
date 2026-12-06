"use strict";

for (const lab of document.querySelectorAll("[data-matched-feedback-lab]")) {
  const slider = lab.querySelector("input");
  const drift = lab.querySelector("[data-drift]");
  const lateAnchor = lab.querySelector("[data-late-anchor]");
  const lateAlternative = lab.querySelector("[data-late-alternative]");
  const shared = lab.querySelector("[data-paired-result]");
  const delayed = lab.querySelector("[data-stale-result]");
  const firstAnchor = 1;
  const firstAlternative = 0.8;

  function update() {
    const shift = Number(slider.value);
    const anchor = firstAnchor + shift;
    const alternative = firstAlternative + shift;
    const staleGain = firstAnchor - alternative;
    drift.value = shift.toFixed(1);
    lateAnchor.textContent = anchor.toFixed(1);
    lateAlternative.textContent = alternative.toFixed(1);
    shared.textContent = (anchor - alternative).toFixed(1);
    delayed.textContent = Math.abs(staleGain) < 1e-8 ? "0.0" : staleGain.toFixed(1);
  }

  slider.disabled = false;
  slider.addEventListener("input", update);
  update();
}
