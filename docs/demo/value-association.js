(() => {
  "use strict";

  function evaluate(swapped, key) {
    if (key !== 1 && key !== -1) throw new RangeError("Choose one of the two fixed keys");
    const positive = swapped ? -1 : 1;
    const negative = -positive;
    const mean = (positive + negative) / 2;
    const moment = (positive - negative) / 2;
    return {positive, negative, mean, moment, payload: key === 1 ? positive : negative};
  }

  const signed = value => value === 0 ? "0" : value > 0 ? `+${value}` : `−${-value}`;

  function mount(lab) {
    const find = selector => lab.querySelector(selector);
    const swap = find("[data-association-swap]");
    const key = find("[data-association-key]");
    const positive = find('[data-association-payload="1"]');
    const negative = find('[data-association-payload="-1"]');
    const positiveSlot = find('[data-association-slot="1"]');
    const negativeSlot = find('[data-association-slot="-1"]');
    const selected = find("[data-association-selected]");
    const mean = find('[data-association-result="mean"]');
    const moment = find('[data-association-result="moment"]');
    const payload = find('[data-association-result="payload"]');
    const meanArithmetic = find('[data-association-arithmetic="mean"]');
    const momentArithmetic = find('[data-association-arithmetic="moment"]');
    const status = find("[data-association-status]");

    function render(announce) {
      const chosen = Number(key.value);
      const result = evaluate(swap.checked, chosen);
      positive.textContent = signed(result.positive);
      negative.textContent = signed(result.negative);
      positiveSlot.toggleAttribute("data-selected", chosen === 1);
      negativeSlot.toggleAttribute("data-selected", chosen === -1);
      selected.textContent = signed(chosen);
      mean.textContent = signed(result.mean);
      moment.textContent = signed(result.moment);
      payload.textContent = signed(result.payload);
      meanArithmetic.textContent = `½(${positive.textContent}) + ½(${negative.textContent})`;
      momentArithmetic.textContent = `½(+1)(${positive.textContent}) + ½(−1)(${negative.textContent})`;
      if (announce) {
        status.textContent = `The pooled mean stays 0. Key ${selected.textContent} reads ${payload.textContent}. The signed moment is ${moment.textContent}.`;
      }
    }

    swap.addEventListener("change", () => render(true));
    key.addEventListener("change", () => render(true));
    find("[data-association-controls]").hidden = false;
    render(false);
  }

  if (typeof module === "object" && module.exports) module.exports = {evaluate, mount};
  if (typeof document !== "undefined") {
    const lab = document.querySelector("[data-value-association]");
    if (lab) mount(lab);
  }
})();
