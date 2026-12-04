(() => {
  "use strict";

  function evaluate(swapped, key, percent = 50) {
    if (key !== 1 && key !== -1) throw new RangeError("Choose one of the two fixed keys");
    if (!Number.isInteger(percent) || percent < 0 || percent > 100) {
      throw new RangeError("Weight must be a whole percentage from 0 to 100");
    }
    const positive = swapped ? -1 : 1;
    const negative = -positive;
    const complement = 100 - percent;
    const keyMeanNumerator = percent - complement;
    const meanNumerator = percent * positive + complement * negative;
    const momentNumerator = percent * positive - complement * negative;
    const centeredNumerator = 100 * momentNumerator - keyMeanNumerator * meanNumerator;
    return {
      positive, negative, percent, complement, keyMeanNumerator, meanNumerator, momentNumerator, centeredNumerator,
      payload: key === 1 ? positive : negative,
    };
  }

  function signed(numerator, places = 0) {
    if (numerator === 0) return "0";
    const digits = String(Math.abs(numerator)).padStart(places + 1, "0");
    const split = digits.length - places;
    const fraction = places ? digits.slice(split).replace(/0+$/, "") : "";
    return `${numerator < 0 ? "−" : "+"}${digits.slice(0, split)}${fraction ? "." + fraction : ""}`;
  }

  const asWeight = percent => `${Math.floor(percent / 100)}.${String(percent % 100).padStart(2, "0")}`;

  function describe(percent) {
    if (percent === 50) return "At equal weights, the pooled payload stays zero when the payloads swap.";
    if (percent === 0 || percent === 100) {
      return `Only key ${percent === 100 ? "+1" : "−1"} has weight, so the centered moment is zero.`;
    }
    return "The heavier slot contributes more, so the pooled payload also changes sign on a swap.";
  }

  function mount(lab) {
    const find = selector => lab.querySelector(selector);
    const swap = find("[data-association-swap]");
    const key = find("[data-association-key]");
    const weight = find("#value-association-weight");
    const weightValue = find("#value-association-weight-value");
    const positiveWeight = find('[data-association-weight="1"]');
    const negativeWeight = find('[data-association-weight="-1"]');
    const positive = find('[data-association-payload="1"]');
    const negative = find('[data-association-payload="-1"]');
    const positiveSlot = find('[data-association-slot="1"]');
    const negativeSlot = find('[data-association-slot="-1"]');
    const selected = find("[data-association-selected]");
    const mean = find('[data-association-result="mean"]');
    const moment = find('[data-association-result="moment"]');
    const centered = find('[data-association-result="centered"]');
    const payload = find('[data-association-result="payload"]');
    const meanArithmetic = find('[data-association-arithmetic="mean"]');
    const momentArithmetic = find('[data-association-arithmetic="moment"]');
    const centeredArithmetic = find('[data-association-arithmetic="centered"]');
    const explanation = find("[data-association-explanation]");
    const status = find("[data-association-status]");

    function render(announce) {
      const chosen = Number(key.value);
      const result = evaluate(swap.checked, chosen, Number(weight.value));
      weightValue.textContent = positiveWeight.textContent = `${result.percent}%`;
      negativeWeight.textContent = `${result.complement}%`;
      weight.setAttribute("aria-valuetext", `${result.percent} percent on key +1, ${result.complement} percent on key −1`);
      positive.textContent = signed(result.positive);
      negative.textContent = signed(result.negative);
      positiveSlot.toggleAttribute("data-selected", chosen === 1);
      negativeSlot.toggleAttribute("data-selected", chosen === -1);
      selected.textContent = signed(chosen);
      mean.textContent = signed(result.meanNumerator, 2);
      moment.textContent = signed(result.momentNumerator, 2);
      centered.textContent = signed(result.centeredNumerator, 4);
      payload.textContent = signed(result.payload);

      const p = asWeight(result.percent);
      const q = asWeight(result.complement);
      meanArithmetic.textContent = `${p}(${positive.textContent}) + ${q}(${negative.textContent})`;
      momentArithmetic.textContent = `${p}(+1)(${positive.textContent}) + ${q}(−1)(${negative.textContent})`;
      centeredArithmetic.textContent = `${moment.textContent} − (${signed(result.keyMeanNumerator, 2)})(${mean.textContent})`;
      explanation.textContent = describe(result.percent);
      if (announce) {
        status.textContent = `Pooled payload ${mean.textContent}. Key ${selected.textContent} has payload ${payload.textContent}. Raw moment ${moment.textContent}. Centered moment ${centered.textContent}. ${explanation.textContent}`;
      }
    }

    weight.addEventListener("input", () => render(false));
    for (const control of [weight, swap, key]) control.addEventListener("change", () => render(true));
    find("[data-association-controls]").hidden = false;
    render(false);
  }

  if (typeof module === "object" && module.exports) module.exports = {evaluate, describe, mount};
  if (typeof document !== "undefined") {
    const lab = document.querySelector("[data-value-association]");
    if (lab) mount(lab);
  }
})();
