(() => {
  "use strict";

  const corners = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
  const marginLabels = { correct: "Correct", miss: "Incorrect", tie: "Tie" };

  function evaluate(c, r, s, t) {
    // The sliders use exact binary quarter steps, so equality at zero is exact.
    const margins = corners.map(([a, b]) => -(a * b) * (c + r * a + s * b - t * a * b));
    const threshold = Math.max(c + Math.abs(r + s), -c + Math.abs(r - s));
    return {
      margins,
      threshold,
      correct: margins.filter(margin => margin > 0).length,
      ties: margins.filter(margin => margin === 0).length,
    };
  }

  const display = value => String(value).replace("-", "−");

  function initialize(lab) {
    const controls = lab.querySelector("[data-quartet-controls]");
    const inputs = [...controls.querySelectorAll("input[type=range]")];
    const readings = [...controls.querySelectorAll("[data-quartet-reading]")];
    const cells = [...lab.querySelectorAll("[data-quartet-state]")];
    const status = lab.querySelector("[data-quartet-status]");
    const reset = lab.querySelector("[data-quartet-reset]");

    function update() {
      const coefficients = inputs.map(input => input.valueAsNumber);
      const { margins, threshold, correct, ties } = evaluate(...coefficients);
      readings.forEach((reading, index) => { reading.textContent = display(coefficients[index]); });
      cells.forEach((cell, index) => {
        const margin = margins[index];
        const classification = margin > 0 ? "correct" : margin < 0 ? "miss" : "tie";
        cell.querySelector("strong").textContent = margin > 0 ? `+${display(margin)}` : display(margin);
        cell.querySelector("small").textContent = marginLabels[classification];
        cell.dataset.quartetState = classification;
      });
      const tieText = ties === 1 ? " One corner is tied." : ties > 1 ? ` ${ties} corners are tied.` : "";
      status.textContent = `${correct}/4 corners correct.${tieText} All four require t > ${display(threshold)}.`;
    }

    for (const input of inputs) input.addEventListener("input", update);
    reset.addEventListener("click", () => {
      for (const input of inputs) input.value = input.defaultValue;
      update();
    });
    update();
    controls.hidden = false;
    lab.dataset.interactive = "true";
  }

  if (typeof document !== "undefined") {
    const lab = document.querySelector("#quartet-margin-lab");
    if (lab) initialize(lab);
  }
  if (typeof module !== "undefined" && module.exports) module.exports = { evaluate };
})();
