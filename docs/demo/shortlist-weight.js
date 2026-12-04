(() => {
  "use strict";

  // Integer hundredths keep both cutoff tie cases exact.
  const keys = [
    { id: "A", score: 220, evidence: true }, { id: "B", score: 160, evidence: false },
    { id: "C", score: 124, evidence: true }, { id: "D", score: 70, evidence: false },
    { id: "E", score: 38, evidence: true }, { id: "F", score: 3, evidence: false },
  ];

  function read(selected) {
    const terms = selected.map(key => Math.exp(key.score / 100));
    const total = terms.reduce((sum, term) => sum + term, 0);
    const weights = new Map(selected.map((key, index) => [key.id, terms[index] / total]));
    const evidenceWeight = selected.reduce((sum, key) => sum + (key.evidence ? weights.get(key.id) : 0), 0);
    return { weights, evidenceWeight };
  }

  function evaluate(shift) {
    const scored = keys.map(key => ({ ...key, score: key.score + (key.evidence ? shift : 0) }));
    const ranked = scored.slice().sort((left, right) => right.score - left.score || left.id.localeCompare(right.id));
    const fixed = read(scored.slice(0, 4));
    const live = read(ranked.slice(0, 4));
    return { scored, fixed, live, tie: ranked[3].score === ranked[4].score };
  }

  function initialize(lab) {
    const controls = lab.querySelector("[data-shortlist-controls]");
    const slider = lab.querySelector("#shortlist-weight-shift");
    const display = lab.querySelector("[data-shortlist-shift]");
    const status = lab.querySelector("[data-shortlist-status]");
    const rows = [...lab.querySelectorAll("[data-shortlist-token]")];
    const decimal = value => value.toFixed(2).replace("-", "−");
    const percent = value => `${(100 * value).toFixed(1)}%`;

    function update() {
      const sliderValue = slider.valueAsNumber;
      const { scored, fixed, live, tie } = evaluate(Math.round(100 * sliderValue));
      display.textContent = decimal(sliderValue);
      rows.forEach((row, index) => {
        const { id, score } = scored[index];
        const weight = live.weights.get(id);
        row.classList.toggle("winner", weight !== undefined);
        row.cells[1].textContent = decimal(score / 100);
        row.cells[2].textContent = weight === undefined ? "Excluded" : percent(weight);
      });
      const tieNote = tie ? " There is a tie at the cutoff." : "";
      const liveKeys = [...live.weights.keys()].sort().join(", ");
      status.textContent = `Live shortlist ${liveKeys}. Evidence weight ${percent(live.evidenceWeight)} live, `
        + `${percent(fixed.evidenceWeight)} on the original four.${tieNote}`;
    }

    slider.addEventListener("input", update);
    for (const button of lab.querySelectorAll("[data-shortlist-preset]")) {
      button.addEventListener("click", () => {
        slider.value = button.dataset.shortlistPreset;
        update();
      });
    }
    update();
    controls.hidden = false;
  }

  if (typeof document !== "undefined") {
    const lab = document.querySelector("#shortlist-weight-lab");
    if (lab) initialize(lab);
  }
  if (typeof module !== "undefined" && module.exports) module.exports = { evaluate };
})();
