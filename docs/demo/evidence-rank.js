(() => {
  "use strict";

  const background = [
    { id: "B1", score: 24 }, { id: "B2", score: 22 }, { id: "B3", score: 20 },
    { id: "B4", score: 18 }, { id: "F", score: 0 },
  ];

  function evaluate(evidenceScore) {
    const scores = [...background, { id: "E", score: evidenceScore }];
    const ranked = scores.slice().sort((left, right) => right.score - left.score);
    const credit = other => evidenceScore > other.score ? 1 : evidenceScore === other.score ? 0.5 : 0;
    return {
      selected: new Set(ranked.slice(0, 4).map(token => token.id)),
      foilRank: credit(background.at(-1)),
      backgroundRank: background.reduce((sum, token) => sum + credit(token), 0) / background.length,
      boundaryTie: ranked[3].score === ranked[4].score,
    };
  }

  function initialize(lab) {
    const controls = lab.querySelector("[data-rank-controls]");
    const slider = lab.querySelector("#evidence-rank-score");
    const value = lab.querySelector("[data-rank-value]");
    const evidence = lab.querySelector("[data-rank-evidence-score]");
    const status = lab.querySelector("[data-rank-status]");
    const rows = [...lab.querySelectorAll("[data-rank-token]")];
    const percent = number => `${Math.round(number * 100)}%`;

    function update() {
      // Tenths make the two displayed score ties exact.
      const score = Math.round(10 * slider.valueAsNumber);
      const { selected, foilRank, backgroundRank, boundaryTie } = evaluate(score);
      value.textContent = evidence.textContent = (score / 10).toFixed(1).replace("-", "−");
      for (const row of rows) {
        const kept = selected.has(row.dataset.rankToken);
        row.classList.toggle("winner", kept);
        row.cells[2].textContent = kept ? "Selected" : "Outside";
      }
      const inclusion = selected.has("E") ? "Evidence enters the top four." : "Evidence stays outside the top four.";
      const tie = boundaryTie ? " The background token keeps its place at the tie." : "";
      status.textContent = `Evidence rank against the foil is ${percent(foilRank)}. Against all five other keys it is `
        + `${percent(backgroundRank)}. ${inclusion}${tie}`;
    }

    slider.addEventListener("input", update);
    for (const button of lab.querySelectorAll("[data-rank-preset]")) {
      button.addEventListener("click", () => {
        slider.value = button.dataset.rankPreset;
        update();
      });
    }
    update();
    controls.hidden = false;
  }

  if (typeof document !== "undefined") {
    const lab = document.querySelector("#evidence-rank-lab");
    if (lab) initialize(lab);
  }
  if (typeof module !== "undefined" && module.exports) module.exports = { evaluate };
})();
