(() => {
  "use strict";

  const lab = document.getElementById("three-donor-lab");
  if (lab) {
    const controls = lab.querySelector("[data-donor-controls]");
    const codes = { A: 0, B: -1, C: 1 };
    const display = { "-1": "−1", "0": "0", "1": "+1" };
    const points = [...lab.querySelectorAll("[data-donor-point]")];
    const bitValue = lab.querySelector("[data-donor-bit]");
    const gateAnswer = lab.querySelector("[data-donor-gate]");
    const scalarValue = lab.querySelector("[data-donor-value]");
    const scalarAnswer = lab.querySelector("[data-donor-decoder]");
    const status = lab.querySelector("[data-donor-status]");

    function render() {
      const donor = controls.querySelector("input:checked").value;
      const value = codes[donor];
      const agreement = Number(donor === "A");
      const gate = agreement ? "A" : "B";
      const ranked = Object.entries(codes)
        .map(([answer, code]) => [answer, 2 * code * value - code ** 2])
        .sort((left, right) => right[1] - left[1]);
      const [winner] = ranked[0];

      for (const point of points) {
        if (point.dataset.donorPoint === donor) {
          point.setAttribute("aria-current", "true");
        } else {
          point.removeAttribute("aria-current");
        }
      }
      bitValue.textContent = String(agreement);
      gateAnswer.textContent = gate;
      scalarValue.textContent = display[value];
      scalarAnswer.textContent = winner;
      status.textContent = `Donor ${donor} gives the gate bit ${agreement}. The gate chooses ${gate} and the scalar readout chooses ${winner}.`;
    }

    controls.addEventListener("change", render);
    controls.hidden = false;
    render();
  }
})();
