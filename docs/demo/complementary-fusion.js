(() => {
  const lab = document.getElementById("complementary-blend");
  if (!lab) return;

  const slider = lab.querySelector("input");
  const number = (key) => lab.querySelector(`[data-blend-output="${key}"]`);
  const trial = [
    { probability: 0.12, lexical: 0.032, geometric: 0.075, key: "found" },
    { probability: 0.88, lexical: 0.100, geometric: 0.087, key: "missed" }
  ];

  function update() {
    const share = Number(slider.value) / 100;
    let gain = 0;
    for (const row of trial) {
      const p = (1 - share) * row.lexical + share * row.geometric;
      number(row.key).value = `${(Math.round((p + Number.EPSILON) * 10000) / 100).toFixed(2)}%`;
      gain += row.probability * Math.log(p / row.lexical);
    }
    number("share").value = `${slider.value}%`;
    number("gain").value = `${gain >= 0 ? "+" : ""}${gain.toFixed(4)} nats saved per token`;
  }

  slider.addEventListener("input", update);
  update();
})();
