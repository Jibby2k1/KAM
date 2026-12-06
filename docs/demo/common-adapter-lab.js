(function () {
  const lab = document.getElementById("common-adapter-lab");
  if (!lab) return;

  const measured = {"england": [0.0, 5.8725, 1.9538, 13.0598, -2.2549, 6.8021, 2.2509, 17.2121], "nonfiction": [0.0, 8.0885, 2.8465, 14.5718, 4.2143, 13.7536, 9.0882, 22.3105]};
  const controls = Array.from(lab.querySelectorAll("input[type=checkbox]"));
  const outputs = Object.fromEntries(
    Array.from(lab.querySelectorAll("output[data-cohort]"), (node) => [node.dataset.cohort, node])
  );

  function update() {
    const mask = controls.reduce((sum, node) => sum + (node.checked ? Number(node.value) : 0), 0);
    for (const [cohort, values] of Object.entries(measured)) {
      const value = values[mask];
      outputs[cohort].textContent = `${value > 0 ? "+" : ""}${value.toFixed(2)}`;
    }
  }

  controls.forEach((node) => node.addEventListener("change", update));
  update();
  lab.hidden = false;
})();
