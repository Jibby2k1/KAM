(() => {
  const lab = document.querySelector("#joint-source-crossover");
  if (!lab) return;
  const evidence = JSON.parse(lab.querySelector("[data-crossover-scores]").textContent);
  const corpus = lab.querySelector("[data-crossover-corpus]");
  const decoder = lab.querySelector("[data-crossover-decoder]");
  const head = lab.querySelector("[data-crossover-head]");
  const loss = lab.querySelector("[data-crossover-nll]");
  const gain = lab.querySelector("[data-crossover-gain]");

  const render = () => {
    const cells = evidence[corpus.value];
    const chosen = cells[decoder.value + ":" + head.value];
    const saved = cells["query:query"] - chosen;
    loss.textContent = chosen.toFixed(5);
    gain.textContent = (saved > 0 ? "+" : "") + saved.toFixed(5);
  };

  for (const select of [corpus, decoder, head]) select.addEventListener("change", render);
  render();
  lab.hidden = false;
})();
