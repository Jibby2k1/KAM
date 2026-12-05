(() => {
  const lab = document.querySelector("#cache-belief-lab");
  if (!lab) return;

  const local = lab.querySelector("[name=local-byte]");
  const cache = lab.querySelector("[name=cache-byte]");
  const format = (value) => (100 * value).toFixed(1) + "%";
  const show = (key, value) => {
    lab.querySelector(`[data-value=${key}]`).textContent = format(value);
  };

  const update = () => {
    const pLocal = Number(local.value) / 100;
    const pCache = Number(cache.value) / 100;
    const heavy = 0.25 * pLocal + 0.75 * pCache;
    const prior = 2 / 7;
    const predicted = (1 - prior) * pLocal + prior * heavy;
    const posterior = prior * heavy / predicted;
    const nextTrust = 0.04 + 0.86 * posterior;
    show("local", pLocal);
    show("cache", pCache);
    show("predicted", predicted);
    show("posterior", posterior);
    show("next", 0.75 * nextTrust);
  };

  local.addEventListener("input", update);
  cache.addEventListener("input", update);
  update();
  lab.hidden = false;
})();
