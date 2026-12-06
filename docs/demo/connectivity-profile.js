(() => {
  const lab = document.querySelector("#connectivity-threshold");
  if (!lab) return;
  const threshold = lab.querySelector("input[type=range]");
  const phase = lab.querySelector("[data-connection-phase]");
  const type = lab.querySelector("[data-connection-kind]");
  const cutoff = lab.querySelector("[data-connection-value]");
  const percent = new Intl.NumberFormat(undefined, {style:"percent", maximumFractionDigits:1});
  fetch("media/connectivity-profiles.json")
    .then(response => {
      if (!response.ok) throw new Error("Connectivity profiles unavailable");
      return response.json();
    })
    .then(data => {
      function update() {
        const i = Number(threshold.value);
        const value = data.thresholds[i].toFixed(2);
        cutoff.value = value;
        threshold.setAttribute("aria-valuetext", value);
        for (const arm of ["dot","wider_lexical"]) {
          const share = data.profiles[arm][phase.value][type.value][i];
          lab.querySelector(`[data-connection-meter="${arm}"]`).value = share;
          lab.querySelector(`[data-connection-label="${arm}"]`).textContent = percent.format(share);
        }
      }
      threshold.max = String(data.thresholds.length - 1);
      threshold.addEventListener("input",update);
      phase.addEventListener("change",update);
      type.addEventListener("change",update);
      update();
      lab.hidden = false;
    })
    .catch(() => { lab.hidden = true; });
})();
