(() => {
  const slider = document.getElementById("credit-share");
  const label = document.getElementById("credit-saving");
  if (!slider || !label) return;
  // Interpolate the five bin shares, holding rOpenSci gains fixed.
  const show = () => {
    const t = Number(slider.value) / 100;
    const gain = (1 - t) * -3.52 + t * 7.93;
    const verdict = Math.abs(gain) < 0.005 ? "break even" :
      (gain > 0 ? "save " : "lose ") + Math.abs(gain).toFixed(2) + " millinats per target";
    label.textContent = (100 - slider.value) + "% Reuters mix + " +
      slider.value + "% rOpenSci mix. Surprise weights " + verdict + ".";
  };
  slider.addEventListener("input", show);
  show();
})();
