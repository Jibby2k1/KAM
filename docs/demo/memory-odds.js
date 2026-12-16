(() => {
  const slider = document.getElementById("prior-blue");
  const output = document.getElementById("posterior-blue");
  function showForecast() {
    const percent = Number(slider.value);
    const bonus = Math.log1p(50 / percent);
    const mixed = (percent + 50) / 2;
    output.textContent = `The decoder gives blue ${percent}%. Its logit bonus is ${bonus.toFixed(2)}. The mixed forecast gives blue ${mixed.toFixed(1)}%.`;
  }
  slider.addEventListener("input", showForecast);
  showForecast();
})();
