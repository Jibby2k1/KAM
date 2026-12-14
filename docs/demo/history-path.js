(() => {
  const el = key => document.getElementById("hp-" + key);
  const slider = el("width");
  function show() {
    const k = Number(slider.value);
    const ns = [k, 2 * k - 1, 2 * k, k];
    const bars = el("bars");
    bars.replaceChildren();
    ns.forEach((n, row) => {
      for (let i = 0; i < 24; ++i) {
        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        const color = row === 3 ? "#078476" : "#5274b1";
        for (const [key, value] of Object.entries({
          x: 184 + i * 16, y: 6 + row * 43, width: 13, height: 24, rx: 2,
          fill: i < 24 - n ? "#97a6b4" : color, opacity: i < 24 - n ? 0.23 : 1
        })) rect.setAttribute(key, value);
        bars.appendChild(rect);
      }
      const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
      label.setAttribute("x", 579);
      label.setAttribute("y", 24 + row * 43);
      label.setAttribute("fill", "currentColor");
      label.textContent = n;
      bars.appendChild(label);
    });
    el("value").textContent = k;
    el("summary").textContent = "Two layers can reach " + (2*k-1) + " input " + (k===1?"ID":"IDs") + ". The local embedding can add one more. Recomputing the last " + k + (k===1?" token":" tokens") + " closes both paths to earlier inputs.";
  }
  slider.addEventListener("input", show);
  show();
})();
