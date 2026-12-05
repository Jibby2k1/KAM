(() => {
  const lab = document.getElementById("record-copy-lab");
  if (!lab) return;

  const copies = lab.querySelector('input[name="copies"]');
  const displayedCopies = lab.querySelector("[data-copy-count]");
  const flat = lab.querySelector("[data-flat-share]");
  const flatMeter = lab.querySelector("meter[data-flat]");
  const fmt = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });

  function render() {
    const count = Number(copies.value);
    const share = count / (1 + count);
    displayedCopies.value = String(count);
    flat.textContent = fmt.format(share);
    flatMeter.value = share;
  }

  copies.addEventListener("input", render);
  render();
  lab.hidden = false;
})();
