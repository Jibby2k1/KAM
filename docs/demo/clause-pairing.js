(() => {
  const lab = document.querySelector("[data-clause-pairing]");
  if (!lab) return;

  const original = [[-1, -2], [0, 1], [2, 3]];
  let pairs = original.map(([left, right]) => [left, right]);
  const controls = lab.querySelector("[data-pairing-controls]");
  const rows = Array.from(lab.querySelectorAll("[data-pairing-row]"));

  function fraction(numerator, denominator) {
    let common = denominator;
    while (numerator % common !== 0 || denominator % common !== 0) common -= 1;
    if (common === denominator) return String(numerator / common).replace("-", "−");
    return `${numerator / common}/${denominator / common}`.replace("-", "−");
  }

  function arithmetic(values) {
    return values.reduce((total, [left, right]) => ({
      left: total.left + left,
      right: total.right + right,
      products: total.products + left * right,
    }), {left: 0, right: 0, products: 0});
  }

  const reference = arithmetic(original).products;

  function render() {
    const total = arithmetic(pairs);
    const n = pairs.length;
    rows.forEach((row, index) => {
      const [left, right] = pairs[index];
      const numbers = [left, right, left * right];
      row.querySelectorAll("td").forEach((cell, column) => {
        cell.textContent = String(numbers[column]).replace("-", "−");
      });
    });
    const covariance = fraction(n * total.products - total.left * total.right, n * n);
    const difference = fraction(total.products - reference, n);
    lab.querySelector("[data-pairing-status]").textContent =
      `Population covariance ${covariance}. Change from the original is ${difference}.`;
  }

  controls.querySelector("[data-pairing-swap]").addEventListener("click", () => {
    const first = pairs[0][1];
    pairs[0][1] = pairs[2][1];
    pairs[2][1] = first;
    render();
  });
  controls.querySelector("[data-pairing-rotate]").addEventListener("click", () => {
    pairs.push(pairs.shift());
    render();
  });
  controls.querySelector("[data-pairing-reset]").addEventListener("click", () => {
    pairs = original.map(([left, right]) => [left, right]);
    render();
  });
  controls.hidden = false;
})();
