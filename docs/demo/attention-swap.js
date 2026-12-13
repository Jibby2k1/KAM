(() => {
  const input = document.getElementById('swap-strength');
  const answer = document.getElementById('swap-answer');
  const left = document.getElementById('swap-left');
  function update() {
    const gap = 2 - 4 * Number(input.value) / 100;
    const a = 100 / (1 + Math.exp(gap));
    answer.textContent = `Penalty ${input.value}% · A ${a.toFixed(1)}% · B ${(100-a).toFixed(1)}%`;
    left.style.width = a + '%';
  }
  input.addEventListener('input', update);
  update();
})();
