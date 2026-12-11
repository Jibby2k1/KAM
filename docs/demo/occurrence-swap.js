"use strict";

const occurrenceWeight = document.getElementById("occurrence-first-weight");
const occurrenceGap = document.getElementById("occurrence-value-gap");

if (occurrenceWeight && occurrenceGap) {
  function renderOccurrenceSwap() {
    const first = Number(occurrenceWeight.value) / 100;
    const second = (60 - Number(occurrenceWeight.value)) / 100;
    const gap = Number(occurrenceGap.value);
    const original = first + second * (1 + gap);
    const swapped = first * (1 + gap) + second;

    document.getElementById("occurrence-weight-label").textContent = first.toFixed(2);
    document.getElementById("occurrence-gap-label").textContent = gap.toFixed(1);
    document.getElementById("occurrence-stock-value").textContent = original.toFixed(2);
    document.getElementById("occurrence-swapped-value").textContent = swapped.toFixed(2);
    document.getElementById("occurrence-joint-value").textContent = original.toFixed(2);
  }

  occurrenceWeight.addEventListener("input", renderOccurrenceSwap);
  occurrenceGap.addEventListener("input", renderOccurrenceSwap);
  renderOccurrenceSwap();
}
