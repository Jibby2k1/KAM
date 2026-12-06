"use strict";

for (const lab of document.querySelectorAll("[data-order-pooling-lab]")) {
  const tokens = [1, 3];
  const positions = [0, 2];
  const button = lab.querySelector("button");
  const order = lab.querySelector("[data-token-order]");
  const mean = lab.querySelector("[data-tag-mean]");
  const bound = lab.querySelector("[data-position-product]");
  const bars = lab.querySelectorAll("meter");

  button.hidden = false;
  button.addEventListener("click", () => {
    tokens.reverse();
    const taggedMean = (tokens[0] + positions[0] + tokens[1] + positions[1]) / 2;
    const positionProduct = tokens[0] * positions[0] + tokens[1] * positions[1];
    order.textContent = tokens.join(" then ");
    mean.textContent = taggedMean;
    bound.textContent = positionProduct;
    bars[0].value = taggedMean;
    bars[1].value = positionProduct;
  });
}
