const NS = "http://www.w3.org/2000/svg";
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
const num = v => (Math.round(v) || 0).toLocaleString("en-US");
const signed = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(Math.round(v)).toLocaleString("en-US");
const short = v => {
  const a = Math.abs(v), s = v < 0 ? "−" : "+";
  if (a >= 1e6) return s + +(a / 1e6).toFixed(1) + "M";
  if (a >= 1e3) return s + +(a / 1e3).toFixed(a >= 1e4 ? 0 : 1) + "k";
  return s + Math.round(a);
};
const pct = p => (p > 0.999 ? ">99.9%" : p < 0.001 ? "<0.1%" : (p * 100).toFixed(1) + "%");

// A square-celled board. cell(r, c) returns { fill, label, labelColor, tip, shape, stroke }.
function grid(rows, cols, cell, opts = {}) {
  const size = opts.size || 30, gap = 2, left = opts.rowLabels ? 20 : 0;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${left + cols * (size + gap)} ${rows * (size + gap)}`);
  svg.setAttribute("class", "grid");
  svg.setAttribute("role", "img");
  if (opts.label) svg.setAttribute("aria-label", opts.label);
  for (let r = 0; r < rows; r++) {
    if (opts.rowLabels) {
      const t = document.createElementNS(NS, "text");
      t.setAttribute("x", 14); t.setAttribute("y", r * (size + gap) + size / 2 + 4);
      t.setAttribute("text-anchor", "end"); t.setAttribute("font-size", 10); t.setAttribute("font-family", "var(--mono)");
      t.setAttribute("fill", "var(--muted)"); t.textContent = opts.rowLabels(r);
      svg.append(t);
    }
    for (let c = 0; c < cols; c++) {
      const v = cell(r, c) || {};
      const x = left + c * (size + gap), y = r * (size + gap);
      const g = document.createElementNS(NS, "g");
      if (v.tip) g.setAttribute("data-tip", v.tip);
      const rect = document.createElementNS(NS, "rect");
      rect.setAttribute("x", x); rect.setAttribute("y", y); rect.setAttribute("width", size); rect.setAttribute("height", size);
      rect.setAttribute("fill", v.fill || "var(--cell)");
      if (v.stroke) { rect.setAttribute("stroke", v.stroke); rect.setAttribute("stroke-width", 2); }
      g.append(rect);
      if (v.shape === "dot" || v.shape === "triangle" || v.shape === "square") {
        const color = v.shapeColor || "var(--fg)";
        let mark;
        if (v.shape === "dot") {
          mark = document.createElementNS(NS, "circle");
          mark.setAttribute("cx", x + size / 2); mark.setAttribute("cy", y + size / 2); mark.setAttribute("r", size * 0.32);
        } else if (v.shape === "triangle") {
          mark = document.createElementNS(NS, "path");
          mark.setAttribute("d", `M${x + size / 2} ${y + 4}L${x + size - 4} ${y + size - 4}L${x + 4} ${y + size - 4}Z`);
        } else {
          mark = document.createElementNS(NS, "rect");
          mark.setAttribute("x", x + 5); mark.setAttribute("y", y + 5); mark.setAttribute("width", size - 10); mark.setAttribute("height", size - 10);
        }
        mark.setAttribute("fill", color);
        g.append(mark);
      }
      if (v.label !== undefined) {
        const t = document.createElementNS(NS, "text");
        t.setAttribute("x", x + size / 2); t.setAttribute("y", y + size / 2 + 3.5);
        t.setAttribute("text-anchor", "middle"); t.setAttribute("font-size", v.labelSize || 9.5);
        t.setAttribute("font-family", "var(--mono)"); t.setAttribute("font-weight", 600);
        t.setAttribute("fill", v.labelColor || "var(--fg)"); t.textContent = v.label;
        g.append(t);
      }
      svg.append(g);
    }
  }
  return svg;
}

// A diverging colour on a log scale, so weights from 15 to 10 million all stay visible. Neutral is exactly zero.
function heat(v, max) {
  if (!v) return "var(--neutral)";
  const share = Math.max(0.18, Math.log10(1 + Math.abs(v)) / Math.log10(1 + max));
  return `color-mix(in srgb, var(${v > 0 ? "--pos" : "--neg"}) ${Math.round(share * 100)}%, var(--neutral))`;
}

function picker(host, items, onPick, start = 0) {
  host.classList.add("buttons");
  host.replaceChildren();
  const buttons = items.map((item, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = item;
    b.addEventListener("click", () => choose(i));
    host.append(b);
    return b;
  });
  function choose(i) {
    buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
    onPick(i);
  }
  choose(start);
  return choose;
}

function layers(host, items) {
  host.classList.add("layers");
  host.innerHTML = items
    .map(l => `<div class="layer"><b>${l.name}</b><span class="count">${l.count}</span><small>${l.note}</small></div>`)
    .join('<div class="arrow" aria-hidden="true">→</div>');
}

function probabilityRows(rows) {
  return `<div class="table-wrap"><table><thead><tr><th>Move</th><th class="num">Logit</th><th>Chance</th></tr></thead><tbody>${rows
    .map(r => `<tr><td>${r.name}</td><td class="num">${r.logit === undefined ? "" : num(r.logit)}</td><td><span class="mono">${pct(r.p)}</span><div class="bar"><i style="width:${(r.p * 100).toFixed(1)}%"></i></div></td></tr>`)
    .join("")}</tbody></table></div>`;
}

// One tooltip for anything with data-tip, by mouse or touch.
const tip = document.createElement("div");
tip.id = "tip";
document.body.append(tip);
function showTip(e) {
  const target = e.target.closest && e.target.closest("[data-tip]");
  if (!target) { tip.style.display = "none"; return; }
  tip.textContent = target.getAttribute("data-tip");
  tip.style.display = "block";
  const x = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8);
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 10) + "px";
}
document.addEventListener("pointermove", showTip);
document.addEventListener("pointerdown", showTip);
document.addEventListener("scroll", () => { tip.style.display = "none"; }, { passive: true });
