// A floating "On this page" menu, built from the page's own headings. Self-contained, so any page can use it:
//   <script src="…/explain/toc.js" data-headings="h2"></script>
// data-headings picks the headings to list (default "h2"). The menu sits in the empty space left of the page's .wrap column,
// shows only where it fits, and highlights the section being read. Colours come from the page's own variables.
(() => {
  const script = document.currentScript;
  const selector = (script && script.dataset.headings) || "h2";
  const wrap = document.querySelector(".wrap");
  const headings = [...document.querySelectorAll(selector)].filter(h => h.textContent.trim());
  if (!wrap || headings.length < 2) return;

  const style = document.createElement("style");
  style.textContent = `
    .toc { position: fixed; top: 110px; width: 170px; z-index: 5; display: none; font-family: inherit; }
    .toc.visible { display: block; }
    .toc-title { font: 600 .72rem ui-monospace, Menlo, Consolas, monospace; text-transform: uppercase; letter-spacing: .06em;
      color: var(--muted); margin: 0 0 8px; max-width: none; }
    .toc ul { list-style: none; margin: 0; padding: 0; max-width: none; }
    .toc li { margin: 0; color: inherit; }
    .toc a { display: block; padding: 5px 0 5px 12px; border-left: 2px solid var(--line); color: var(--muted); text-decoration: none;
      font-size: .84rem; line-height: 1.35; }
    .toc a:hover { color: var(--fg); }
    .toc a.active { color: var(--fg); border-left-color: var(--plane, var(--before, currentColor)); font-weight: 600; }
    @media (prefers-reduced-motion: no-preference) { html { scroll-behavior: smooth; } }`;
  document.head.append(style);

  const used = new Set();
  const slug = text => {
    let s = text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "section";
    for (let n = 2; used.has(s) || (document.getElementById(s) && !headings.some(h => h.id === s)); n++) s = s.replace(/-\d+$/, "") + "-" + n;
    used.add(s);
    return s;
  };
  headings.forEach(h => { if (!h.id) h.id = slug(h.textContent); else used.add(h.id); });

  const nav = document.createElement("nav");
  nav.className = "toc";
  nav.setAttribute("aria-label", "On this page");
  nav.innerHTML = `<p class="toc-title">On this page</p><ul>${headings
    .map(h => `<li><a href="#${h.id}"></a></li>`).join("")}</ul>`;
  nav.querySelectorAll("a").forEach((a, i) => { a.textContent = headings[i].textContent.trim(); });
  document.body.append(nav);
  const links = [...nav.querySelectorAll("a")];

  // Place it 20px left of the column, and show it only when it fits there.
  function place() {
    const left = wrap.getBoundingClientRect().left + parseFloat(getComputedStyle(wrap).paddingLeft) - 20 - 170;
    nav.classList.toggle("visible", left >= 16);
    nav.style.left = left + "px";
  }
  // Highlight the last heading above a third of the way down the window, or the last one at the bottom of the page.
  function markActive() {
    let current = 0;
    headings.forEach((h, i) => { if (h.getBoundingClientRect().top < innerHeight / 3) current = i; });
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) current = headings.length - 1;
    links.forEach((a, i) => {
      a.classList.toggle("active", i === current);
      if (i === current) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
    });
  }
  let pending = false;
  addEventListener("scroll", () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; markActive(); });
  }, { passive: true });
  addEventListener("resize", () => { place(); markActive(); });
  place();
  markActive();
})();
