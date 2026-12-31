// Small SVG plots with real axes, used by every figure on the page.
{
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // Round tick positions covering a range.
  const ticks = (low, high, count) => {
    const rough = (high - low) / count, power = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough * 0.999);
    const out = [];
    for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
    return out;
  };
  const short = (v) => Math.abs(v) >= 1000 ? v.toLocaleString("en") : String(+v.toPrecision(4));

  // Brightness changes are given in ppm and shown in percent when they are large.
  const unit = (values) => {
    const top = Math.max(...values.map(Math.abs));
    return top >= 3000 ? { by: 1e4, name: "%" } : { by: 1, name: "ppm" };
  };

  // series: [{ x, y, color, kind: "dots" | "line" | "steps", name }]
  const plot = (svg, { series, x, y, xName, yName, bands = [], rules = [], xTicks = 4, yTicks = 4, compact = false, format = short, yMarks, pick, tell }) => {
    const W = svg.clientWidth, H = svg.clientHeight;
    if (!W) return;
    const xs = series.flatMap((s) => s.x), ys = series.flatMap((s) => s.y);
    const [x0, x1] = x || [Math.min(...xs), Math.max(...xs)];
    let [y0, y1] = y || [Math.min(...ys, 0), Math.max(...ys, 0)];
    if (!y) { const pad = (y1 - y0) * 0.07 || 1; y0 -= pad; y1 += pad; }
    const marks = yMarks ? yMarks.map((m) => m.at) : ticks(y0, y1, yTicks), labels = yMarks ? yMarks.map((m) => m.name) : marks.map(format);
    const L = Math.max(...labels.map((t) => t.length)) * 7 + (yName ? 28 : 9), R = 8, T = 8, B = xName ? 40 : 22;
    const px = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), py = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
    let s = "";
    for (const b of bands) s += `<rect x="${px(b.from)}" width="${Math.max(0, px(b.to) - px(b.from))}" y="${T}" height="${H - T - B}" fill="var(${b.color})" opacity="${b.opacity}" shape-rendering="crispEdges"/>`;
    marks.forEach((v, i) => { s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}"/><text x="${L - 6}" y="${py(v) + 4}" text-anchor="end">${labels[i]}</text>`; });
    ticks(x0, x1, xTicks).forEach((v) => { s += `<line class="tick" x1="${px(v)}" x2="${px(v)}" y1="${H - B}" y2="${H - B + 4}"/><text x="${px(v)}" y="${H - B + 17}" text-anchor="middle">${short(v)}</text>`; });
    s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/>`;
    for (const r of rules) s += r.x != null ? `<line class="rule" x1="${px(r.x)}" x2="${px(r.x)}" y1="${T}" y2="${H - B}"/>` : `<line class="rule" x1="${px(r.from[0])}" y1="${py(r.from[1])}" x2="${px(r.to[0])}" y2="${py(r.to[1])}"/>`;
    const clip = `c${svg.id}`;
    s += `<clipPath id="${clip}"><rect x="${L}" y="${T - 5}" width="${W - L - R + 5}" height="${H - T - B + 5}"/></clipPath><g clip-path="url(#${clip})">`;
    for (const { x: a, y: b, color, kind = "dots" } of series) {
      if (kind === "dots") s += a.map((v, i) => `<circle cx="${px(v).toFixed(1)}" cy="${py(b[i]).toFixed(1)}" r="${compact ? 1.4 : a.length > 150 ? 1.6 : 2}" fill="var(${color})"/>`).join("");
      if (kind === "line") s += `<path d="M${a.map((v, i) => `${px(v).toFixed(1)} ${py(b[i]).toFixed(1)}`).join("L")}" fill="none" stroke="var(${color})" stroke-width="2"/>`;
      if (kind === "marks") s += a.map((v, i) => `<circle cx="${px(v)}" cy="${py(b[i])}" r="4.5" fill="var(${color})"/>`).join("");
    }
    s += "</g>";
    if (xName) s += `<text class="name" x="${L + (W - L - R) / 2}" y="${H - 4}" text-anchor="middle">${esc(xName)}</text>`;
    if (yName) s += `<text class="name" transform="translate(11 ${T + (H - T - B) / 2}) rotate(-90)" text-anchor="middle">${esc(yName)}</text>`;
    s += `<g class="hover" visibility="hidden"><line y1="${T}" y2="${H - B}"/><rect height="22" rx="3"/><text></text></g>`;
    svg.innerHTML = s;

    const hover = svg.querySelector(".hover"), first = series[0];
    let now = first.x.length >> 1;
    const show = (best) => {
      now = best;
      const say = tell ? tell(best) : `${short(+first.x[best].toPrecision(3))}: ` + series.filter((q) => q.y[best] != null).map((q) => (q.name ? q.name + " " : "") + format(+q.y[best].toPrecision(3))).join(", ");
      const [line, box, text] = hover.children, X = px(first.x[best]), wide = say.length * 6.7 + 14, left = Math.min(W - wide - 2, Math.max(2, X + 8));
      line.setAttribute("x1", X); line.setAttribute("x2", X); text.textContent = say;
      box.setAttribute("x", left); box.setAttribute("y", T); box.setAttribute("width", wide); text.setAttribute("x", left + 7); text.setAttribute("y", T + 15);
      hover.setAttribute("visibility", "visible");
      return say;
    };
    const hide = () => hover.setAttribute("visibility", "hidden");
    svg.onpointermove = (e) => {
      const at = x0 + ((e.clientX - svg.getBoundingClientRect().left - L) / (W - L - R)) * (x1 - x0);
      let best = 0;
      first.x.forEach((v, i) => { if (Math.abs(v - at) < Math.abs(first.x[best] - at)) best = i; });
      show(pick ? pick(at) : best);
    };
    svg.onpointerleave = hide;
    if (compact) return;

    // The arrow keys read the same values for people who do not use a mouse.
    const last = first.x.length - 1, stride = pick ? 2 : 1;
    const label = svg.getAttribute("aria-label") || "Plot";
    if (!label.includes("arrow keys")) svg.setAttribute("aria-label", `${label}. Use the left and right arrow keys to read values`);
    svg.setAttribute("tabindex", "0");
    svg.onfocus = () => { if (svg.matches(":focus-visible")) show(now); };
    svg.onblur = hide;
    svg.onkeydown = (e) => {
      const to = { ArrowLeft: now - stride, ArrowRight: now + stride, Home: 0, End: last }[e.key];
      if (to == null) return;
      e.preventDefault();
      const said = show(Math.max(0, Math.min(last, to))), live = document.getElementById("spoken");
      if (live) live.textContent = said;
    };
  };

  const spread = (count, half) => Array.from({ length: count }, (_, i) => ((i + 0.5) / count * 2 - 1) * half);
  globalThis.PLOT = { plot, unit, spread, short };
}

// ﹏𓊝﹏
