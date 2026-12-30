/* A line chart to read values from: point at it, touch it, or use the arrow keys, and the key above shows the values there.
   spec = { label, x: { log, from, to, ticks: [[at, text]], title, short }, y: { log, from, to, ticks, title, text(v) }, start,
            lines: [{ name, color, points: [[x, y, low?, high?]], dash }], flat: [{ name, color, y }], dots: [{ x, y, color, text }] }
   returns draw(spec), which moves the lines to new data. */
const NS = "http://www.w3.org/2000/svg";
const make = (tag, at = {}, parent) => {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(at)) if (v !== undefined) el.setAttribute(k, v);
  parent?.append(el);
  return el;
};

export function lineChart(host, first) {
  let spec = first;
  let cursor = null; // the index of the x that is read
  host.classList.add("chart");
  host.innerHTML = `<ul class="chart__key"></ul><div class="chart__box"><svg tabindex="0" role="img"></svg></div>`;
  const key = host.querySelector(".chart__key");
  const svg = host.querySelector("svg");

  const xs = () => [...new Set(spec.lines.flatMap((l) => l.points.map((p) => p[0])))].sort((a, b) => a - b);
  const scale = (axis, a, b) => {
    const f = axis.log ? Math.log : (v) => v;
    return (v) => a + ((f(v) - f(axis.from)) / (f(axis.to) - f(axis.from))) * (b - a);
  };
  const text = (v) => (v === undefined ? "" : spec.y.text ? spec.y.text(v) : v.toFixed(2));

  function draw(next) {
    if (next) spec = next;
    const width = Math.max(280, host.clientWidth);
    const small = width < 560;
    const height = small ? 270 : 330;
    const [left, right, top, low] = [small ? 38 : 48, width - 12, 12, height - 52];
    const x = scale(spec.x, left, right);
    const y = scale(spec.y, low, top);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("height", height);
    svg.setAttribute("aria-label", spec.label);
    svg.replaceChildren();
    for (const [at, name] of spec.y.ticks) {
      make("path", { class: "chart__grid", d: `M${left} ${y(at)}H${right}` }, svg);
      make("text", { x: left - 10, y: y(at) + 5, "text-anchor": "end" }, svg).textContent = name;
    }
    for (const [at, name] of spec.x.ticks) make("text", { x: x(at), y: low + 24, "text-anchor": "middle" }, svg).textContent = name;
    make("text", { class: "chart__title", x: (left + right) / 2, y: height - 4, "text-anchor": "middle" }, svg).textContent = (small && spec.x.short) || spec.x.title;
    for (const { points, color } of spec.lines) {
      if (points[0].length < 4) continue;
      const over = points.map((p) => `${x(p[0])} ${y(p[3])}`);
      const under = [...points].reverse().map((p) => `${x(p[0])} ${y(p[2])}`);
      make("path", { class: "chart__band", style: `--c:${color}`, d: `M${[...over, ...under].join("L")}Z` }, svg);
    }
    for (const { y: at, color } of spec.flat ?? []) make("path", { class: "chart__flat", style: `--c:${color}`, d: `M${left} ${y(at)}H${right}` }, svg);
    const read = make("g", { class: "chart__read", hidden: "" }, svg);
    make("path", { d: `M0 ${top}V${low}` }, read);
    for (const { points, color, dash } of spec.lines)
      make("path", { class: "chart__line", style: `--c:${color}`, "stroke-dasharray": dash, d: `M${points.map((p) => `${x(p[0])} ${y(p[1])}`).join("L")}` }, svg);
    for (const { x: a, y: b, color } of spec.dots ?? []) make("circle", { class: "chart__dot", style: `--c:${color}`, cx: x(a), cy: y(b), r: small ? 7 : 8 }, svg);
    const marks = spec.lines.map(({ color }) => make("circle", { class: "chart__at", style: `--c:${color}`, r: 5, hidden: "" }, svg));

    key.innerHTML = [...spec.lines, ...(spec.flat ?? []).map((f) => ({ ...f, flat: true }))]
      .map((l) => `<li class="${l.flat ? "is-flat" : ""}" style="--c:${l.color}"><i></i><span>${l.name}</span><b>${l.flat ? text(l.y) : ""}</b></li>`)
      .join("");
    const values = [...key.querySelectorAll("li:not(.is-flat) b")];
    const all = xs();

    function show(i) {
      cursor = i;
      const at = all[i];
      read.removeAttribute("hidden");
      read.setAttribute("transform", `translate(${x(at)} 0)`);
      spec.lines.forEach(({ points }, n) => {
        const p = points.find((q) => q[0] === at);
        marks[n][p ? "removeAttribute" : "setAttribute"]("hidden", "");
        if (p) {
          marks[n].setAttribute("cx", x(at));
          marks[n].setAttribute("cy", y(p[1]));
        }
        values[n].textContent = p ? text(p[1]) : "";
      });
    }
    const near = ({ clientX }) => {
      const box = svg.getBoundingClientRect();
      const px = ((clientX - box.left) / box.width) * width;
      show(all.reduce((best, v, i) => (Math.abs(x(v) - px) < Math.abs(x(all[best]) - px) ? i : best), 0));
    };
    svg.onpointermove = near;
    svg.onpointerdown = near;
    svg.onkeydown = (e) => {
      const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!by) return;
      e.preventDefault();
      show(Math.max(0, Math.min(all.length - 1, cursor + by)));
    };
    show(cursor !== null && cursor < all.length ? cursor : Math.max(0, all.indexOf(spec.start ?? all[all.length - 1])));
  }
  draw();
  let last = host.clientWidth;
  new ResizeObserver(() => {
    if (host.clientWidth === last) return;
    last = host.clientWidth;
    draw();
  }).observe(host);
  return draw;
}
