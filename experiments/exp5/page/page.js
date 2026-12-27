// Experiment 5: the results page. Source of the script that visualization.py writes into index.html.
//
// The page's data is the JSON of the element with id "exp5-data": per seed, the records of grids.json as they are, the
// sentences of "What this grid shows", the numbers of prefix_check.json and, for the three follow-up experiments, what
// visualization.follow_data keeps of paths.json, attention.json and headfinal.json. Nothing is requested from anywhere.
// The state (contrast, variant, direction, seed, offset, site, position, the measurement that colours the picture, theme;
// and for the follow-up sections the scoring, one head or both heads of a layer, the head or layer, the route and the run)
// lives in the URL hash: it is read on load and written on every change.
//
// Every text that comes from the data is inserted with textContent, never as HTML.
(function () {
  "use strict";

  const DATA = JSON.parse(document.getElementById("exp5-data").textContent);
  const NS = "http://www.w3.org/2000/svg";
  const SITES = DATA.site_labels;  // bottom to top: Embedding, Layer 0 .. Layer 3
  const ROLES = DATA.roles;        // original, counterfactual, other
  const MEASUREMENTS = DATA.measurements;  // { key, name, gloss }: m2, m1, m0
  const ROLE_TEXT = { original: "the original's word", counterfactual: "the counterfactual's word", other: "another word" };
  const MINUS = "\u2212";
  const $ = (query) => document.querySelector(query);
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

  // ------------------------------------------------------------------------------------------------------------------
  // building nodes, formatting numbers
  // ------------------------------------------------------------------------------------------------------------------

  function fill(node, attrs, kids) {
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) node.append(kid);  // a string becomes a text node
    return node;
  }
  const h = (tag, attrs, ...kids) => fill(document.createElement(tag), attrs, kids);
  const s = (tag, attrs, ...kids) => fill(document.createElementNS(NS, tag), attrs, kids);
  const put = (node, ...kids) => fill(node, null, kids);  // append nodes, strings and nested lists; skips null
  const code = (text) => h("code", { text });
  const missing = (value) => value === null || value === undefined;
  function prose(text) {  // a sentence of the data with its `code` spans
    return text.split("`").map((part, i) => (i % 2 ? code(part) : part));
  }

  // A number that is not negative, rounded as Python's format rounds it, so that the page and summary.md agree: an exact
  // tie (0.125, 12.5) goes to the even digit, where toFixed alone sends it up.
  function fixed(value, decimals) {
    const up = value.toFixed(decimals), long = value.toFixed(decimals + 40), cut = long.length - 40;
    if (long.slice(cut) !== "5" + "0".repeat(39)) return up;
    const down = long.slice(0, decimals ? cut : cut - 1);
    return Number(down[down.length - 1]) % 2 === 0 ? down : up;
  }
  // A true minus sign; a plus sign when asked. A negative number that rounds to zero keeps its minus sign and never gets a plus.
  function plain(value, decimals, plus) {
    if (missing(value)) return "n/a";
    return (value < 0 ? MINUS : plus ? "+" : "") + fixed(Math.abs(value), decimals);
  }
  const f2 = (value) => plain(value, 2);
  // With an explicit sign, for logit differences. Where the decimals asked for would show a signed zero, more are written (+0.04, not +0.0).
  function sg(value, decimals) {
    if (missing(value)) return "n/a";
    let digits = decimals === undefined ? 2 : decimals;
    const most = digits + 6;
    while (digits < most && value !== 0 && Number(fixed(Math.abs(value), digits)) === 0) digits++;
    if (Number(fixed(Math.abs(value), digits)) === 0) return plain(0, decimals === undefined ? 2 : decimals);  // nothing to show: a zero without a sign
    return plain(value, digits, true);
  }
  function fm(value) {  // a mean of a measurement: more decimals where two would read as a cut-off that the mean is below (0.199, not 0.20)
    if (missing(value)) return "n/a";
    let decimals = 2;
    const lands = () => [DATA.partial, DATA.carries].some((cut) => value < cut && Math.sign(value) * Number(fixed(Math.abs(value), decimals)) >= cut);
    while (decimals < 6 && lands()) decimals++;
    return plain(value, decimals);
  }
  const pm = (mean, std) => (missing(mean) ? "n/a" : fm(mean) + " ± " + f2(std));
  const spm = (mean, std) => (missing(mean) ? "n/a" : sg(mean) + " ± " + f2(std));
  const pct = (rate) => (missing(rate) ? "n/a" : fixed(rate * 100, 0) + "%");
  const siteShort = (site) => (site.startsWith("Layer ") ? "L" + site.slice(6) : "Emb");
  const siteWords = (site) => (site.startsWith("Layer ") ? "after " + site : "at the " + site);
  function verdictWords(verdict) {
    return { carries: "carries", partial: "partial", none: "below " + DATA.partial, "not reported": "not reported" }[verdict] || verdict;
  }
  function verdictMark(verdict) { return verdict === "carries" ? "\u25C6" : verdict === "partial" ? "\u25C7" : null; }
  const standardError = (g, key, si, ci) => g[key].std[si][ci] / Math.sqrt(g.n_kept);
  function nearNote(g, key, si, ci) {  // the cut-offs that the mean of a cell is within two standard errors of
    const mean = g[key].mean[si][ci];
    if (missing(mean)) return null;
    const error = standardError(g, key, si, ci);
    const near = [DATA.partial, DATA.carries].filter((cut) => Math.abs(mean - cut) < DATA.near_errors * error);
    return near.length ? "within two standard errors of the cut-off " + near.join(" and of ") : null;
  }
  // In verb_into_adj the swapped verb is not in the original: a cell at the shared verb that carries or is partial needs its caution beside it.
  function cautioned(g, si, ci) {
    const verdict = g.reported && ci >= 0 ? g.m2.verdict[si][ci] : null;
    return g.direction === "verb_into_adj" && g.positions[ci] === g.layout.verb && (verdict === "carries" || verdict === "partial");
  }
  const CAUTION = "verb_into_adj: this says that the shared verb is no longer preferred, not that the swapped verb is written";

  const probe = document.createElement("canvas").getContext("2d");
  const rootStyle = () => getComputedStyle(document.documentElement);
  const SANS = rootStyle().getPropertyValue("--sans").trim();
  const MONO = rootStyle().getPropertyValue("--mono").trim();
  function textWidth(text, font) { probe.font = font; return probe.measureText(text).width; }
  const tokenFont = (token) => (token.startsWith("<") ? "10.5px " + MONO : "700 12px " + SANS);
  const smallFont = (cls) => ((cls || "").includes("strong") ? "600 " : "") + "11px " + SANS;
  function wrapText(text, font, width) {  // the words of a text in lines no wider than a width
    const lines = [];
    for (const word of text.split(" ")) {
      const last = lines.length - 1;
      if (last >= 0 && textWidth(lines[last] + " " + word, font) <= width) lines[last] += " " + word;
      else lines.push(word);
    }
    return lines;
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the state and the URL hash
  // ------------------------------------------------------------------------------------------------------------------

  const state = {};
  const KEYS = ["contrast", "variant", "direction", "seed", "offset", "site", "position", "colour"];

  function defaults() {
    const d = DATA.default;
    return { contrast: d.contrast, variant: d.variant, direction: d.direction, seed: DATA.seed_list[0], offset: d.offset, site: d.site, position: null,
             colour: d.colour, theme: null };
  }

  let opensAt = null;  // where the page opens: a section named in the address, or the explorer when the address holds a state

  // The directions were renamed on 2026-12-23, from original first to counterfactual first. An address saved before
  // that names the same patch under its old name, so it is read as the new one and not left at the default.
  const RENAMED_DIRECTIONS = {"adj_to_verb": "verb_into_adj", "verb_to_adj": "adj_into_verb"};

  function fromHash() {  // keys and values are matched without regard to case; a value that is not offered leaves the default
    const raw = location.hash.replace(/^#/, ""), out = defaults();
    if (raw && !raw.includes("=")) {
      if (document.getElementById(raw)) opensAt = raw;
      return out;
    }
    const query = new Map([...new URLSearchParams(raw)].map(([key, value]) => [key.toLowerCase(), value]));
    const take = (key, allowed) => {
      if (!query.has(key)) return;
      const found = allowed.find((one) => String(one).toLowerCase() === query.get(key).toLowerCase());
      if (found !== undefined) out[key] = found;
    };
    take("contrast", DATA.contrast_order);
    take("variant", DATA.variants);
    const renamed = RENAMED_DIRECTIONS[(query.get("direction") || "").toLowerCase()];
    if (renamed) query.set("direction", renamed);
    take("direction", DATA.directions.map((d) => d.name));
    take("seed", DATA.seed_list);
    take("offset", DATA.offsets);
    take("site", SITES);
    take("colour", MEASUREMENTS.map((m) => m.key));
    take("theme", ["light", "dark"]);
    const position = Number(query.get("position"));
    if (query.has("position") && Number.isInteger(position) && position >= 1) out.position = position;
    if (KEYS.some((key) => query.has(key))) opensAt = "explorer";
    return out;
  }

  function hashText() {
    const parts = KEYS.map((key) => key + "=" + encodeURIComponent(state[key])).concat(followParts());  // the keys of the follow-up sections only where they are not the default
    if (state.theme) parts.push("theme=" + state.theme);
    return "#" + parts.join("&");
  }
  function writeHash() {
    if (hashText() !== location.hash) history.replaceState(null, "", hashText());
  }

  const gridName = (st) => `${st.contrast}_${st.variant}_${st.direction}_offset${st.offset}`;
  function gridOf(st) {
    const seed = DATA.seeds[st.seed];
    return seed ? seed.grids[gridName(st)] : undefined;
  }
  function settle() {  // the selected position must be a patched position of the selected grid; the default is the shared verb
    const g = gridOf(state);
    if (g && !g.positions.includes(state.position)) state.position = g.layout.verb;
    if (!g && missing(state.position)) state.position = 1;
    settleFollow();
  }

  // A change of grid keeps the selected cell's role: the shared verb stays the shared verb, the swapped word the swapped word.
  // With show, the page goes to the explorer. With an origin ({ id, label }: the place the reader comes from) the jump is a new entry of
  // the browser's history, so that its Back button returns there, and a control at the edge of the window does the same.
  function update(patch, show, origin) {
    const before = gridOf(state);
    const role = !before ? "verb" : state.position === before.layout.verb ? "verb" : state.position === before.layout.swap ? "swap" : null;
    const routeRole = followRouteRole();  // the selected route of the path patching keeps its role too
    if (show && origin) history.replaceState({ exp5: origin.id, state: { ...state } }, "");  // the entry that is left: its place and its state
    Object.assign(state, patch);
    const g = gridOf(state);
    if (g && !("position" in patch) && role) state.position = g.layout[role];
    followKeepRole(routeRole, patch);
    settle();
    if (show && origin) history.pushState(null, "", hashText()); else writeHash();
    renderAll();
    if (show) { $("#explorer").scrollIntoView(); setBack(origin || null); }
  }
  function setBack(origin) {  // the control that returns to where a jump to the explorer came from
    const bar = $("#back");
    bar.replaceChildren();
    bar.hidden = !origin;
    if (!origin) return;
    const leave = () => { setBack(null); document.getElementById(origin.id).scrollIntoView({ block: "center" }); };
    put(bar, h("button", { type: "button", class: "backto", onclick: leave }, "\u2190 Back to ", h("b", { text: origin.label })),
             h("button", { type: "button", class: "backclose", "aria-label": "Hide this control", onclick: () => setBack(null) }, "\u00D7"));
  }
  function select(site, position) { update({ site, position }); }

  function moveSelection(event) {  // the arrow keys, in the lattice of the picture and in a grid
    const g = gridOf(state);
    if (!g) return;
    const step = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, 0], ArrowDown: [-1, 0] }[event.key];
    if (!step) return;
    event.preventDefault();
    const si = clamp(SITES.indexOf(state.site) + step[0], 0, SITES.length - 1);
    const ci = clamp(g.positions.indexOf(state.position) + step[1], 0, g.positions.length - 1);
    select(SITES[si], g.positions[ci]);
  }

  // ------------------------------------------------------------------------------------------------------------------
  // colours: the sequential ramp of the measurements, read from the stylesheet of the active theme
  // ------------------------------------------------------------------------------------------------------------------

  let RAMP = [];
  function hexRgb(hex) { const n = parseInt(hex.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
  function readRamp(name) {  // the steps --<name>-0, --<name>-1, ... of the active theme
    const steps = [];
    for (let i = 0; ; i++) {
      const value = rootStyle().getPropertyValue(`--${name}-${i}`).trim();
      if (!value) return steps;
      steps.push(hexRgb(value));
    }
  }
  function heat(value) {  // a value clipped to 0 .. 1, on the ramp
    const u = clamp(value, 0, 1) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(u)), f = u - i;
    return RAMP[i].map((a, k) => Math.round(a + (RAMP[i + 1][k] - a) * f));
  }
  function luminance(rgb) {
    const [r, g, b] = rgb.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  const rgbText = (rgb) => `rgb(${rgb.join(",")})`;
  function inkOn(rgb) {  // the text on a fill: white or near-black, whichever contrasts more
    const l = luminance(rgb);
    return 1.05 / (l + 0.05) >= (l + 0.05) / (luminance([11, 11, 11]) + 0.05) ? "#ffffff" : "#0b0b0b";
  }
  function paint(node, value) {
    const rgb = heat(value);
    node.style.background = rgbText(rgb);
    node.style.color = inkOn(rgb);
  }

  function applyTheme() {
    if (state.theme) document.documentElement.dataset.theme = state.theme;
    else delete document.documentElement.dataset.theme;
    document.querySelectorAll("[data-set-theme]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.setTheme === (state.theme || "system"))));
    RAMP = readRamp("seq");
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the hover layer
  // ------------------------------------------------------------------------------------------------------------------

  const tip = $("#tip");
  function showTip(info, x, y) {
    tip.replaceChildren(h("div", { class: "tt", text: info.title }), info.sub ? h("div", { class: "ts", text: info.sub }) : null,
                        h("dl", null, info.rows.map(([label, value]) => [h("dt", { text: label }), h("dd", { text: value })])),
                        info.foot ? h("div", { class: "tf", text: info.foot }) : null);
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    let left = x + 14, top = y + 16;
    if (left + box.width > innerWidth - 8) left = Math.max(8, x - box.width - 14);
    if (top + box.height > innerHeight - 8) top = Math.max(8, y - box.height - 12);
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }
  function hideTip() { tip.hidden = true; }
  function hover(node, info) {
    node.addEventListener("pointermove", (event) => showTip(info(), event.clientX, event.clientY));
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", () => { const box = node.getBoundingClientRect(); showTip(info(), box.right - 10, box.bottom - 12); });  // the same details by keyboard
    node.addEventListener("blur", hideTip);
  }

  // A figure wider than its card scrolls sideways inside it. The cut edge fades, and a line under the figure says so.
  const watched = new WeakSet();
  function markScroller(box) {
    const more = box.scrollWidth - box.clientWidth > 2;
    box.classList.toggle("cut-right", more && box.scrollLeft + box.clientWidth < box.scrollWidth - 2);
    box.classList.toggle("cut-left", more && box.scrollLeft > 2);
    let hint = box.nextElementSibling;
    if (!hint || !hint.classList.contains("scrollhint")) {
      if (!more) return;
      hint = h("p", { class: "scrollhint", text: "This figure is wider than the window: scroll it sideways to see the rest." });
      box.after(hint);
    }
    hint.hidden = !more;
  }
  function markScrollers() {
    document.querySelectorAll(".scroll").forEach((box) => {
      if (!watched.has(box)) { watched.add(box); box.addEventListener("scroll", () => markScroller(box), { passive: true }); }
      markScroller(box);
    });
  }

  function roleOf(g, position) {
    return position === g.layout.swap ? "the swapped word" : position === g.layout.verb ? "the shared verb" : null;
  }
  function otherWords(g, si, ci) {  // the named other words of a cell: "fears 62% (a word absent from the original)"
    const words = g.other_words.words[si][ci] || [];
    return words.map((one) => `${one.word} ${pct(one.share)} (${DATA.tag_text[one.tag] || one.tag})`);
  }

  const gridWords = (g) => `seed ${g.seed}, ${g.contrast} ${g.variant}, ${g.direction}, offset ${g.offset}`;
  function cellInfo(g, si, ci, outside) {  // every number of one cell; for a cell outside the explorer, also the grid it belongs to
    const position = g.positions[ci], role = roleOf(g, position), P = g.pair0;
    const words = `original: ${P.original.tokens[position]} · counterfactual: ${P.counterfactual.tokens[position]} (pair 0)`;
    const info = { title: `${SITES[si]}, position ${position}` + (role ? `, ${role}` : ""), sub: words, rows: [], foot: g.kept_text };
    if (outside) info.rows.push(["Grid", gridWords(g)]);
    if (!g.reported) { info.rows.push(["This grid", "not reported"]); return info; }
    const measured = (key, name, verdict) => {
      info.rows.push([name, pm(g[key].mean[si][ci], g[key].std[si][ci]) + (verdict ? ` · ${verdictWords(g[key].verdict[si][ci])}` : "")]);
      info.rows.push(["\u2003standard error", plain(standardError(g, key, si, ci), 3)]);
      const near = verdict && nearNote(g, key, si, ci);
      if (near) info.rows.push(["\u2003note", near]);
    };
    measured("m2", "M2", true);
    if (g.m1.reported) measured("m1", "M1", true); else info.rows.push(["M1", "not reported"]);
    measured("m0", "M0 (control)", false);
    info.rows.push(["Relativizer measurement", pm(g.mrel.mean[si][ci], g.mrel.std[si][ci])]);
    info.rows.push(["Raw difference, before", spm(g.raw.before.mean, g.raw.before.std)]);
    info.rows.push(["Raw difference, after", spm(g.raw.after.mean[si][ci], g.raw.after.std[si][ci])]);
    ROLES.forEach((name, r) => info.rows.push([`On top: ${ROLE_TEXT[name]}`, pct(g.roles.after[r][si][ci])]));
    const named = otherWords(g, si, ci);
    if (named.length) info.rows.push(["Other words", named.join("; ")]);
    return info;
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the pickers (built once; a change only moves the pressed state)
  // ------------------------------------------------------------------------------------------------------------------

  function segmented(label, key, options) {
    const group = h("div", { class: "seg", role: "group", "aria-label": label });
    for (const option of options) {
      group.append(h("button", { type: "button", "data-key": key, "data-value": String(option.value), "aria-pressed": "false", title: option.title || null,
                                 onclick: () => update({ [key]: option.value }) }, option.text, option.sub ? h("small", { text: option.sub }) : null));
    }
    return h("div", { class: "pick" }, h("p", { class: "pick-label", text: label }), group);
  }

  function buildControls() {
    const groups = h("div", { class: "tilegroups" });
    DATA.contrast_groups.forEach((group, index) => {
      const tiles = h("div", { class: "tiles", role: "group", "aria-label": group.label });
      for (const name of group.names) {
        const c = DATA.contrasts[name];
        tiles.append(h("button", { type: "button", class: "tile", "data-contrast": name, "aria-pressed": "false", onclick: () => update({ contrast: name }) },
                       h("b", { text: name }), c.note ? h("span", { class: "tnote", text: c.note }) : null,
                       h("span", { class: "closes" }, h("i", { text: "adjective: " }), c.closes_adjective),
                       h("span", { class: "closes" }, h("i", { text: "verb: " }), c.closes_verb)));
      }
      const label = h("p", { class: "pick-label" }, group.label,
                      index === 0 ? h("span", { class: "plain", text: " · each tile: the clause the shared verb closes in the adjective sentence, and in the verb sentence" }) : null);
      groups.append(h("div", { class: "tilegroup " + (index === 0 ? "wide" : "narrow") }, label, tiles));
    });
    const row = h("div", { class: "pickrow" },
      segmented("Direction", "direction", DATA.directions.map((d) => ({ value: d.name, text: d.name, sub: d.gloss }))),
      segmented("Variant", "variant", DATA.variants.map((v) => ({ value: v, text: v, title: DATA.variant_gloss[v] }))),
      segmented("Seed", "seed", DATA.seed_list.map((seed) => ({ value: seed, text: String(seed) }))),
      segmented("Offset", "offset", DATA.offsets.map((offset) => ({ value: offset, text: String(offset) }))),
      segmented("Colour by", "colour", MEASUREMENTS.map((m) => ({ value: m.key, text: m.name, title: m.gloss }))));
    $("#controls").append(groups, row);
  }

  function syncControls() {
    document.querySelectorAll(".tile").forEach((tile) => tile.setAttribute("aria-pressed", String(tile.dataset.contrast === state.contrast)));
    document.querySelectorAll("[data-key]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.value === String(state[button.dataset.key]))));
  }

  function contextText() {
    const d = DATA.directions.find((one) => one.name === state.direction);
    return [h("b", { text: `Seed ${state.seed}, ${state.contrast}, ${state.variant}, ${state.direction}, offset ${state.offset}` }), ` (${d.gloss}). `];
  }
  function missingText() {
    return `The grid ${gridName(state)} is not in results/seed${state.seed}/grids.json: it has not been run for this seed.`;
  }
  const measurement = (key) => MEASUREMENTS.find((m) => m.key === key);
  function measured(g, key) {  // whether a grid has numbers for a measurement, and if not, the one line that says why
    if (!g.reported) return { ok: false, why: g.kept_text, line: g.blank_line, short: `Not reported: ${g.kept_text}.` };
    if (key === "m1" && !g.m1.reported) return { ok: false, why: `M1 is not reported for ${g.contrast}`, line: `M1 is not reported for ${g.contrast}: ${g.m1.not_reported_because}.` };
    return { ok: true };
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the patching picture: a. the original run, b. the counterfactual run, c. the intervened run under the lattice
  // ------------------------------------------------------------------------------------------------------------------

  const GUT = 66, PAD = 8, ROW = 22, LINE = 13, MAX_CW = 68, MIN_CW = 29;

  function widestWord(sequences) { return Math.max(...sequences.flat().map((token) => textWidth(token, tokenFont(token)))); }
  function tokenGeometry(sequences, columns, available, gutter) {  // column width, and whether the words must stand upright
    const cw = clamp(Math.floor((available - gutter - PAD) / columns), MIN_CW, MAX_CW);
    const widest = widestWord(sequences), upright = widest + 8 > cw - 2;
    return { cw, upright, tokH: upright ? Math.ceil(widest) + 12 : 22 };
  }
  function drawTokens(svg, tokens, kind, x0, y, geo, bold) {
    tokens.forEach((token, p) => {
      const cx = x0(p) + geo.cw / 2, cy = y + geo.tokH / 2;
      svg.append(s("rect", { class: "tok " + kind, x: x0(p) + 1, y, width: geo.cw - 2, height: geo.tokH, rx: 3 }));
      // a counterfactual token carries a bar in the colour of a cell at 1, the counterfactual's value
      if (kind === "c") svg.append(s("rect", { class: "cfbar", x: x0(p) + 3, y: y + geo.tokH - 3, width: geo.cw - 6, height: 2.5, rx: 1.25 }));
      svg.append(s("text", { class: "tokt" + (token.startsWith("<") ? " special" : "") + (bold(p) ? " key" : ""), x: cx, y: cy, "text-anchor": "middle",
                             "dominant-baseline": "central", transform: geo.upright ? `rotate(-90 ${cx} ${cy})` : null, text: token }));
    });
  }
  function hatchPath(x, y, w, hgt) {  // diagonal lines inside a rectangle: a cell without a number
    let d = "";
    for (let k = 6 - hgt; k < w; k += 6) {
      const xa = Math.max(k, 0), xb = Math.min(k + hgt, w);
      d += `M${x + xa},${y + (xa - k)} L${x + xb},${y + (xb - k)} `;
    }
    return d;
  }

  // Where the three grids go: beside the picture when the words still fit level in the room that leaves, else under it.
  function layoutStage(g) {
    const stage = $("#stage");
    if (!g) { stage.className = "stage stacked"; return; }
    const tokens = [g.pair0.original.tokens, g.pair0.counterfactual.tokens], columns = Math.max(tokens[0].length, tokens[1].length);
    const wordWidth = (p) => Math.max(...tokens.map((run) => textWidth(run[p], "700 10.5px " + SANS)));
    const cellWidth = Math.ceil(textWidth("0.00", "600 11.5px " + SANS) + textWidth("±0.00", "9.5px " + SANS)) + 7;  // mean and standard deviation on one line
    const gridWidth = 26 + 80 + g.positions.reduce((sum, p) => sum + Math.max(cellWidth, Math.ceil(wordWidth(p)) + 6) + 2, 0);
    const need = 26 + GUT + PAD + columns * Math.max(44, Math.ceil(widestWord(tokens)) + 10);
    const side = stage.clientWidth - 10 - gridWidth >= need;
    stage.className = "stage " + (side ? "side" : "stacked");
  }

  function renderPicture(g) {
    const host = $("#picture"), keys = $("#picture-keys"), note = $("#picture-note"), title = $("#picture-title");
    const hadFocus = host.contains(document.activeElement);
    host.replaceChildren(); keys.replaceChildren(); note.replaceChildren();
    if (!g) { title.textContent = "The patch"; host.append(h("p", { class: "note", text: missingText() })); return; }
    const L = g.layout, P = g.pair0, o = P.original.tokens, c = P.counterfactual.tokens;
    const si = SITES.indexOf(state.site), pos = state.position, ci = g.positions.indexOf(pos), role = roleOf(g, pos);
    const colour = measurement(state.colour), has = measured(g, colour.key);
    title.textContent = `The patch: ${state.site}, position ${pos}` + (role ? ` (${role})` : "") + `, copied from the ${g.counterfactual} into the ${g.original}`;
    put(keys, h("li", null, h("span", { class: "sw orig" }), `original run (${g.original})`),
              h("li", null, h("span", { class: "sw cf" }), `counterfactual run (${g.counterfactual})`),
              h("li", null, h("span", { class: "sw noun" }), "the relative clause's noun: M2 is read right after it"),
              h("li", null, h("span", { class: "sw dashed" }), P.kept ? "the word the unpatched run predicts next" : "the next word of the correct translation"),
              h("li", null, h("span", { class: "sw sel" }), "the selected cell"),
              h("li", { text: `variant ${state.variant}: ${DATA.variant_gloss[state.variant]}` }));

    const columns = Math.max(o.length, c.length);
    const geo = tokenGeometry([o, c], columns, Math.max(300, host.clientWidth), GUT), cw = geo.cw, tokH = geo.tokH;
    const W = GUT + columns * cw + PAD, x0 = (p) => GUT + p * cw, xc = (p) => x0(p) + cw / 2;
    const svg = s("svg", { class: "fig", role: "group", "aria-label":
      `Three panels. a: the original run, the ${g.original}, token by token, with the positions where M1, M0 and M2 are read. b: the counterfactual run, the ${g.counterfactual}, ` +
      `at its own positions. c: the original run under a lattice of the cells that can be patched, each with the mean of ${colour.name} after a patch of that cell; ` +
      `the selected cell is ${state.site}, position ${pos}.` });
    const label = (x, y, str, cls, anchor) => svg.appendChild(s("text", { x, y, class: cls, "text-anchor": anchor || null, text: str }));
    const bold = (p) => p === L.swap || p === L.verb;

    function bracket(from, to, y, name) {
      svg.append(s("path", { class: "rule", d: `M${x0(from) + 3},${y + 13} v-5 H${x0(to + 1) - 3} v5` }));
      const width = textWidth(name, smallFont("")), room = x0(to + 1) - x0(from) - 8;
      label((x0(from) + x0(to + 1)) / 2, y + 5, width <= room ? name : name.split(" (")[0].replace(" side", ""), "dim small", "middle");
    }
    function sides(tokens, n, y) {  // the two sides of the input, named over their tokens
      bracket(1, n, y, "head-initial side");
      bracket(n + 2, tokens.length - 1, y, "head-final side (the translation)");
    }
    // The swapped word and the shared verb over their columns, and the noun over its own. Over the lattice the patch's arrow runs down the
    // left edge of the selected column: a label of that column starts to the right of it.
    function roleLabels(y, noun, selected) {
      const room = x0(L.swap) + 6 + textWidth("swapped word", smallFont("")) <= x0(L.verb) - 4;
      const nodes = [selected === L.swap && room ? label(x0(L.swap) + 6, y + 9, "swapped word", "small halo", "start") : label(x0(L.swap + 1) - 3, y + 9, "swapped word", "small halo", "end"),
                     label(x0(L.verb) + (selected === L.verb ? 6 : 3), y + 9, "shared verb", "small halo", "start")];
      if (!missing(noun)) label(xc(noun), y + 9, "noun", "small", "middle");
      return nodes;
    }
    function positionsRow(tokens, y) {
      label(GUT - 6, y + 10, "position", "dim small", "end");
      tokens.forEach((token, p) => label(xc(p), y + 10, String(p), "dim small", "middle"));
      return y + 13;
    }
    // A measurement is read at position p for the token at p + 1: an arrow under the two and, in panels a and b, a dashed outline
    // on the token the run predicts. The noun after which M2 is read gets a solid outline.
    function mark(p, yTokens, yArc, quiet, predicted, noun) {
      const a = xc(p) + 3, b = xc(p + 1) - 3;
      if (noun) svg.append(s("rect", { class: "nounbox", x: x0(p) + 1, y: yTokens, width: cw - 2, height: tokH, rx: 3 }));
      if (predicted) svg.append(s("rect", { class: "predicted", x: x0(p + 1) + 1.5, y: yTokens + 0.5, width: cw - 3, height: tokH - 1, rx: 3 }));
      svg.append(s("path", { class: "arc" + (quiet ? " quiet" : ""), d: `M${a},${yArc} v7 H${b} V${yArc + 5}` }));
      svg.append(s("path", { class: "head" + (quiet ? " quiet" : ""), d: `M${b},${yArc} l-3.5,6 h7 z` }));
      return { x: (a + b) / 2, y: yArc + 7 };
    }
    // The labels of a run's marks: short lines under each arrow. A label sits beside its arrow's foot (starting there, ending there, or
    // centred) or lower, joined by a line. The placement is the one with the fewest lowered rows in which no label meets another and no
    // joining line crosses a label; where none exists (a very narrow window) the labels are stacked under each other.
    function placeLabels(items, taken) {
      const gap = (a, b, dx, dy) => a.left < b.right + dx && b.left < a.right + dx && a.top < b.bottom + dy && b.top < a.bottom + dy;
      for (const item of items) {
        // No line is wider than the figure, and a line of remarks (wrap) is no wider than the lines of numbers, so that it never moves the label.
        const numbers = Math.max(240, ...item.lines.filter((line) => !line.wrap).map((line) => textWidth(line.text, smallFont(line.cls))));
        item.lines = item.lines.flatMap((line) => wrapText(line.text, smallFont(line.cls), Math.min(W - 8, line.wrap ? numbers : W - 8)).map((part) => ({ text: part, cls: line.cls })));
        item.width = Math.max(...item.lines.map((line) => textWidth(line.text, smallFont(line.cls))));
        item.height = item.lines.length * LINE;
      }
      const boxAt = (item, k, top) => {
        const left = clamp([item.foot.x - 8, item.foot.x + 8 - item.width, item.foot.x - item.width / 2][k], 2, Math.max(2, W - item.width - 2));
        return { left, right: left + item.width, top, bottom: top + item.height };
      };
      // Each label takes the first free row in turn, so the turn matters: every order of the labels is tried.
      const orders = (rest) => (rest.length < 2 ? [rest] : rest.flatMap((one, n) => orders(rest.filter((_, m) => m !== n)).map((tail) => [one, ...tail])));
      let best = null;
      for (const order of orders(items.map((_, i) => i))) for (let combo = 0; combo < Math.pow(3, items.length); combo++) {
        const placed = [...taken], out = new Array(items.length);
        let cost = 0, ok = true;
        order.forEach((i) => {
          if (!ok) return;
          const item = items[i], k = Math.floor(combo / Math.pow(3, i)) % 3, foot = item.foot;
          let found = null;
          for (let row = 0; row < 9 && !found; row++) {
            const top = foot.y + 3 + row * LINE, box = boxAt(item, k, top), lead = { left: foot.x - 1, right: foot.x + 1, top: foot.y, bottom: top };
            if (box.left > foot.x - 4 || box.right < foot.x + 4) break;  // the label must stay under its own arrow
            if (placed.some((other) => gap(box, other, 8, 1)) || (row > 0 && placed.some((other) => gap(lead, other, 3, 0)))) continue;
            found = { box, row, lead };
          }
          if (!found) { ok = false; return; }
          placed.push(found.box);
          if (found.row > 0) placed.push(found.lead);
          out[i] = found;
          cost += found.row * 10 + k;
        });
        if (ok && (best === null || cost < best.cost)) best = { out, cost };
      }
      if (best === null) {  // stacked: each label under the one before it, each joined to its arrow
        let top = Math.max(...items.map((item) => item.foot.y)) + 3;
        best = { out: items.map((item) => { const box = boxAt(item, 0, top); top = box.bottom + 2; return { box, row: 1, lead: null, bent: true }; }) };
      }
      let bottom = 0;
      best.out.forEach((one, i) => {
        const item = items[i], foot = item.foot;
        if (one.bent) {
          const x = clamp(foot.x, one.box.left, one.box.right), mid = one.box.top + 6;
          if (x !== foot.x) svg.append(s("path", { class: "leader", d: `M${foot.x},${foot.y} V${mid} H${x < foot.x ? one.box.right + 3 : one.box.left - 3}` }));
          else if (one.box.top > foot.y + 4) svg.append(s("path", { class: "leader", d: `M${foot.x},${foot.y} V${one.box.top}` }));
        } else if (one.row > 0) svg.append(s("path", { class: "leader", d: `M${foot.x},${foot.y} V${one.box.top}` }));
        item.lines.forEach((line, n) => label(one.box.left, one.box.top + n * LINE + 10, line.text, (line.cls || "small") + " halo"));
        bottom = Math.max(bottom, one.box.bottom);
      });
      return bottom;
    }

    // What a run reads at its three marked positions (M2 comes first: it is the primary measurement).
    function runMarks(tokens, reads, yTokens, yArc, lines, dashed, taken) {
      const items = [];
      for (const key of ["m2", "m1", "m0"]) {
        if (missing(reads[key])) continue;
        const p = reads[key], noun = key === "m2", nounNext = key === "m0" && reads.m2 === p + 1;
        const foot = mark(p, yTokens, yArc, key === "m0", dashed && key !== "m1" && !nounNext, noun);  // M1's next word is given, not predicted
        items.push({ foot, lines: lines(key, p, tokens) });
      }
      return Math.max(yArc + 10, placeLabels(items, taken || []));
    }
    // In a kept pair the model writes both translations, so the next word is what the unpatched run predicts. Pair 0 is not always kept.
    const readLines = (key, p, tokens) => ({
      m2: [{ text: `M2 · read at position ${p}, right after the noun ${tokens[p]}`, cls: "strong small" },
           { text: P.kept ? `this run predicts ${tokens[p + 1]} next` : `the correct next word is ${tokens[p + 1]}`, cls: "small" }],
      m1: [{ text: `M1 · read at position ${p}`, cls: "strong small" }, { text: `next word: ${tokens[p + 1]}`, cls: "small" }],
      m0: [{ text: `M0 (control) · read at position ${p}, ${P.kept ? "predicts" : "correct next word"} ${tokens[p + 1]}`, cls: "dim small" }],
    }[key]);

    // a. the original run
    let y = 0;
    label(0, y + 11, `a. Original run: the ${g.original}`, "title");
    y += 19;
    sides(o, L.n_original, y);
    y += 15;
    roleLabels(y, L.read);
    y += 12;
    const yTokensA = y;
    drawTokens(svg, o, "o", x0, y, geo, bold);
    y = positionsRow(o, y + tokH + 1);
    const readsO = { m2: L.read, m1: g.m1.reported ? L.read_m1 : null, m0: L.read_m0 };
    y = runMarks(o, readsO, yTokensA, y, readLines, true) + 7;

    // b. the counterfactual run, at its own positions, with the cell that is copied
    label(0, y + 11, `b. Counterfactual run: the ${g.counterfactual}, at its own positions`, "title");
    y += 19;
    sides(c, L.n_counterfactual, y);
    y += 15;
    const ySource = y;
    // the residual stream of the counterfactual at the selected site: its name at the left, a line to the cell that is copied
    label(GUT - 4, y + 12, state.site, "small strong", "end");
    svg.append(s("path", { class: "rule", d: `M${GUT - 2},${y + 8.5} H${x0(pos) + 1}` }));
    svg.append(s("rect", { class: "srcbox", x: x0(pos) + 2, y: y + 1, width: cw - 4, height: 15, rx: 2 }));
    const wideTab = cw >= 52;  // room for the arrow's dot beside the word
    label(xc(pos) + (wideTab ? 3 : 0), y + 12, cw >= 40 ? "copied" : "", "srct" + (wideTab ? "" : " narrow"), "middle");
    if (L.read_counterfactual !== pos) label(xc(L.read_counterfactual), y + 12, "noun", "small", "middle");
    y += 18;
    const yTokensB = y;
    drawTokens(svg, c, "c", x0, y, geo, bold);
    y = positionsRow(c, y + tokH + 1);
    const readsC = { m2: L.read_counterfactual, m1: g.m1.reported ? L.read_m1 : null, m0: L.read_m0_counterfactual };
    const arrowColumn = [{ left: x0(pos) - 3, right: x0(pos) + 3, top: 0, bottom: 1e6 }];  // the patch's arrow runs down here: no label of panel b on it
    y = runMarks(c, readsC, yTokensB, y, readLines, true, arrowColumn) + 7;

    // c. the intervened run: the original's tokens under the lattice; every cell shows the mean after a patch of that cell
    const titleC = `c. Intervened run: the ${g.original} with one cell copied from b. Each cell: mean of ${colour.name} after a patch of that cell alone`;
    const titleNode = label(0, y + 11, titleC, "title");
    y += 17;
    const over = [titleNode, ...roleLabels(y, null, pos)];  // drawn again over the arrow: their halo opens the line where they meet
    y += 12;
    const yLattice = y, rowY = (site) => yLattice + (SITES.length - 1 - site) * ROW;
    // The number of a cell: one size for the lattice, smaller where the columns are narrow, and smaller still for a cell whose number has
    // more decimals or whose verdict mark would touch it. A mark that has no room is left out, and the note under the picture says so.
    const numberFont = (size) => `600 ${size}px ` + SANS, SIZES = [11.5, 9.5, 8.5], MARK = 8.5;
    const roomFor = (text, size, withMark) => textWidth(text, numberFont(size)) <= cw - 8 && (!withMark || (cw - 2 - textWidth(text, numberFont(size))) / 2 >= MARK);
    const baseSize = SIZES.find((size) => roomFor(MINUS + "0.00", size, false) && roomFor("0.00", size, true)) || SIZES[2];
    let marksLeftOut = false;
    function cellText(text, mark) {
      const sizes = SIZES.filter((size) => size <= baseSize);
      const fits = (size, withMark) => roomFor(text.replace(/[1-9]/g, "0"), size, withMark);  // by the widest digits: numbers of one length are set alike
      const marked = mark ? sizes.find((size) => fits(size, true)) : undefined;
      if (mark && !marked) marksLeftOut = true;
      const size = marked || sizes.find((size) => fits(size, false)) || SIZES[2];
      return { size, mark: marked ? mark : null, width: textWidth(text, numberFont(size)), cls: size === 11.5 ? "" : size === 9.5 ? " tight" : " tiny" };
    }
    const lattice = s("g", { class: "latgroup", tabindex: "0", role: "group",
                             "aria-label": `Lattice of the cells that can be patched, coloured by ${colour.name}. The arrow keys move the selected cell; it is ${state.site}, position ${pos}.` });
    lattice.addEventListener("keydown", moveSelection);
    for (let site = SITES.length - 1; site >= 0; site--) {
      label(GUT - 4, rowY(site) + 15, SITES[site], site === si ? "small strong" : "dim small", "end");
      g.positions.forEach((p, k) => {
        const x = x0(p) + 1, yy = rowY(site) + 1, mean = has.ok ? g[colour.key].mean[site][k] : null;
        const cell = s("rect", { class: "lat" + (missing(mean) ? " blank" : ""), x, y: yy, width: cw - 2, height: ROW - 2, rx: 2, "data-site": SITES[site], "data-position": p });
        if (missing(mean)) {
          cell.setAttribute("class", "lat blank hatchbg");
          lattice.append(cell, s("path", { class: "hatchline", d: hatchPath(x, yy, cw - 2, ROW - 2), "pointer-events": "none" }));
        } else {
          const rgb = heat(mean), text = fm(mean);
          cell.setAttribute("fill", rgbText(rgb));
          lattice.append(cell);
          const set = cellText(text, g[colour.key].verdict ? verdictMark(g[colour.key].verdict[site][k]) : null);
          lattice.append(s("text", { class: "latt" + set.cls, x: xc(p), y: yy + (ROW - 2) / 2, "text-anchor": "middle", "dominant-baseline": "central", style: `fill: ${inkOn(rgb)}`, text }));
          if (set.mark) lattice.append(s("text", { class: "latv", x: x0(p) + cw - 3, y: yy + 7.5, "text-anchor": "end", style: `fill: ${inkOn(rgb)}`, text: set.mark }));
        }
        cell.addEventListener("click", () => { select(SITES[site], p); });
        hover(cell, () => cellInfo(g, site, k));
      });
    }
    // the selected cell: a ring in the ink and, inside it, one in the surface's colour, so that it shows on a cell of any value
    if (ci >= 0) lattice.append(s("rect", { class: "selring", x: x0(pos) + 2.5, y: rowY(si) + 2.5, width: cw - 5, height: ROW - 5, rx: 1.5 }),
                                s("rect", { class: "selbox", x: x0(pos), y: rowY(si), width: cw, height: ROW, rx: 3 }));
    svg.append(lattice);
    const roomX = x0(L.verb + 1) + 12, room = W - roomX - 4;
    if (!has.ok) {
      wrapText(has.line, "600 12px " + SANS, Math.max(120, room)).forEach((line, i) => label(roomX, yLattice + 16 + i * 15, line, "blanktext"));
    } else if (room >= 170) {  // beside the lattice: what the number is, which cells are fixed by construction, the marks; whole sentences, as many as fit
      const formula = { m2: `logit(${P.swapped_verb}) \u2212 logit(${P.shared_verb}) in pair 0, read right after the noun`,
                        m1: "log P(verb) \u2212 log P(Det, Adj, N) of the word after the shared verb",
                        m0: `logit(${P.noun}) \u2212 logit(${P.adjective}) in pair 0, the control` }[colour.key];
      const sentences = [`${colour.name} = ${formula}, scaled so that 0 = the original's value and 1 = the counterfactual's; a cell shows its mean over the kept pairs.`,
        colour.key === "m1" ? "By construction it is 0 left of the swapped word (the two runs are the same there) and, after Layer 3, 1 at the shared verb and 0 elsewhere."
                            : "By construction it is 0 left of the swapped word (the two runs are the same there) and in the Layer 3 row.",
        colour.key === "m0" ? null : `\u25C6 carries (at least ${DATA.carries}), \u25C7 partial (at least ${DATA.partial}).`,
        "Click a cell or use the arrow keys."].filter(Boolean);
      const most = Math.floor((SITES.length * ROW - 2) / LINE);
      let lines = [];
      for (let count = sentences.length; count > 0; count--) {
        lines = wrapText(sentences.slice(0, count).join(" "), smallFont(""), Math.min(room, 430));
        if (lines.length <= most) break;
      }
      lines.slice(0, most).forEach((line, i) => label(roomX, yLattice + 11 + i * LINE, line, "dim small"));
    }
    y = yLattice + SITES.length * ROW + 2;
    const yTokensC = y;
    drawTokens(svg, o, "o", x0, y, geo, bold);
    y = positionsRow(o, y + tokH + 1);
    const reported = g.reported && ci >= 0;
    const after = (key, verdict) => {  // mean ± std and the verdict
      if (!reported) return "not reported";
      return pm(g[key].mean[si][ci], g[key].std[si][ci]) + (verdict ? ` · ${verdictWords(g[key].verdict[si][ci])}` : "");
    };
    const nearLine = (key) => {  // its own line, so that the label stays as narrow as its arrow's room: the mean is on a cut-off
      const near = reported ? nearNote(g, key, si, ci) : null;
      return near ? [{ text: `${near}: not a firm verdict`, cls: "small", wrap: true }] : [];
    };
    const patchedLines = (key, p) => {
      if (key === "m2") {
        const lines = [{ text: `M2 after the patch: ${after("m2", true)}`, cls: "strong small" }, ...nearLine("m2")];
        if (reported) {
          const rates = ROLES.map((name, r) => g.roles.after[r][si][ci]);
          lines.push({ text: `on top at position ${p}: ${P.gold_original} ${pct(rates[0])}, ${P.gold_counterfactual} ${pct(rates[1])}, another word ${pct(rates[2])}`, cls: "small" });
          if (cautioned(g, si, ci)) lines.push({ text: CAUTION, cls: "small", wrap: true });
        }
        return lines;
      }
      if (key === "m1") return [{ text: `M1 after the patch: ${after("m1", true)}`, cls: "strong small" }, ...nearLine("m1")];
      return [{ text: `M0 after the patch: ${after("m0", false)}`, cls: "dim small" }];
    };
    y = runMarks(o, readsO, yTokensC, y, patchedLines, false) + 4;

    // the patch itself: out of the copied cell of b, down between two columns, into the same cell of c
    const gx = x0(pos), ys = ySource + 8.5, yt = rowY(si) + ROW / 2;
    if (wideTab) svg.append(s("circle", { class: "dot", cx: gx + 6, cy: ys, r: 2.5 }));
    svg.append(s("path", { class: "arrow", d: `M${gx + (wideTab ? 6 : 2)},${ys} H${gx} V${yt} H${gx + 2}` }));
    const numberWidth = has.ok && ci >= 0 ? cellText(fm(g[colour.key].mean[si][ci]), null).width : 0;
    if ((cw - numberWidth) / 2 >= 11) {  // the head only where the cell has room for it beside its number; ringed, so that it shows on any cell
      svg.append(s("path", { class: "head onfill", d: `M${gx + 8},${yt} l-6.5,-4 v8 z` }));
    }
    svg.append(...over);  // the title of panel c and the labels over the lattice again, over the arrow

    fill(svg, { width: W, height: y, viewBox: `0 0 ${W} ${y}` }, []);
    host.append(svg);
    if (host.scrollWidth > host.clientWidth + 2) {  // a long pair in a narrow window: bring the selected cell into view
      host.scrollLeft = clamp(x0(pos) - host.clientWidth / 2, 0, host.scrollWidth);
    }
    if (hadFocus) lattice.focus({ preventScroll: true });

    const apart = L.read - L.read_counterfactual;
    const [adjectiveAt, verbAt] = g.original === "adjective sentence" ? [L.read, L.read_counterfactual] : [L.read_counterfactual, L.read];
    note.append(`M2 is read at position ${adjectiveAt} of the adjective sentence and at position ${verbAt} of the verb sentence: in each, right after the noun `, code(P.noun),
                ", where the relative clause's verb comes next. The verb sentence is read one head-final word earlier" +
                (apart === 0 ? "; the two position numbers are equal here because the verb sentence's head-initial side is one word longer." :
                 Math.abs(apart) === 2 ? "; the position numbers differ by two here because the adjective sentence's head-initial side is one word longer." : ".") +
                (P.kept ? " The words are those of pair 0; every number is over the kept pairs." :
                  " The words are those of pair 0, which the model does not translate in both sentences: it is not one of the kept pairs, and the dashed words are the correct next words, not predictions. Every number is over the kept pairs.") +
                (marksLeftOut ? " Where a column is too narrow, the mark of a verdict (\u25C6 carries, \u25C7 partial) is left out of a cell; the grids below have every mark." : "") +
                (state.offset ? ` At offset ${state.offset} every position the model sees is ${state.offset} higher; the picture numbers positions from 0.` : ""));
  }

  // What each measurement reads, for the selected cell: the unpatched runs, and the patched run. Directly under panel c.
  function rateBar(rates) {
    const bar = h("span", { class: "ratebar", role: "img", "aria-label": ROLES.map((name, r) => `${ROLE_TEXT[name]} ${pct(rates[r])}`).join(", ") });
    ROLES.forEach((name, r) => { if (rates[r] > 0) bar.append(h("span", { class: "sw role-" + name, style: `flex: ${rates[r]} 0 0; width: auto; border-radius: 0` })); });
    return bar;
  }
  function renderReads(g) {
    const host = $("#reads");
    host.replaceChildren();
    if (!g) return;
    const L = g.layout, P = g.pair0, si = SITES.indexOf(state.site), ci = g.positions.indexOf(state.position), role = roleOf(g, state.position);
    const cell = `${state.site}, position ${state.position}` + (role ? ` (${role})` : "");
    const near = (key) => { const text = g.reported && nearNote(g, key, si, ci); return text ? h("p", { class: "near", text: `This mean is ${text} (standard error ${plain(standardError(g, key, si, ci), 3)}).` }) : null; };
    const value = (key, verdict) => h("p", null, h("span", { class: "value", text: pm(g[key].mean[si][ci], g[key].std[si][ci]) }),
                                      verdict ? h("span", { class: "verdict", text: verdictWords(g[key].verdict[si][ci]) }) : "no verdict: a control");

    // Pair 0 lends its words. What a run predicts can be said of pair 0 only when it is a kept pair; the means are over the kept pairs.
    const correct = [`The correct next word there is `, code(P.gold_original), `; in the counterfactual, at its position ${L.read_counterfactual}, it is `, code(P.gold_counterfactual), "."];
    const unpatched = !g.reported ? correct :
      P.kept ? [`Unpatched, the original predicts `, code(P.gold_original), ` there (mean LD over the kept pairs ${sg(g.m2.ld_original.mean, 1)}); the counterfactual, at its position ${L.read_counterfactual}, predicts `,
                code(P.gold_counterfactual), ` (mean LD ${sg(g.m2.ld_counterfactual.mean, 1)}).`] :
               [...correct, ` Pair 0 is not a kept pair, so these are not what the model predicts for it. Over the kept pairs, where each run predicts its own correct word, the mean LD is ${sg(g.m2.ld_original.mean, 1)} ` +
                            `in the original and ${sg(g.m2.ld_counterfactual.mean, 1)} in the counterfactual.`];
    const m2 = h("div", { class: "read" }, h("h4", { text: `M2 · read at position ${L.read} of the original, right after ${P.noun}` }),
      h("p", { class: "where" }, code(`logit(${P.swapped_verb}) − logit(${P.shared_verb})`), " in pair 0, a logit difference (LD). ", unpatched));
    if (!g.reported) m2.append(h("p", { class: "after", text: g.blank_line }));
    else {
      const rates = ROLES.map((name, r) => g.roles.after[r][si][ci]), words = [P.gold_original, P.gold_counterfactual, null], named = otherWords(g, si, ci);
      m2.append(h("div", { class: "after" }, h("p", { class: "where", text: `After the patch of ${cell}:` }), value("m2", true), near("m2"),
        h("p", { text: `Raw difference (original's word − counterfactual's word): ${sg(g.raw.before.mean, 1)} before, ${sg(g.raw.after.mean[si][ci], 1)} after.` }),
        h("p", { text: "Top prediction, share of the kept pairs:" }), rateBar(rates),
        h("ul", { class: "rates" }, ROLES.map((name, r) => h("li", null, h("span", { class: "sw role-" + name }), `${ROLE_TEXT[name]}${words[r] ? ` (${words[r]})` : ""} `, h("b", { text: pct(rates[r]) })))),
        named.length ? h("p", { text: `The other words: ${named.join("; ")}.` }) : null,
        cautioned(g, si, ci) ? h("p", { class: "near", text: `Caution, ${CAUTION}. The swapped verb is not in the original, so this patch has to bring its identity as well as the clause decision.` }) : null));
    }
    host.append(m2);

    const m1 = h("div", { class: "read" }, h("h4", { text: `M1 · read at position ${L.read_m1}, the shared verb` }));
    if (!g.m1.reported) m1.append(h("p", { class: "where", text: `Not reported for ${g.contrast}: ${g.m1.not_reported_because}.` }));
    else {
      m1.append(h("p", { class: "where" }, code("log P(verb) − log P(Det, Adj, N)"), " of the next head-initial word. ",
        g.reported ? [`Unpatched mean: ${sg(g.m1.d_original.mean, 1)} in the original (next word `, code(P.original.tokens[L.verb + 1]),
                      `), ${sg(g.m1.d_counterfactual.mean, 1)} in the counterfactual (next word `, code(P.counterfactual.tokens[L.verb + 1]), ")."] :
                     [`The next word is `, code(P.original.tokens[L.verb + 1]), ` in the original and `, code(P.counterfactual.tokens[L.verb + 1]), " in the counterfactual."]));
      m1.append(g.reported ? h("div", { class: "after" }, h("p", { class: "where", text: `After the patch of ${cell}:` }), value("m1", true), near("m1")) : h("p", { class: "after", text: g.blank_line }));
    }
    host.append(m1);

    const m0 = h("div", { class: "read" }, h("h4", { text: `M0, the control · read at position ${L.read_m0} of the original` }),
      h("p", { class: "where" }, code(`logit(${P.noun}) − logit(${P.adjective})`), " in pair 0, at the first head-final word on which the two translations differ. " +
        (g.reported ? `Unpatched mean: ${sg(g.m0.ld_original.mean, 1)} in the original, ${sg(g.m0.ld_counterfactual.mean, 1)} in the counterfactual (at its position ${L.read_m0_counterfactual}).` :
                      `The counterfactual is read at its position ${L.read_m0_counterfactual}.`)),
      g.reported ? h("div", { class: "after" }, h("p", { class: "where", text: `After the patch of ${cell}:` }), value("m0", false)) : h("p", { class: "after", text: g.blank_line }));
    host.append(m0);
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the three grids: M2, M1 and M0, every cell with mean and standard deviation
  // ------------------------------------------------------------------------------------------------------------------

  // One measurement of a grid, every cell. In the explorer the outlined cell is the selected one, a click selects a cell and the arrow keys
  // move the selection. Elsewhere (the picture of a finding) the caller gives the outlined cell and what a click does.
  function heatTable(g, key, outlined, pick) {
    const m = measurement(key), has = measured(g, key), sel = outlined || state, own = !outlined;
    const table = h("table", { class: "heat", tabindex: own ? "0" : null, "data-grid": own ? key : null,
                               "aria-label": `${m.name}: mean and standard deviation per site and patched position.` + (own ? " The arrow keys move the selected cell." : "") });
    if (own) table.addEventListener("keydown", moveSelection);
    const head = h("tr", null, h("th"));
    for (const p of g.positions) head.append(h("th", { scope: "col", text: p === g.layout.swap ? "swapped word" : p === g.layout.verb ? "shared verb" : "" }));
    table.append(h("thead", null, head));
    const body = h("tbody");
    for (let si = SITES.length - 1; si >= 0; si--) {  // Layer 3 at the top
      const row = h("tr", null, h("th", { scope: "row", text: SITES[si] }));
      g.positions.forEach((p, ci) => {
        const cell = h("td", { class: "cell", "data-site": SITES[si], "data-position": p });
        if (!has.ok) cell.classList.add("blank");
        else {
          const mean = g[key].mean[si][ci], verdict = g[key].verdict ? verdictMark(g[key].verdict[si][ci]) : null;
          paint(cell, mean);
          put(cell, h("span", { class: "m", text: fm(mean) }), h("span", { class: "sd", text: "±" + f2(g[key].std[si][ci]) }), verdict ? h("span", { class: "v", "aria-hidden": "true", text: verdict }) : null);
        }
        if (SITES[si] === sel.site && p === sel.position) cell.classList.add("sel");
        cell.addEventListener("click", () => (pick || select)(SITES[si], p));
        hover(cell, () => cellInfo(g, si, ci, !own));
        row.append(cell);
      });
      body.append(row);
    }
    table.append(body);
    const P = g.pair0, key2 = (p) => (p === g.layout.swap || p === g.layout.verb ? "key" : null);
    table.append(h("tfoot", null,
      h("tr", null, h("th", { scope: "row", text: "position" }), g.positions.map((p) => h("td", { class: key2(p), text: String(p) }))),
      h("tr", null, h("th", { scope: "row", text: "original" }), g.positions.map((p) => h("td", { class: key2(p), text: P.original.tokens[p] }))),
      h("tr", { class: "cfrow" }, h("th", { scope: "row", text: "counterfactual" }), g.positions.map((p) => h("td", { class: key2(p), text: P.counterfactual.tokens[p] })))));
    return h("div", { class: "gridpanel" }, h("h4", null, m.name, h("small", { text: m.gloss })), has.ok ? null : h("p", { class: "notice", text: has.short || has.line }), h("div", { class: "scroll" }, table));
  }

  function scaleBar() {  // the colour scale with its marks: 0, the two cut-offs, 1
    const W = 230, H = 34, x0 = 8, w = W - 16, svg = s("svg", { class: "fig", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `Colour scale from 0, the original's value, to 1, the counterfactual's value, with the cut-offs ${DATA.partial} (partial) and ${DATA.carries} (carries)` });
    const steps = 46;
    for (let i = 0; i < steps; i++) svg.append(s("rect", { x: x0 + (i * w) / steps, y: 2, width: w / steps + 0.6, height: 11, fill: rgbText(heat((i + 0.5) / steps)) }));
    svg.append(s("rect", { x: x0, y: 2, width: w, height: 11, fill: "none", class: "rule" }));
    for (const [value, text] of [[0, "0"], [DATA.partial, `${DATA.partial} partial`], [DATA.carries, `${DATA.carries} carries`], [1, "1"]]) {
      const x = x0 + value * w;
      svg.append(s("path", { class: "arc", d: `M${x},13 v5` }), s("text", { x, y: 29, class: "dim small", "text-anchor": value === 0 ? "start" : value === 1 ? "end" : "middle", text }));
    }
    return svg;
  }

  function renderGrids(g) {
    const host = $("#grids"), kept = $("#kept"), legend = $("#legend");
    const focused = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.grid : null;
    host.replaceChildren(); kept.replaceChildren(); legend.replaceChildren();
    if (!g) { host.append(h("p", { class: "note", text: missingText() })); return; }
    put(kept, h("b", { text: g.kept_text }), g.reported ? " (the kept pairs). Each cell: mean ± standard deviation over them." : `: fewer than the ${g.min_kept} a grid needs, so no cell has a number.`);
    for (const m of MEASUREMENTS) host.append(heatTable(g, m.key));
    put(legend, scaleBar(), h("p", { text: `0 = the original's value, 1 = the counterfactual's. The colour is the mean clipped to 0 to 1; the numbers are not clipped. \u25C6 carries (at least ${DATA.carries}), \u25C7 partial (at least ${DATA.partial}); M0 has no verdict. Hatched: no number.` +
      (g.direction === "verb_into_adj" ? " In verb_into_adj a mark at the shared verb says that the shared verb is no longer preferred, not that the swapped verb is written: that verb is not in the original." : "") }));
    if (focused) { const again = host.querySelector(`table[data-grid="${focused}"]`); if (again) again.focus({ preventScroll: true }); }
  }

  // ------------------------------------------------------------------------------------------------------------------
  // what this grid shows; across seeds
  // ------------------------------------------------------------------------------------------------------------------

  function renderSummary(g) {
    const host = $("#summary-body");
    $("#summary-context").replaceChildren(...contextText().flat());
    host.replaceChildren();
    if (!g) { host.append(h("p", { class: "note", text: missingText() })); return; }
    for (const sentence of DATA.seeds[state.seed].summaries[g.name]) host.append(h("p", null, prose(sentence)));
  }

  // The cells of one seed, coloured on the shared scale. A number is written as in the picture, without its leading zero: a mean below a
  // cut-off that would round to it keeps the decimals that show it (.497, not .50).
  function miniLattice(g, key) {
    const table = h("table", { class: "heat mini" }), body = h("tbody");
    for (let si = SITES.length - 1; si >= 0; si--) {
      const row = h("tr", null, h("th", { scope: "row", text: siteShort(SITES[si]) }));
      g.positions.forEach((p, ci) => {
        const mean = g[key].mean[si][ci], text = fm(mean).replace(/^(\u2212?)0\./, "$1.").replace(/^1\.00$/, "1.0");
        const cell = h("td", { class: "cell" + (text.length > 4 ? " long" : ""), text });
        paint(cell, mean);
        hover(cell, () => cellInfo(g, si, ci, true));
        row.append(cell);
      });
      body.append(row);
    }
    table.append(body, h("tfoot", null, h("tr", null, h("th"), g.positions.map((p) => h("td", { class: p === g.layout.swap || p === g.layout.verb ? "key" : null, text: String(p) })))));
    return table;
  }

  function renderAcross() {
    const host = $("#across-body"), matrix = $("#matrix-body");
    $("#across-context").replaceChildren(...contextText().flat().slice(0, 1), ` Selected seed: ${state.seed}.` +
      (state.direction === "verb_into_adj" ? " In verb_into_adj a mean near 0.5 at the shared verb says that the shared verb is no longer preferred, not that the swapped verb is written." : ""));
    host.replaceChildren(); matrix.replaceChildren();
    // The five lattices stand in one row where the window allows: the cells of a long pair are narrower.
    const grids = DATA.seed_list.map((seed) => gridOf({ ...state, seed })), count = Math.max(1, grids.length);
    const columns = Math.max(1, ...grids.map((g) => (g ? g.positions.length : 0)));
    let width = clamp(Math.floor((host.clientWidth - 26 - count * 40 - (count - 1) * 14) / (count * columns)) - 1, 16, 27);
    const rows = [], sized = (row) => { row.className = "multrow" + (width < 20 ? " tiny" : width < 24 ? " narrow" : ""); row.style.setProperty("--mini-w", width + "px"); };
    const wraps = (row) => row.children.length > 1 && row.lastElementChild.offsetTop + row.lastElementChild.offsetHeight > row.firstElementChild.offsetTop + row.firstElementChild.offsetHeight + 4;
    const fromAcross = { id: "across-body", label: "Across seeds" };
    for (const m of MEASUREMENTS.filter((one) => one.key !== "m0")) {
      host.append(h("p", { class: "multlabel" }, m.name, h("small", { text: m.gloss })));
      const row = h("div");
      sized(row); rows.push(row);
      DATA.seed_list.forEach((seed, index) => {
        const g = grids[index];
        const button = h("button", { type: "button", class: "mult", "aria-pressed": String(seed === state.seed), onclick: () => update({ seed }, true, fromAcross) },
                         h("span", { class: "mtitle" }, `Seed ${seed}`, g ? h("small", { text: `${g.n_kept} of ${g.n_pairs} kept` }) : null));
        if (!g) button.append(h("span", { class: "mblank", text: "not run" }));
        else {
          const has = measured(g, m.key);
          button.append(has.ok ? miniLattice(g, m.key) : h("span", { class: "mblank hatched", text: has.why }));
        }
        row.append(button);
      });
      host.append(row);
    }
    while (width > 16 && rows.some(wraps)) { width--; rows.forEach(sized); }  // the estimate above was too wide: narrower cells until a row holds every seed
    host.append(h("div", { class: "legend" }, scaleBar(), h("p", { text: "One colour scale for every lattice. A leading zero is left out (.52 is 0.52), and a mean just below a cut-off keeps the decimals that show it (.497). Hover a cell for every number of that cell." })));

    // the matrix: contrast by seed, the largest mean of M2 at the shared verb after layers 0 to 2
    const table = h("table", { class: "heat matrix" });
    table.append(h("thead", null, h("tr", null, h("th"), DATA.seed_list.map((seed) => h("th", { scope: "col", text: `Seed ${seed}` })))));
    const body = h("tbody");
    for (const contrast of DATA.contrast_order) {
      const row = h("tr", { class: contrast === state.contrast ? "current" : null }, h("th", { scope: "row", text: contrast }));
      for (const seed of DATA.seed_list) {
        const g = gridOf({ ...state, seed, contrast }), cell = h("td", { class: "cell" });
        const fromMatrix = { id: "matrix-body", label: "the matrix of contrast by seed" };
        const opens = (go, name) => {  // a cell that opens the explorer, by pointer and by keyboard
          fill(cell, { tabindex: "0", role: "button", "aria-label": name }, []);
          cell.addEventListener("click", go);
          cell.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); go(); } });
        };
        if (!g) { cell.classList.add("blank"); cell.append(h("span", { text: "not run" })); }
        else if (!g.reported) {
          cell.classList.add("blank");
          cell.append(h("span", { text: `${g.n_kept} of ${g.n_pairs} kept` }));
          opens(() => update({ seed, contrast }, true, fromMatrix), `${contrast}, seed ${seed}: not reported, ${g.kept_text}. Show it in the explorer.`);
          cell.style.cursor = "pointer";
        } else {
          const ci = g.positions.indexOf(g.layout.verb);
          let best = 1;
          for (const si of [1, 2, 3]) if (g.m2.mean[si][ci] > g.m2.mean[best][ci]) best = si;
          const mean = g.m2.mean[best][ci], verdict = verdictMark(g.m2.verdict[best][ci]);
          paint(cell, mean);
          put(cell, h("span", { class: "m", text: fm(mean) }), h("span", { class: "lay", text: SITES[best] }), verdict ? h("span", { class: "v", "aria-hidden": "true", text: verdict }) : null);
          opens(() => update({ seed, contrast, site: SITES[best], position: g.layout.verb }, true, fromMatrix),
                `${contrast}, seed ${seed}: largest mean of M2 at the shared verb ${fm(mean)}, ${SITES[best]}. Show it in the explorer.`);
          hover(cell, () => cellInfo(g, best, ci, true));
        }
        if (seed === state.seed && contrast === state.contrast) cell.classList.add("sel");
        row.append(cell);
      }
      body.append(row);
    }
    table.append(body);
    matrix.append(table, h("p", { class: "context", style: "margin: 6px 0 0" }, `Variant ${state.variant}, ${state.direction}, offset ${state.offset}. A hatched cell is a grid that is not reported, with its kept count. ` +
      `\u25C6 carries, \u25C7 partial.` + (state.direction === "verb_into_adj" ? " In verb_into_adj a mean near 0.5 says that the shared verb is no longer preferred, not that the swapped verb is written (see the findings)." : "")));
  }

  // ------------------------------------------------------------------------------------------------------------------
  // why M2 was redefined: the first design's reading position, with the head-final words already written
  // ------------------------------------------------------------------------------------------------------------------

  function renderRedefined(g) {
    const host = $("#redefined-picture"), note = $("#redefined-note");
    $("#redefined-context").replaceChildren(...contextText().flat());
    host.replaceChildren(); note.replaceChildren();
    if (!g) { host.append(h("p", { class: "note", text: missingText() })); return; }
    const L = g.layout, P = g.pair0, forward = g.original === "adjective sentence";
    const runs = [  // the adjective sentence first
      { name: "adjective sentence", run: forward ? P.original : P.counterfactual, n: forward ? L.n_original : L.n_counterfactual,
        rel: forward ? L.read_rel : L.read_rel_counterfactual, m2: forward ? L.read : L.read_counterfactual, kind: forward ? "o" : "c" },
      { name: "verb sentence", run: forward ? P.counterfactual : P.original, n: forward ? L.n_counterfactual : L.n_original,
        rel: forward ? L.read_rel_counterfactual : L.read_rel, m2: forward ? L.read_counterfactual : L.read, kind: forward ? "c" : "o" }];
    const columns = Math.max(...runs.map((one) => one.run.tokens.length)), gutter = 118;
    const geo = tokenGeometry(runs.map((one) => one.run.tokens), columns, Math.max(300, host.clientWidth), gutter), cw = geo.cw;
    // Pair 0 lends its words; what a position predicts can be said of it only when it is a kept pair.
    const next = P.kept ? "predicts" : "the correct next word is";
    const texts = runs.map((one) => [`first design: read at position ${one.rel}; ${next} ${one.run.tokens[one.rel + 1]}`,
                                     `M2 now: read at position ${one.m2}, right after ${one.run.tokens[one.m2]}; ${next} ${one.run.tokens[one.m2 + 1]}`]);
    const widest = Math.max(...texts.map(([first, now]) => Math.max(textWidth(first, smallFont("strong")), textWidth(now, smallFont("")))));
    const W = Math.max(gutter + columns * cw + PAD, Math.ceil(widest) + 8), x0 = (p) => gutter + p * cw, xc = (p) => x0(p) + cw / 2;
    const svg = s("svg", { class: "fig", role: "img", "aria-label": "The two sentences of the pair with the position where the first design read its measurement, the head-final words written before it, and the position where M2 is read now." });
    const label = (x, y, str, cls, anchor) => svg.appendChild(s("text", { x, y, class: cls, "text-anchor": anchor || null, text: str }));
    let y = 0;
    for (const [index, one] of runs.entries()) {
      const tokens = one.run.tokens, first = one.n + 2, written = tokens.slice(first, one.rel + 1);
      label(0, y + 11, `The ${one.name}`, "title");
      y += 17;
      label(xc(one.rel), y + 9, `already written: ${written.join(" ")}`, "small strong", x0(first) + 150 > W ? "end" : "middle");
      y += 13;
      drawTokens(svg, tokens, one.kind, x0, y, geo, (p) => p === L.swap || p === L.verb);
      svg.append(s("rect", { class: "written", x: x0(first), y: y - 1.5, width: (one.rel + 1 - first) * cw, height: geo.tokH + 3, rx: 4 }));
      svg.append(s("rect", { class: "predicted", x: x0(one.rel + 1) + 1.5, y: y + 0.5, width: cw - 3, height: geo.tokH - 1, rx: 3 }));
      const yIndex = y + geo.tokH + 1;
      label(gutter - 6, yIndex + 10, "position", "dim small", "end");
      tokens.forEach((token, p) => label(xc(p), yIndex + 10, String(p), "dim small", "middle"));
      const yArc = yIndex + 13, a = xc(one.rel) + 3, b = xc(one.rel + 1) - 3;
      svg.append(s("path", { class: "arc", d: `M${a},${yArc} v7 H${b} V${yArc + 5}` }), s("path", { class: "head", d: `M${b},${yArc} l-3.5,6 h7 z` }));
      const left = clamp(xc(one.rel) - 6, 2, W - widest - 4);  // under the arrow where the two lines fit there, else moved left until they do
      label(left, yArc + 20, texts[index][0], "small strong");
      label(left, yArc + 33, texts[index][1], "dim small");
      y = yArc + 44;
    }
    fill(svg, { width: W, height: y, viewBox: `0 0 ${W} ${y}` }, []);
    host.append(svg);
    const seed = DATA.seeds[state.seed], check = seed.prefix ? seed.prefix.checks[`${g.contrast}_${g.variant}_${g.direction}`] : null;
    const value = (name, which) => f2(check[name][which].value.mean);
    note.append("The outlined words are the head-final words the model has been given when the first design reads its measurement. They differ between the two sentences, and the dashed word, " +
                (P.kept ? "the one predicted there," : "the correct next word there (pair 0 is not a kept pair, so it is not a prediction),") +
                " is the shared verb in the adjective sentence and a relativizer in the verb sentence. ");
    if (check && check.n_kept >= DATA.min_kept) {
      note.append(`For this contrast, variant and direction in seed ${state.seed} (the check is at offset ${seed.prefix.offset}; ${check.n_kept} kept pairs): the relativizer measurement is ${value("mrel", "source_swapped")} with the whole head-initial side swapped ` +
                  `and ${value("mrel", "words_swapped")} with only the outlined words swapped. The redefined M2 is ${value("m2", "source_swapped")} with the head-initial side swapped, and ${value("m2", "words_swapped")} with the head-final words swapped ` +
                  "that the counterfactual has been given at its own M2 position.");
    } else {
      note.append(`The extra check has no numbers for this contrast, variant and direction in seed ${state.seed}` + (check ? ` (${check.n_kept} kept pairs).` : "."));
    }
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the table view of the selected grid: every number
  // ------------------------------------------------------------------------------------------------------------------

  function renderTable(g) {
    const host = $("#table-body"), facts = $("#table-facts");
    $("#table-context").replaceChildren(...contextText().flat());
    host.replaceChildren(); facts.replaceChildren();
    if (!g) { host.append(h("p", { class: "note", text: missingText() })); return; }
    const L = g.layout, P = g.pair0;
    put(facts,
      h("li", null, `Original (${g.original}), pair 0: `, code(P.original.head_initial.join(" ")), " → ", code(P.original.head_final.join(" "))),
      h("li", null, `Counterfactual (${g.counterfactual}), pair 0: `, code(P.counterfactual.head_initial.join(" ")), " → ", code(P.counterfactual.head_final.join(" "))),
      h("li", { text: `${g.kept_text}; the original is translated in ${g.n_translated_original} pairs and the counterfactual in ${g.n_translated_counterfactual}. Frames ${g.frame_adjective} (adjective sentence) and ${g.frame_verb} (verb sentence).` }),
      h("li", { text: `Read at: M2 position ${L.read} of the original and ${L.read_counterfactual} of the counterfactual; M1 position ${L.read_m1}; M0 positions ${L.read_m0} and ${L.read_m0_counterfactual}; ` +
        `the relativizer measurement positions ${L.read_rel} and ${L.read_rel_counterfactual}.` }),
      g.reported ? h("li", { text: `Unpatched: M2's LD ${spm(g.m2.ld_original.mean, g.m2.ld_original.std)} in the original and ${spm(g.m2.ld_counterfactual.mean, g.m2.ld_counterfactual.std)} in the counterfactual; ` +
        `raw difference ${spm(g.raw.before.mean, g.raw.before.std)}; top prediction the original's word in ${pct(g.roles.before[0])} of the kept pairs.` }) : h("li", { text: g.blank_line }));
    if (!g.reported) return;
    const head = ["Site", "Position", "Original", "Counterfactual", "M2 mean ± std", "M2 std. error", "M2 verdict", "M1 mean ± std", "M1 verdict", "M0 mean ± std",
                  "Relativizer measurement ± std", "Raw difference after ± std", "Top: original's word", "Top: counterfactual's word (flip rate)", "Top: another word", "Other words named"];
    const last = head.length - 1;
    const table = h("table", { class: "plain" }, h("thead", null, h("tr", null, head.map((text, i) => h("th", { class: i < 4 || i === last ? "t" : null, text })))));
    const body = h("tbody");
    for (let si = SITES.length - 1; si >= 0; si--) {
      g.positions.forEach((p, ci) => {
        const m1 = g.m1.reported, named = otherWords(g, si, ci);
        const cells = [SITES[si], String(p), P.original.tokens[p], P.counterfactual.tokens[p], pm(g.m2.mean[si][ci], g.m2.std[si][ci]), plain(standardError(g, "m2", si, ci), 3),
                       verdictWords(g.m2.verdict[si][ci]), m1 ? pm(g.m1.mean[si][ci], g.m1.std[si][ci]) : "n/a", m1 ? verdictWords(g.m1.verdict[si][ci]) : "not reported",
                       pm(g.m0.mean[si][ci], g.m0.std[si][ci]), `${f2(g.mrel.mean[si][ci])} ± ${f2(g.mrel.std[si][ci])}`, spm(g.raw.after.mean[si][ci], g.raw.after.std[si][ci]),
                       pct(g.roles.after[0][si][ci]), pct(g.roles.after[1][si][ci]), pct(g.roles.after[2][si][ci]), named.join("; ")];
        const row = h("tr", { class: SITES[si] === state.site && p === state.position ? "current" : null }, cells.map((text, i) => h("td", { class: i === last ? "w" : i < 4 ? "t" : null, text })));
        row.addEventListener("click", () => select(SITES[si], p));
        body.append(row);
      });
    }
    table.append(body);
    host.append(table);
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the findings: a control of a finding draws its grid under the finding, so that the sentence and the picture are on
  // the screen together; from there the explorer opens on the same cell, and a control leads back
  // ------------------------------------------------------------------------------------------------------------------

  const previews = [];  // { box, article, st }: the picture of each finding and the state it shows
  function drawPreview(one) {
    const st = one.st, g = gridOf(st), box = one.box;
    box.replaceChildren();
    if (!g) { box.append(h("p", { class: "note", text: `This grid is not on disk for seed ${st.seed}.` })); return; }
    const d = DATA.directions.find((entry) => entry.name === st.direction), key = st.colour, m = measurement(key);
    const si = SITES.indexOf(st.site), ci = g.positions.indexOf(st.position), role = roleOf(g, st.position), has = measured(g, key);
    put(box, h("p", { class: "context" }, h("b", { text: `Seed ${st.seed}, ${st.contrast}, ${st.variant}, ${st.direction}, offset ${st.offset}` }), ` (${d.gloss}). ${g.kept_text}.`));
    box.append(heatTable(g, key, st, (site, position) => { one.st = { ...st, site, position }; drawPreview(one); }));
    const cell = `${st.site}, position ${st.position}` + (role ? ` (${role})` : "");
    let line = `Outlined: ${cell}. `;
    if (has.ok && ci >= 0) {
      const near = g[key].verdict ? nearNote(g, key, si, ci) : null;
      line += `${m.name} after a patch of that cell alone: ${pm(g[key].mean[si][ci], g[key].std[si][ci])}` + (g[key].verdict ? ` · ${verdictWords(g[key].verdict[si][ci])}` : ", no verdict: a control") + (near ? ` (${near})` : "") + ".";
      if (key === "m2") {
        const rates = ROLES.map((name, r) => g.roles.after[r][si][ci]), named = otherWords(g, si, ci);
        line += ` Top prediction, share of the kept pairs: the original's word ${pct(rates[0])}, the counterfactual's word ${pct(rates[1])}, another word ${pct(rates[2])}` + (named.length ? ` (${named.join("; ")})` : "") + ".";
        if (cautioned(g, si, ci)) line += ` Caution, ${CAUTION}.`;
      }
    } else line += has.line || "";
    put(box, h("p", { class: "previewline", text: line + ` 0 = the original's value, 1 = the counterfactual's; \u25C6 carries, \u25C7 partial. Click another cell to outline it.` }),
             h("button", { type: "button", class: "show open", onclick: () => update({ ...one.st }, true, { id: box.id, label: "the finding: " + one.article.querySelector("h3").textContent }) },
               "Show this in the explorer \u2191 (the full picture)"));
  }
  function buildFindings() {
    document.querySelectorAll("article.finding").forEach((article) => {
      const buttons = [...article.querySelectorAll("button.show")];
      if (!buttons.length) return;
      const one = { box: h("div", { class: "preview", id: "preview-" + article.id }), article, st: null };
      article.querySelector(".shows").after(one.box);
      previews.push(one);
      const open = (button) => {
        buttons.forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
        one.st = JSON.parse(button.dataset.show);
        drawPreview(one);
      };
      buttons.forEach((button) => button.addEventListener("click", () => open(button)));
      open(buttons[0]);
    });
  }
  let previewsTheme = null;  // the colours of a cell are those of the theme it was drawn in

  // ------------------------------------------------------------------------------------------------------------------
  // the follow-up experiments (a pilot whose design is not confirmed): path patching, attention, the head-final patch
  // ------------------------------------------------------------------------------------------------------------------
  //
  // Per seed the data holds, by grid name, `paths`, `attention` and `headfinal` (visualization.follow_data). An exploration
  // of the path patching holds its single patches as flat lists in one fixed order (visualization.exploration_data): per
  // head its Q, its K at every source position, its V at every source position; then the four MLP inputs.

  const HEADS = DATA.heads, NL = DATA.n_layers, NH = DATA.n_heads;  // L0H0 .. L3H1
  const FOLLOW_KEYS = ["score", "pp", "head", "layer", "route", "run"];
  const SCORES = { m2: { name: "M2", at: "the M2 reading position" }, m1: { name: "M1", at: "the shared verb" } };
  const KIND_NAME = { q: "Q, the query", k: "K, the key", v: "V, the value", kv: "K and V together", mlp: "MLP input" };
  const PLACE_NAME = { swap: "the swapped word", between: "the positions between the swapped word and the shared verb", verb: "the shared verb", sep: "<sep>",
                       prefix: "the head-final words before the noun", read: "the query" };
  const SENDER_NAME = (name) => (name === "emb" ? "Token embedding" : name === "pos" ? "Position embedding" : name.startsWith("MLP") ? `Layer ${name.slice(3)} MLP` : `Layer ${name[1]} head ${name[3]}`);
  const headWords = (hd) => `Layer ${Math.floor(hd / NH)} head ${hd % NH}`;

  function followDefaults() {
    return { score: "m2", pp: "one", head: null, layer: null, route: null, run: DATA.default_run };
  }
  function followFromHash() {  // the keys of the follow-up sections; an address that names one opens at its section
    const out = followDefaults(), raw = location.hash.replace(/^#/, "");
    if (!raw.includes("=")) return out;
    const query = new Map([...new URLSearchParams(raw)].map(([key, value]) => [key.toLowerCase(), value]));
    const take = (key, allowed) => {
      if (!query.has(key)) return;
      const found = allowed.find((one) => String(one).toLowerCase() === query.get(key).toLowerCase());
      if (found !== undefined) out[key] = found;
    };
    take("score", Object.keys(SCORES));
    take("pp", ["one", "both"]);
    take("head", HEADS);
    take("layer", Array.from({ length: NL }, (_, layer) => layer));
    take("run", DATA.attention_runs.map((run) => run.key));
    if (/^(q|kv\d+|k\d+|v\d+)$/i.test(query.get("route") || "")) out.route = query.get("route").toLowerCase();
    if (["score", "pp", "head", "layer", "route"].some((key) => query.has(key))) opensAt = "paths";
    else if (query.has("run")) opensAt = "attention";
    return out;
  }
  function followParts() {  // only what differs from the default, so that an address of the explorer stays as it was
    const base = followDefaults();
    return FOLLOW_KEYS.filter((key) => !missing(state[key]) && state[key] !== base[key]).map((key) => key + "=" + encodeURIComponent(state[key]));
  }

  function followOf(kind, st) {
    const seed = DATA.seeds[st.seed];
    return seed && seed[kind] ? seed[kind][gridName(st)] : undefined;
  }
  const exOf = (p, score) => (!p ? null : (score || state.score) === "m1" ? (p.m1 ? p.m1.ex : null) : p.m2);
  const verdictOf = (mean) => (missing(mean) ? "not reported" : mean >= DATA.carries ? "carries" : mean >= DATA.partial ? "partial" : "none");
  function nearCut(mean, std, n) {  // the cut-offs that a mean is within two standard errors of
    if (missing(mean) || missing(std)) return null;
    const error = std / Math.sqrt(n), near = [DATA.partial, DATA.carries].filter((cut) => Math.abs(mean - cut) < DATA.near_errors * error);
    return near.length ? "within two standard errors of the cut-off " + near.join(" and of ") : null;
  }

  // Index of a single patch in the flat lists of an exploration, and back. hd is 2 * layer + head; for an MLP input it is the layer.
  function nodeIndex(ex, hd, kind, s) {
    const S = ex.src.length;
    return kind === "mlp" ? NL * NH * (1 + 2 * S) + hd : hd * (1 + 2 * S) + (kind === "q" ? 0 : kind === "k" ? 1 + s : 1 + S + s);
  }
  function nodeAt(ex, index) {
    const S = ex.src.length, per = 1 + 2 * S;
    if (index >= NL * NH * per) return { hd: index - NL * NH * per, kind: "mlp", s: -1 };
    const hd = Math.floor(index / per), rest = index % per;
    return rest === 0 ? { hd, kind: "q", s: -1 } : rest <= S ? { hd, kind: "k", s: rest - 1 } : { hd, kind: "v", s: rest - 1 - S };
  }
  // The two edges of a single patch, as the researcher writes them: <token(position).input, query token(position).z>.
  function edgeLabels(g, ex, kind, s) {
    const o = g.pair0.original.tokens, c = g.pair0.counterfactual.tokens, q = ex.scored, qc = ex.scored_cf;
    const at = kind === "q" ? q : ex.src[s][0], atc = kind === "q" ? qc : ex.src[s][1];
    return { original: `<${o[at]}(${at}).${kind}, ${o[q]}(${q}).z>`, counterfactual: `<${c[atc]}(${atc}).${kind}, ${c[qc]}(${qc}).z>` };
  }
  function measureWords(g, ex, score) {  // the raw measurement of an exploration, with pair 0's words and the position
    return (score || state.score) === "m1" ? `log P(any verb) ${MINUS} log P(any determiner, adjective or noun) of the next word, at position ${ex.scored}`
                                           : `logit(${g.pair0.swapped_verb}) ${MINUS} logit(${g.pair0.shared_verb}) at position ${ex.scored}`;
  }
  function senderNames(layer, moved) {  // the senders into a K receiver of a layer, in the order of the saved files
    const names = moved ? ["emb", "pos"] : ["emb"];
    for (let below = 0; below < layer; below++) {
      for (let head = 0; head < NH; head++) names.push(`L${below}H${head}`);
      names.push("MLP" + below);
    }
    return names;
  }
  const routeText = (ex, kind, s) => (kind === "q" ? "q" : kind + ex.src[s][0]);
  function routeOf(ex, text) {  // "k5" -> the key at the source position 5; null when the exploration has no such source
    const found = /^(q|kv|k|v)(\d*)$/.exec(text || "");
    if (!found) return null;
    if (found[1] === "q") return found[2] ? null : { kind: "q", s: -1 };
    const s = found[2] === "" ? -1 : ex.src.findIndex((one) => one[0] === Number(found[2]));
    return s < 0 ? null : { kind: found[1], s };
  }
  function settleFollow() {  // a route names a source position of the selected grid; one that the grid does not have is dropped
    const ex = exOf(followOf("paths", state));
    if (ex && state.route && !routeOf(ex, state.route)) state.route = null;
  }
  function followRouteRole() {  // what the selected route's position is in its grid, so that a change of grid keeps it
    const ex = exOf(followOf("paths", state)), route = ex ? routeOf(ex, state.route) : null;
    if (!route || route.s < 0) return null;
    const place = ex.src[route.s][2];
    return ["swap", "verb", "sep", "read"].includes(place) ? { kind: route.kind, place } : null;
  }
  function followKeepRole(role, patch) {
    if (!role || "route" in patch) return;
    const ex = exOf(followOf("paths", state));
    if (!ex) return;
    const s = ex.src.findIndex((one) => one[2] === role.place);
    state.route = s < 0 ? null : routeText(ex, role.kind, s);
  }

  // The selected head and input in the mode "one head": the state's, or the largest single Q, K or V patch of the grid.
  function ppOne(ex) {
    const best = nodeAt(ex, ex.best), chosen = HEADS.indexOf(state.head);
    let route = routeOf(ex, state.route);
    if (route && route.kind === "kv") route = { kind: "k", s: route.s };
    const hd = chosen < 0 ? best.hd : chosen;
    if (!route && chosen < 0) route = { kind: best.kind, s: best.s };
    if (!route) {  // the largest input of the chosen head
      const first = nodeIndex(ex, hd, "q", -1);
      let top = first;
      for (let index = first; index < first + 1 + 2 * ex.src.length; index++) if (ex.mean[index] > ex.mean[top]) top = index;
      route = nodeAt(ex, top);
    }
    return { hd, kind: route.kind, s: route.s, index: nodeIndex(ex, hd, route.kind, route.s), auto: chosen < 0 && !state.route };
  }
  function layerSets(ex) {  // the joint sets of one layer: [layer][place][kinds] -> the set, with its index in ex.joints
    const found = {};
    ex.joints.forEach((joint, index) => {
      if (joint.tag[0] !== "L") return;
      const layer = joint.tag[1], kinds = joint.tag[2], place = joint.tag[3];
      found[layer] = found[layer] || {};
      found[layer][place] = found[layer][place] || {};
      found[layer][place][kinds] = { ...joint, index };
    });
    return found;
  }
  // The selected layer and set in the mode "both heads of a layer": the state's, or the largest set of one layer.
  function ppBoth(ex) {
    if (missing(ex.best_joint)) return null;
    const sets = layerSets(ex), best = ex.joints[ex.best_joint].tag, auto = missing(state.layer) && !state.route;
    const layer = missing(state.layer) ? best[1] : state.layer;
    let route = routeOf(ex, state.route);
    if (route && (route.kind === "q" || !sets[layer][ex.src[route.s][2]])) route = null;
    if (!route && missing(state.layer)) route = { kind: best[2], s: ex.src.findIndex((one) => one[2] === best[3]) };
    if (!route) {  // the largest set of the chosen layer
      let top = null;
      for (const place of Object.keys(sets[layer])) for (const kinds of ["k", "v", "kv"]) {
        const one = sets[layer][place][kinds];
        if (!top || one.mean > top.joint.mean) top = { joint: one, kind: kinds, s: ex.src.findIndex((src) => src[2] === place) };
      }
      route = { kind: top.kind, s: top.s };
    }
    return { layer, kind: route.kind, s: route.s, place: ex.src[route.s][2], joint: sets[layer][ex.src[route.s][2]][route.kind], sets, auto };
  }
  function jointName(tag) {  // a joint set in plain words
    const kinds = { k: "K", v: "V", kv: "K and V" };
    switch (tag[0]) {
      case "L": return `Layer ${tag[1]}: ${kinds[tag[2]]} of both heads at ${PLACE_NAME[tag[3]]}`;
      case "A": return `All layers: K and V of all heads at ${PLACE_NAME[tag[1]]}`;
      case "HI": return "All layers: K and V of all heads at every position from the swapped word to the shared verb";
      case "Q": return "All layers: Q of all heads at the query";
      case "QM": return "All layers: Q of all heads and every MLP input at the query";
      case "H": return `Layer ${tag[1]} head ${tag[2]}: its Q, and its K and V at every source position`;
      default: return "Everything together: every single patch of this grid in one run";
    }
  }

  // Everything the page says of one patch: a single patch (index in the flat lists) or a joint set.
  function patchStats(p, ex, one) {
    const n = p.n_kept, top = one.top;
    return { mean: one.mean, std: one.std, raw: one.raw, verdict: verdictOf(one.mean), error: one.std / Math.sqrt(n), near: nearCut(one.mean, one.std, n),
             rates: top ? top.map((count) => count / n) : null };
  }
  const singlePatch = (ex, index) => ({ mean: ex.mean[index], std: ex.std[index], raw: ex.raw[index], top: ex.top ? ex.top[index] : null });
  function statRows(g, p, ex, stats) {  // the rows of a tooltip
    const name = SCORES[state.score].name, P = g.pair0, rows = [];
    rows.push([`${name} after the patch`, `${pm(stats.mean, stats.std)} · ${verdictWords(stats.verdict)}`]);
    rows.push(["\u2003standard error", plain(stats.error, 3)]);
    if (stats.near) rows.push(["\u2003note", stats.near]);
    rows.push(["Raw, original unpatched", sg(ex.un.o[0], 1)], ["Raw, after the patch", sg(stats.raw, 1)], ["Raw, counterfactual unpatched", sg(ex.un.c[0], 1)]);
    if (stats.rates) [P.gold_original, P.gold_counterfactual, null].forEach((word, r) => rows.push([`On top: ${ROLE_TEXT[ROLES[r]]}${word ? ` (${word})` : ""}`, pct(stats.rates[r])]));
    return rows;
  }
  function nodeInfo(g, p, ex, index) {
    const at = nodeAt(ex, index), stats = patchStats(p, ex, singlePatch(ex, index)), q = ex.scored;
    if (at.kind === "mlp") {
      return { title: `Input of the Layer ${at.hd} MLP at position ${q}`, sub: `replaced by the counterfactual's input at its position ${ex.scored_cf}`, rows: statRows(g, p, ex, stats),
               foot: `${measureWords(g, ex)}. ${p.kept_text}.` };
    }
    const edges = edgeLabels(g, ex, at.kind, at.s), rows = statRows(g, p, ex, stats);
    if (at.kind === "k") {
      const score = ex.score[at.hd * ex.src.length + at.s];
      rows.push(["Attention score, original", sg(score[0], 2)], ["Attention score, counterfactual's key", sg(score[1], 2)]);
    }
    return { title: `${HEADS[at.hd]}: ${KIND_NAME[at.kind]}` + (at.kind === "q" ? ` at position ${q}` : ` at position ${ex.src[at.s][0]}`),
             sub: `${edges.counterfactual} copied into ${edges.original}`, rows, foot: `${measureWords(g, ex)}. ${p.kept_text}.` };
  }
  function jointInfo(g, p, ex, joint) {
    return { title: jointName(joint.tag), sub: `${joint.n} inputs replaced by the counterfactual's in one run`, rows: statRows(g, p, ex, patchStats(p, ex, joint)),
             foot: `${measureWords(g, ex)}. ${p.kept_text}.` };
  }
  // The mark of a verdict, with \u2248 where the mean is within two standard errors of a cut-off (also where it has no mark of its own).
  const markOf = (mean, std, n) => ((verdictMark(verdictOf(mean)) || "") + (nearCut(mean, std, n) ? "\u2248" : "")) || null;
  function blankNote(text) {  // a grid without numbers: hatched, with the one line that says why
    return h("div", { class: "blanknote hatched" }, h("span", { text }));
  }
  function followMissing(g, record, file, what) {  // the one line that says why a follow-up has nothing to draw; null when it has
    if (!g) return missingText();
    if (!record) return `The ${what} of ${gridName(state)} is not in results/seed${state.seed}/${file}: it has not been run for this seed.`;
    if (!record.reported) return `Not reported: ${record.kept_text}, fewer than the ${DATA.min_kept} a grid needs.`;
    return null;
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the picture of one receiver, after Figure 3 of "Position-aware Automatic Circuit Discovery" (arXiv 2502.04577):
  // one box per position; a source box holds a v and a k, the query box holds q, one (k q) pair per source with its v,
  // and W_O with an arrow to the measurement. Every patched input is a route, drawn at once.
  // ------------------------------------------------------------------------------------------------------------------

  const RT = { gutter: 90, gap: 4, top: 30, pitch: 32, pill: 26, pillH: 17, queryW: 296, capX: 126, capW: 64 };

  // The columns of the picture, left to right: every position of either run up to the query, in sentence order. A position that
  // is a source of the exploration is a box (the query's own is the query box); every other position is a stub.
  function routeColumns(g, p, ex, score) {
    const o = g.pair0.original.tokens, c = g.pair0.counterfactual.tokens;
    const pairs = (score || state.score) === "m1" ? Array.from({ length: ex.scored + 1 }, (_, i) => [i, i]) : p.aligned;
    const sourceAt = new Map(ex.src.map((one, s) => [one[0], s])), columns = [];
    let po = 0, pc = 0;
    for (const [ao, ac] of pairs) {
      while (po < ao || pc < ac) {  // positions of either run without an aligned position
        const hasO = po < ao, hasC = pc < ac;
        columns.push({ type: "stub", o: hasO ? po : null, c: hasC ? pc : null, why: hasO && hasC ? "differ" : "alone" });
        if (hasO) po++;
        if (hasC) pc++;
      }
      const s = sourceAt.has(ao) ? sourceAt.get(ao) : -1;
      columns.push(s < 0 ? { type: "stub", o: ao, c: ac, why: "same" } : { type: ao === ex.scored ? "query" : "box", o: ao, c: ac, s, place: ex.src[s][2] });
      po = ao + 1; pc = ac + 1;
    }
    return columns.map((col) => ({ ...col, tokO: col.o === null ? null : o[col.o], tokC: col.c === null ? null : c[col.c] }));
  }
  const PLACE_LABEL = { swap: "swapped word", verb: "shared verb", sep: "<sep>", prefix: "head-final", between: "", read: "" };
  const routeWidth = (mean) => (missing(mean) || Math.abs(mean) < 0.02 ? 1 : 1.4 + 4.6 * clamp(Math.abs(mean), 0, 1));

  // spec: { columns, rows (the source indices that have routes, left to right), value(kind, s) -> { mean } or null (not patched: a grey
  // outline), third(s) -> { mean } or undefined (K and V together, under a box), selected { kind, s }, pick(kind, s), tip(kind, s),
  // measure (the measurement in words), queryRole, zLabel [lines], label, move(step), key }
  function drawRoutes(host, spec) {
    const columns = spec.columns, rows = spec.rows, n = rows.length;
    const stubW = (col) => (col.tokO !== null && col.tokC !== null && col.tokO !== col.tokC ? 32 : 18);
    const boxes = columns.filter((col) => col.type === "box").length;
    const taken = RT.gutter + 8 + columns.reduce((sum, col) => sum + RT.gap + (col.type === "stub" ? stubW(col) : col.type === "query" ? RT.queryW : 0), 0);
    const boxW = boxes ? clamp(Math.floor(((spec.width || Math.max(300, host.clientWidth)) - taken) / boxes), 70, 150) : 0;
    let x = RT.gutter;
    for (const col of columns) { col.x = x; col.w = col.type === "stub" ? stubW(col) : col.type === "query" ? RT.queryW : boxW; x += col.w + RT.gap; }
    const W = x + 4, rowOf = new Map(rows.map((s, r) => [s, r])), hasThird = rows.some((s) => spec.third && spec.third(s));
    const yLanes = RT.top + 6, yV = (r) => yLanes + r * RT.pitch + 9, yK = (r) => yV(r) + 13;
    const yPills = yLanes + n * RT.pitch + 10, yVals = yPills + RT.pillH + 12, yBottom = yVals + (hasThird ? 21 : 7), H = yBottom + 50;
    const query = columns.find((col) => col.type === "query"), capX = query.x + RT.capX, xq = capX + RT.capW * 0.75;
    const collectX = capX + RT.capW + 14, woX = collectX + 10, woW = 44, woY = RT.top + 5, woH = 18;
    const svg = s("svg", { class: "fig routes", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": spec.label });
    const text = (tx, ty, str, cls, anchor) => svg.appendChild(s("text", { x: tx, y: ty, class: cls, "text-anchor": anchor || null, text: str }));
    const isSel = (kind, src) => spec.selected && spec.selected.s === src && (spec.selected.kind === kind || (spec.selected.kind === "kv" && kind !== "q" && src >= 0));
    const live = (node, kind, src) => {  // a part of a route: it selects the route, and shows its numbers on hover and focus
      node.addEventListener("click", () => spec.pick(kind, src));
      hover(node, () => spec.tip(kind, src));
      return node;
    };

    // the boxes and the stubs
    const widest = Math.max(0, ...columns.filter((col) => col.type === "stub").flatMap((col) => [col.tokO, col.tokC]).filter((tok) => tok !== null).map((tok) => textWidth(tok, "11px " + SANS)));
    columns.forEach((col, index) => {
      if (col.type !== "stub") { svg.append(s("rect", { class: "rbox" + (col.type === "query" ? " query" : ""), x: col.x, y: RT.top, width: col.w, height: yBottom - RT.top, rx: 5 })); return; }
      const before = columns.slice(0, index).filter((one) => one.type !== "stub" && rowOf.has(one.s)).length;  // the routes of these sources pass over the stub
      const topY = Math.max(yBottom - Math.ceil(widest) - 12, yLanes + before * RT.pitch + 2);
      svg.append(s("rect", { class: "rstub" + (col.why === "alone" ? " alone" : ""), x: col.x, y: topY, width: col.w, height: yBottom - topY, rx: 4 }));
      const tokens = col.tokO !== null && col.tokC !== null && col.tokO !== col.tokC ? [[col.tokO, "o"], [col.tokC, "c"]] : [[col.tokO !== null ? col.tokO : col.tokC, col.tokO !== null ? "o" : "c"]];
      tokens.forEach(([tok, run], k) => {
        const cx = col.x + (col.w * (k + 0.5)) / tokens.length, cy = (topY + yBottom) / 2;
        svg.append(s("text", { class: "rstubt" + (run === "c" ? " cf" : ""), x: cx, y: cy, "text-anchor": "middle", "dominant-baseline": "central", transform: `rotate(-90 ${cx} ${cy})`, text: tok }));
      });
    });

    // under the columns: position and token of the original, and of the counterfactual at the aligned position
    text(RT.gutter - 8, yBottom + 14, "original", "dim small", "end");
    text(RT.gutter - 8, yBottom + 28, "counterfactual", "dim small", "end");
    for (const col of columns) {
      const cx = col.x + col.w / 2, strong = col.place === "swap" || col.place === "verb" || col.type === "query" ? " strong" : "";
      if (col.type === "stub") {
        if (col.o !== null) text(cx, yBottom + 14, String(col.o), "dim small", "middle");
        if (col.c !== null) text(cx, yBottom + 28, String(col.c), "dim small", "middle");
        continue;
      }
      text(cx, yBottom + 14, `${col.o} ${col.tokO}`, "small" + strong, "middle");
      text(cx, yBottom + 28, `${col.c} ${col.tokC}`, "dim small" + strong, "middle");
      const role = col.type === "query" ? spec.queryRole : PLACE_LABEL[col.place];
      if (role) text(cx, yBottom + 42, role, "dim small", "middle");
    }

    // the query box: one row per source that has a route. A row is one term of the head's output: (k q) gives the weight, v is what is copied.
    const routes = s("g", { class: "rgroup", tabindex: "0", "data-fkey": spec.key, role: "group", "aria-label": spec.label + " The left and right arrow keys move the selected input." });
    routes.addEventListener("keydown", (event) => {
      const step = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }[event.key];
      if (step && spec.move) { event.preventDefault(); spec.move(step); }
    });
    if (spec.selected) focusTip(routes, ".rpill.sel rect", () => spec.tip(spec.selected.kind, spec.selected.s));
    const q = spec.value("q", -1), qMean = q ? q.mean : null;
    const pill = (cx, cy, letter, kind, src, value) => {  // a v, k or q of a position; a grey outline when it is not patched
      const on = value !== null && value !== undefined, selected = on && isSel(kind, src);
      const group = s("g", { class: `rpill ${on ? kind : "off"}` + (selected ? " sel" : "") },
        s("rect", { x: cx - RT.pill / 2, y: cy, width: RT.pill, height: RT.pillH, rx: RT.pillH / 2 }),
        s("text", { x: cx, y: cy + RT.pillH / 2, "text-anchor": "middle", "dominant-baseline": "central", text: letter }));
      if (on) {
        group.append(s("text", { class: "rval" + (Math.abs(value.mean) < 0.02 ? " faint" : ""), x: cx, y: yVals, "text-anchor": "middle", text: fm(value.mean) + (verdictMark(verdictOf(value.mean)) || "") }));
        live(group, kind, src);
      }
      return group;
    };
    const lane = (x0, yLane, kind, src, value, labelX) => {  // a route from a pill up and across into its row of the query box
      const width = routeWidth(value.mean), faint = Math.abs(value.mean) < 0.02, selected = isSel(kind, src), end = capX - 5, r = 5;
      const d = `M${x0},${yPills} V${yLane + r} Q${x0},${yLane} ${x0 + r},${yLane} H${end}`;
      const group = s("g", { class: `rlane ${kind}` + (faint ? " faint" : "") + (selected ? " sel" : "") });
      if (selected) group.append(s("path", { class: "casing", d, "stroke-width": width + 4 }));
      group.append(s("path", { class: "line", d, "stroke-width": width }), s("path", { class: "tip", d: `M${capX},${yLane} l-6,-3.5 v7 z` }), s("path", { class: "hit", d }));
      const mark = markOf(value.mean, value.std, value.n) || "", label = `${kind}${src >= 0 ? spec.columns.find((col) => col.s === src).o : ""} ${fm(value.mean)}${mark ? " " + mark : ""}`;
      // the label sits on its route: a patch of the box's colour under it interrupts the line
      group.append(s("rect", { class: "rlabelbg", x: labelX - 3, y: yLane - 6, width: Math.ceil(textWidth(label, (selected ? "700" : faint ? "400" : "600") + " 10.5px " + SANS)) + 6, height: 12 }),
                   s("text", { class: "rlabel", x: labelX, y: yLane + 3.5, text: label }));
      return live(group, kind, src);
    };
    // q first, behind the pairs: one vector, used in every pair
    if (n) {
      const width = routeWidth(qMean), on = q !== null && q !== undefined;
      const group = s("g", { class: "rlane q" + (!on ? " off" : Math.abs(qMean) < 0.02 ? " faint" : "") + (on && isSel("q", -1) ? " sel" : "") });
      const d = `M${xq},${yPills} V${yK(0)}`;
      if (on && isSel("q", -1)) group.append(s("path", { class: "casing", d, "stroke-width": width + 4 }));
      group.append(s("path", { class: "line", d, "stroke-width": on ? width : 1 }));
      if (on) { group.append(s("path", { class: "hit", d })); live(group, "q", -1); }
      routes.append(group);
    }
    rows.forEach((src, r) => {
      const col = columns.find((one) => one.s === src), own = col.type === "query", v = spec.value("v", src), k = spec.value("k", src);
      const xv = own ? col.x + 22 : col.x + col.w / 2 - 18, xk = own ? col.x + 56 : col.x + col.w / 2 + 18;
      if (v) routes.append(lane(xv, yV(r), "v", src, v, own ? col.x + 30 : query.x + 8));
      if (k) routes.append(lane(xk, yK(r), "k", src, k, own ? col.x + 64 : query.x + 8));
      // the row: v over the pair (k q)
      const cap = s("g", { class: "rcap" });
      cap.append(s("rect", { class: "frame", x: capX - 2, y: yV(r) - 8, width: RT.capW + 4, height: 29, rx: 7 }));
      const half = RT.capW / 2;
      const slot = (kind, sx, sy, sw, label, value, srcOf) => {
        const on = value !== null && value !== undefined;
        const part = s("g", { class: `rslot ${on ? kind : "off"}` + (on && isSel(kind, srcOf) ? " sel" : "") },
          s("rect", { x: sx, y: sy, width: sw, height: 12, rx: 6 }), s("text", { x: sx + sw / 2, y: sy + 6, "text-anchor": "middle", "dominant-baseline": "central", text: label }));
        if (on) live(part, kind, srcOf);
        return part;
      };
      cap.append(slot("v", capX, yV(r) - 6, RT.capW, `v${col.o}`, v, src), slot("k", capX, yK(r) - 6, half - 1, `k${col.o}`, k, src), slot("q", capX + half + 1, yK(r) - 6, half - 1, "q", q, -1));
      routes.append(cap);
      svg.append(s("path", { class: "rsum", d: `M${capX + RT.capW + 2},${yV(r) + 6.5} H${collectX}` }));
    });
    // the pills
    for (const col of columns) {
      if (col.type === "stub") continue;
      const own = col.type === "query", has = rowOf.has(col.s);
      const xv = own ? col.x + 22 : col.x + col.w / 2 - 18, xk = own ? col.x + 56 : col.x + col.w / 2 + 18;
      routes.append(pill(xv, yPills, "v", "v", col.s, has ? spec.value("v", col.s) : null), pill(xk, yPills, "k", "k", col.s, has ? spec.value("k", col.s) : null));
      if (own) routes.append(pill(xq, yPills, "q", "q", -1, q));
      const third = has && spec.third ? spec.third(col.s) : null;
      if (third) {
        const label = s("text", { class: "rthird" + (spec.selected && spec.selected.kind === "kv" && spec.selected.s === col.s ? " sel" : ""), x: own ? col.x + 39 : col.x + col.w / 2, y: yVals + 15, "text-anchor": "middle",
                                  text: `k and v: ${fm(third.mean)}${markOf(third.mean, third.std, third.n_kept) ? " " + markOf(third.mean, third.std, third.n_kept) : ""}` });
        routes.append(live(label, "kv", col.s));
      }
    }
    // the sum of the rows, W_O, and the measurement
    if (n) svg.append(s("path", { class: "rsum", d: `M${collectX},${yV(n - 1) + 6.5} V${woY + woH / 2} H${woX}` }));
    svg.append(s("rect", { class: "rwo", x: woX, y: woY, width: woW, height: woH, rx: woH / 2 }),
               s("text", { class: "rwot", x: woX + woW / 2, y: woY + woH / 2, "text-anchor": "middle", "dominant-baseline": "central" }, "W", s("tspan", { dy: 3, "font-size": 8.5, text: "O" })),
               s("path", { class: "arc", d: `M${woX + woW / 2},${woY} V20` }), s("path", { class: "head", d: `M${woX + woW / 2},15 l-3.5,6 h7 z` }));
    text(query.x + query.w - 2, 11, spec.measure, "small strong halo", "end");
    (spec.zLabel || []).forEach((line, i) => text(collectX + 7, woY + woH + 14 + i * 12, line, "dim small"));
    svg.append(routes);
    host.append(svg);
    return svg;
  }

  // ------------------------------------------------------------------------------------------------------------------
  // path patching: every head at once, the picture of one head, the table of edges, what feeds a key
  // ------------------------------------------------------------------------------------------------------------------

  const swatch = (kind) => h("span", { class: "sw route-" + kind, "aria-hidden": "true" });
  function sourceTitle(g, ex, s) {  // a source position over a column: what it is, or nothing
    const place = ex.src[s][2];
    return place === "read" ? "query" : PLACE_LABEL[place];
  }
  function paintCell(td, mean, mini, std, n) {  // a cell of a follow-up table: its colour, its number, its mark
    paint(td, mean);
    const text = mini ? fm(mean).replace(/^(\u2212?)0\./, "$1.").replace(/^1\.00$/, "1.0") : fm(mean);
    if (mini !== "bare") put(td, h("span", { class: "m", text }), !mini && markOf(mean, std, n) ? h("span", { class: "v", "aria-hidden": "true", text: markOf(mean, std, n) }) : null);
    if (mini && text.length > 4) td.classList.add("long");
    return td;
  }
  const gapCell = (tag, rows) => h(tag, { class: "gapcol", rowspan: rows || null, "aria-hidden": "true" });
  function focusTip(node, query, info) {  // by keyboard: the details of the selected cell or route when its table or picture has the focus
    node.addEventListener("focus", () => { const at = node.querySelector(query); if (at) { const box = at.getBoundingClientRect(); showTip(info(), box.right - 3, box.bottom - 3); } });
    node.addEventListener("blur", hideTip);
  }
  const seedTip = (g, info) => ({ ...info, title: `Seed ${g.seed}: ${info.title}` });  // a cell of another seed's small panel says whose it is

  // Every single patch of an exploration in one table: rows are the heads (Layer 3 head 1 at the top), columns K at every source
  // position, V at every source position, Q, and the MLP input of the layer. opts: { mini, pick(hd, kind, s), sel, fkey }
  function overviewOne(g, p, ex, opts) {
    const S = ex.src.length, P = g.pair0, name = SCORES[state.score].name, mini = opts.mini || false;
    const table = h("table", { class: "heat over" + (mini ? " mini" : ""), tabindex: mini ? null : "0", "data-fkey": mini ? null : opts.fkey,
      "aria-label": mini ? null : `${name} after each single patch: rows are the heads, columns the K, V and Q inputs. The arrow keys move the selected patch.` });
    const sel = opts.sel;
    if (!mini) {
      table.addEventListener("keydown", (event) => {
        const step = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, 0], ArrowDown: [-1, 0] }[event.key];
        if (!step || !sel) return;
        event.preventDefault();
        const order = (kind, s) => (kind === "k" ? s : kind === "v" ? S + s : 2 * S), at = clamp(order(sel.kind, sel.s) + step[1], 0, 2 * S);
        const hd = clamp(sel.hd + step[0], 0, HEADS.length - 1);
        opts.pick(hd, at < S ? "k" : at < 2 * S ? "v" : "q", at < S ? at : at < 2 * S ? at - S : -1);
      });
      if (sel) focusTip(table, "td.cell.sel", () => nodeInfo(g, p, ex, nodeIndex(ex, sel.hd, sel.kind, sel.s)));
      const cols = () => ex.src.map((one, s) => h("th", { scope: "col", class: "role", text: sourceTitle(g, ex, s) }));
      table.append(h("thead", null,
        h("tr", null, h("th"), h("th", { colspan: S, scope: "colgroup", class: "grp" }, swatch("k"), "K: the key at each source position"), gapCell("th"),
                      h("th", { colspan: S, scope: "colgroup", class: "grp" }, swatch("v"), "V: the value at each source position"), gapCell("th"),
                      h("th", { scope: "col", class: "grp" }, swatch("q"), "Q"), gapCell("th"), h("th", { scope: "col", class: "grp", text: "MLP input" })),
        h("tr", null, h("th"), cols(), gapCell("th"), cols(), gapCell("th"), h("th", { class: "role", text: "query" }), gapCell("th"), h("th", { class: "role", text: "query" }))));
    }
    const body = h("tbody");
    for (let hd = HEADS.length - 1; hd >= 0; hd--) {
      const row = h("tr", null, h("th", { scope: "row", text: HEADS[hd] }));
      const cell = (kind, s) => {
        const index = nodeIndex(ex, hd, kind, s), td = h("td", { class: "cell" + (sel && sel.hd === hd && sel.kind === kind && sel.s === s ? " sel" : "") });
        paintCell(td, ex.mean[index], mini, ex.std[index], p.n_kept);
        if (!mini) td.addEventListener("click", () => opts.pick(hd, kind, s));
        hover(td, () => (mini ? seedTip(g, nodeInfo(g, p, ex, index)) : nodeInfo(g, p, ex, index)));
        return td;
      };
      put(row, ex.src.map((_, s) => cell("k", s)), gapCell("td"), ex.src.map((_, s) => cell("v", s)), gapCell("td"), cell("q", -1));
      if (!mini) {
        row.append(gapCell("td"));
        if (hd % NH === NH - 1) {  // the layer's MLP input, beside both of its heads
          const layer = Math.floor(hd / NH), index = nodeIndex(ex, layer, "mlp", -1), td = h("td", { class: "cell mlp", rowspan: NH });
          paintCell(td, ex.mean[index], false, ex.std[index], p.n_kept);
          td.prepend(h("span", { class: "lay", text: `MLP ${layer}` }));
          hover(td, () => nodeInfo(g, p, ex, index));
          row.append(td);
        }
      }
      body.append(row);
    }
    table.append(body);
    const foot = (label, write, cls) => h("tr", { class: cls || null }, h("th", { scope: "row", text: label }), ex.src.map((one) => h("td", { text: write(one) })), gapCell("td"),
                                          ex.src.map((one) => h("td", { text: write(one) })), gapCell("td"), h("td", { text: write([ex.scored, ex.scored_cf]) }),
                                          mini ? null : [gapCell("td"), h("td", { text: write([ex.scored, ex.scored_cf]) })]);
    if (mini) table.append(h("tfoot", null, foot("", (one) => String(one[0]))));
    else table.append(h("tfoot", null, foot("position", (one) => String(one[0])), foot("original", (one) => P.original.tokens[one[0]]),
                                       foot("counterfactual", (one) => (one[1] === one[0] ? "" : one[1] + " ") + P.counterfactual.tokens[one[1]], "cfrow")));
    return table;
  }

  // The joint sets of each layer in one table: rows are the layers, columns K of both heads, V of both heads and K and V of both heads
  // at each kind of source position that has such sets.
  function overviewBoth(g, p, ex, opts) {
    const sets = layerSets(ex), mini = opts.mini || false, places = Object.keys(sets[0] || {}), sel = opts.sel, kinds = ["k", "v", "kv"];
    const table = h("table", { class: "heat over both" + (mini ? " mini" : ""), tabindex: mini ? null : "0", "data-fkey": mini ? null : opts.fkey,
      "aria-label": mini ? null : "The joint sets of each layer: both heads of the layer patched in one run. The arrow keys move the selected set." });
    if (!mini) {
      table.addEventListener("keydown", (event) => {
        const step = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, 0], ArrowDown: [-1, 0] }[event.key];
        if (!step || !sel) return;
        event.preventDefault();
        const at = clamp(places.indexOf(sel.place) * 3 + kinds.indexOf(sel.kind) + step[1], 0, places.length * 3 - 1), place = places[Math.floor(at / 3)];
        opts.pick(clamp(sel.layer + step[0], 0, NL - 1), kinds[at % 3], ex.src.findIndex((one) => one[2] === place));
      });
      if (sel) focusTip(table, "td.cell.sel", () => jointInfo(g, p, ex, sel.joint));
      table.append(h("thead", null,
        h("tr", null, h("th"), places.map((place, i) => [i ? gapCell("th") : null, h("th", { colspan: 3, scope: "colgroup", class: "grp", text: `Both heads, at ${PLACE_NAME[place]}` })])),
        h("tr", null, h("th"), places.map((place, i) => [i ? gapCell("th") : null, h("th", { class: "role" }, swatch("k"), "K"), h("th", { class: "role" }, swatch("v"), "V"), h("th", { class: "role", text: "K and V" })]))));
    }
    const body = h("tbody");
    for (let layer = NL - 1; layer >= 0; layer--) {
      const row = h("tr", null, h("th", { scope: "row", text: mini ? "L" + layer : "Layer " + layer }));
      places.forEach((place, i) => {
        if (i) row.append(gapCell("td"));
        for (const kind of kinds) {
          const joint = sets[layer][place][kind], td = h("td", { class: "cell" + (sel && sel.layer === layer && sel.place === place && sel.kind === kind ? " sel" : "") });
          paintCell(td, joint.mean, mini, joint.std, p.n_kept);
          if (!mini) td.addEventListener("click", () => opts.pick(layer, kind, ex.src.findIndex((one) => one[2] === place)));
          hover(td, () => (mini ? seedTip(g, jointInfo(g, p, ex, joint)) : jointInfo(g, p, ex, joint)));
          row.append(td);
        }
      });
      body.append(row);
    }
    table.append(body);
    if (mini) table.append(h("tfoot", null, h("tr", null, h("th"), places.map((place, i) => [i ? gapCell("td") : null, h("td", { text: "K" }), h("td", { text: "V" }), h("td", { text: "KV" })]))));
    return table;
  }

  function sorter(label, key, sort, set) {  // a column heading that sorts a table: none -> descending -> ascending
    const active = sort.key === key;
    const button = h("button", { type: "button", class: "sortbtn", "aria-label": `${label}: sort ${active && sort.down ? "smallest first" : "largest first"}`,
                                 onclick: () => set({ key, down: active ? !sort.down : true }) }, label, h("span", { "aria-hidden": "true", text: active ? (sort.down ? " \u25BC" : " \u25B2") : " \u25BD" }));
    return h("th", { "aria-sort": active ? (sort.down ? "descending" : "ascending") : "none" }, button);
  }
  const edgeView = { head: "all", kind: "all", sort: { key: "m", down: true } };  // the filter and the order of the table of edges (not in the address)
  function sharesText(g, rates) {
    return rates ? `${g.pair0.gold_original} ${pct(rates[0])} / ${g.pair0.gold_counterfactual} ${pct(rates[1])} / other ${pct(rates[2])}` : "not measured for M1";
  }
  function statCells(g, p, ex, stats) {  // the cells every table of patches shares: the raw measurement, the normalized one, the verdict, the top prediction
    const name = SCORES[state.score].name;
    return [h("td", { text: sg(ex.un.o[0], 1) }), h("td", { class: "after", text: sg(stats.raw, 1) }), h("td", { text: sg(ex.un.c[0], 1) }),
            h("td", { class: "norm", title: `standard error ${plain(stats.error, 3)}` + (stats.near ? `; ${stats.near}: the verdict is not firm` : "") },
              h("b", { text: fm(stats.mean) }), ` \u00B1 ${f2(stats.std)}`, stats.near ? h("span", { class: "nearmark", "aria-label": stats.near, text: " \u2248" }) : null),
            h("td", { class: "t" }, verdictMark(stats.verdict) ? verdictMark(stats.verdict) + " " : "", verdictWords(stats.verdict)),
            h("td", { class: "t", text: sharesText(g, stats.rates) })];
  }
  const statHead = () => [h("th", { text: "Raw, original unpatched" }), h("th", { text: "Raw, after the patch" }), h("th", { text: "Raw, counterfactual unpatched" })];

  function edgeTable(g, p, ex, sel, pick, redraw) {
    const name = SCORES[state.score].name, S = ex.src.length, rows = [];
    for (let hd = 0; hd < HEADS.length; hd++) for (const kind of ["q", "k", "v"]) for (let s = kind === "q" ? -1 : 0; s < (kind === "q" ? 0 : S); s++) {
      const index = nodeIndex(ex, hd, kind, s);
      rows.push({ hd, kind, s, index, order: index, stats: patchStats(p, ex, singlePatch(ex, index)) });
    }
    const shown = rows.filter((row) => (edgeView.head === "all" || HEADS[row.hd] === edgeView.head) && (edgeView.kind === "all" || row.kind === edgeView.kind));
    const value = { m: (row) => row.stats.mean, model: (row) => -row.order }[edgeView.sort.key];
    shown.sort((a, b) => (edgeView.sort.down ? value(b) - value(a) : value(a) - value(b)) || a.order - b.order);
    const chooser = (label, key, options) => h("label", { class: "pickone" }, label + " ",
      h("select", { onchange: (event) => { edgeView[key] = event.target.value; redraw(); } }, options.map(([val, text]) => h("option", { value: val, selected: edgeView[key] === val, text }))));
    const bar = h("div", { class: "tablebar" },
      chooser("Head", "head", [["all", "all heads"], ...HEADS.map((one, hd) => [one, `${one} (${headWords(hd)})`]).reverse()]),
      chooser("Input", "kind", [["all", "K, V and Q"], ["k", "K, the key"], ["v", "V, the value"], ["q", "Q, the query"]]),
      h("button", { type: "button", class: "show", "aria-pressed": String(edgeView.sort.key === "model"), onclick: () => { edgeView.sort = { key: "model", down: true }; redraw(); } }, "In the order of the model"),
      h("button", { type: "button", class: "show", "aria-pressed": String(edgeView.sort.key === "m" && edgeView.sort.down), onclick: () => { edgeView.sort = { key: "m", down: true }; redraw(); } }, "Largest effect first"),
      h("span", { class: "count", text: `${shown.length} of ${rows.length} single patches` }));
    const head = h("tr", null, h("th", { class: "t", text: "Edge in the counterfactual prompt" }), h("th", { class: "t", text: "Edge in the original prompt" }), h("th", { class: "t", text: "Head" }),
                   h("th", { class: "t", text: state.score === "m1" ? "Difference measured" : "Logit difference measured" }), statHead(),
                   sorter(`Normalized ${name}: mean \u00B1 standard deviation`, "m", edgeView.sort, (sort) => { edgeView.sort = sort; redraw(); }),
                   h("th", { class: "t", text: "Verdict" }), h("th", { class: "t", text: "Top prediction after the patch" }));
    const body = h("tbody"), what = measureWords(g, ex);
    for (const row of shown) {
      const edges = edgeLabels(g, ex, row.kind, row.s), current = sel && sel.hd === row.hd && sel.kind === row.kind && sel.s === row.s;
      const tr = h("tr", { class: current ? "current" : null, "aria-selected": current ? "true" : null },
        h("td", { class: "t edge" }, code(edges.counterfactual)), h("td", { class: "t edge" }, code(edges.original)), h("td", { class: "t", text: HEADS[row.hd] }),
        h("td", { class: "t", text: what }), statCells(g, p, ex, row.stats));
      tr.addEventListener("click", () => pick(row.hd, row.kind, row.s));
      body.append(tr);
    }
    const table = h("table", { class: "plain edges" }, h("thead", null, head), body);
    return [bar, h("div", { class: "scroll tall", tabindex: "0", "data-fkey": "edges", role: "region", "aria-label": "The table of single patches; it scrolls." }, table)];
  }

  function smallTable(g, p, ex, caption, first, rows) {  // MLP inputs, joint sets, the receivers of the recursion
    const name = SCORES[state.score].name;
    const head = h("tr", null, first.map((text) => h("th", { class: "t", text })), statHead(), h("th", { text: `Normalized ${name}: mean \u00B1 standard deviation` }),
                   h("th", { class: "t", text: "Verdict" }), h("th", { class: "t", text: "Top prediction after the patch" }));
    return h("div", { class: "scroll" }, h("table", { class: "plain edges" }, h("caption", { text: caption }), h("thead", null, head),
      h("tbody", null, rows.map((row) => h("tr", { class: row.current ? "current" : null }, row.first.map((text) => h("td", { class: "t w2" }, text)), statCells(g, p, ex, patchStats(p, ex, row.patch)))))));
  }
  function receiverWords(g, name) {  // "K of L2H1@5 (query 8)" of the saved files, as the page writes an input
    const o = g.pair0.original.tokens, head = /^([QKV]) of (L\dH\d)@(\d+)(?: \(query (\d+)\))?$/.exec(name), mlp = /^MLP(\d)@(\d+)$/.exec(name);
    if (mlp) return `the input of the Layer ${mlp[1]} MLP at ${o[mlp[2]]}(${mlp[2]})`;
    if (!head) return name;
    const at = Number(head[3]), query = head[4] === undefined ? at : Number(head[4]);
    return `${head[2]} <${o[at]}(${at}).${head[1].toLowerCase()}, ${o[query]}(${query}).z>`;
  }

  // What feeds the selected input (the second level): for a key, the attention score before and after and each sender's part of the
  // change; for any input that was edge-patched, the measurement with one sender's output swapped.
  function feedsCard(g, p, ex, sel) {
    const name = SCORES[state.score].name, card = h("div", { class: "card" }), edges = edgeLabels(g, ex, sel.kind, sel.s);
    card.append(h("h3", { class: "cardtitle", text: `What feeds this input: ${HEADS[sel.hd]} ${edges.original}` }));
    const run = ex.edges[String(sel.index)] || null, edgeOf = new Map((run || []).map((one) => [one[0], one]));
    const counted = Object.values(ex.edges).flat(), reach = counted.filter((one) => one[1] >= DATA.partial).length;
    if (sel.kind !== "k" && !ex.full) { card.append(h("p", { class: "note", text: `At offset ${state.offset} only the single and the joint patches were run: no sender was swapped.` })); return card; }
    if (sel.kind !== "k" && !run) {
      card.append(h("p", { class: "note", text: `No sender was swapped into this input: its patch gives ${fm(ex.mean[sel.index])}, below ${DATA.partial}, and here senders are swapped only into an input that reaches ${DATA.partial}. ` +
        "For a key (a K input), the attention score and each sender's part of its change are shown here whatever its patch gives: select a K input." }));
      return card;
    }
    const table = h("table", { class: "plain feeds" });
    if (sel.kind === "k") {
      const at = sel.hd * ex.src.length + sel.s, score = ex.score[at], parts = ex.parts ? ex.parts[at] : null, change = score[1] - score[0];
      const o = g.pair0.original.tokens, src = ex.src[sel.s];
      card.append(h("p", { class: "kept" }, `The attention score of ${HEADS[sel.hd]} from `, code(`${o[ex.scored]}(${ex.scored})`), " to ", code(`${o[src[0]]}(${src[0]})`), " (before the softmax, mean over the kept pairs): ",
        h("b", { text: sg(score[0], 2) }), " in the original run, ", h("b", { text: sg(score[1], 2) }), ` with the counterfactual's key; the change is ${sg(change, 2)}.`));
      if (!parts) { card.append(h("p", { class: "note", text: `At offset ${state.offset} only the single and the joint patches were run: the senders' parts of this change and the sender swaps exist at offset 0 only.` })); return card; }
      const names = senderNames(Math.floor(sel.hd / NH), src[0] !== src[1]), low = Math.min(0, change, ...parts), high = Math.max(0, change, ...parts), span = high - low || 1;
      const barCell = (value, cls) => {
        const from = (Math.min(0, value) - low) / span, width = Math.abs(value) / span;
        return h("td", { class: "barcell" }, h("span", { class: "bartrack", role: "img", "aria-label": sg(value, 2) }, h("span", { class: "barzero", style: `left: ${(-low / span) * 100}%` }),
          h("span", { class: "bar " + cls, style: `left: ${from * 100}%; width: ${Math.max(width * 100, 0.6)}%` })), h("span", { class: "barvalue", text: sg(value, 2) + (cls === "part" && change ? ` (${Math.round((100 * value) / change) || 0}%)` : "") }));
      };
      table.append(h("thead", null, h("tr", null, h("th", { class: "t", text: "Sender, at the key's position" }), h("th", { class: "t", text: "Its part of the change of the attention score" }),
        h("th", { text: `${name} with this sender's output alone swapped (a sender swap)` }))));
      const body = h("tbody");
      body.append(h("tr", { class: "total" }, h("td", { class: "t", text: "The whole key (all senders)" }), barCell(change, "all"), h("td", { text: `${pm(ex.mean[sel.index], ex.std[sel.index])} (the single patch)` })));
      names.forEach((sender, i) => {
        const edge = edgeOf.get(sender);
        body.append(h("tr", null, h("td", { class: "t", text: SENDER_NAME(sender) }), barCell(parts[i], "part"),
          h("td", { text: edge ? `${pm(edge[1], edge[2])}${markOf(edge[1], edge[2], p.n_kept) ? " " + markOf(edge[1], edge[2], p.n_kept) : ""}` : "not run" })));
      });
      table.append(body);
      card.append(h("div", { class: "scroll" }, table));
      card.append(h("p", { class: "note" }, "In brackets: a sender's part as a share of the whole change. The parts do not add up to the change, because the layer norm in front of the head is not linear. ",
        run ? "" : `No sender was swapped into this key: its single patch gives ${fm(ex.mean[sel.index])}, below ${DATA.partial}. `,
        `${reach} of the ${counted.length} sender swaps into this grid's single inputs reach ${DATA.partial}. One sender alone rarely lifts the score past the softmax, so M2 can stay at 0 although the sender writes a large part of the key. ` +
        "The tracing rule confirmed on 2026-12-23 therefore follows a sender into the shared verb's key when its share is 20% or more; its results are in results/keytrace/keytrace.md and in SUMMARY.md."));
      return card;
    }
    table.append(h("thead", null, h("tr", null, h("th", { class: "t", text: "Sender, at the input's position" }), h("th", { text: `${name} with this sender's output alone swapped (a sender swap): mean \u00B1 standard deviation` }), h("th", { class: "t", text: "Verdict" }))),
      h("tbody", null, run.map((edge) => h("tr", null, h("td", { class: "t", text: SENDER_NAME(edge[0]) }), h("td", { text: pm(edge[1], edge[2]) }), h("td", { class: "t", text: verdictWords(verdictOf(edge[1])) + (nearCut(edge[1], edge[2], p.n_kept) ? " \u2248" : "") })))));
    card.append(h("div", { class: "scroll" }, table), h("p", { class: "note", text: `${reach} of the ${counted.length} sender swaps into this grid's single inputs reach ${DATA.partial}; the recursion follows only those.` }));
    return card;
  }

  function renderPathsControls() {  // built once: the scoring and the mode
    $("#paths-controls").append(
      segmented("Scored with", "score", [{ value: "m2", text: "M2 at the M2 reading position" }, { value: "m1", text: "M1 at the shared verb" }]),
      segmented("Patched", "pp", [{ value: "one", text: "one head" }, { value: "both", text: "both heads of a layer" }]),
      h("button", { type: "button", class: "show", id: "paths-largest", onclick: () => update({ head: null, layer: null, route: null }) }, "Select the largest patch"));
  }

  function renderPaths(g) {
    const body = $("#paths-body"), across = $("#paths-across");
    $("#paths-context").replaceChildren(...contextText().flat());
    body.replaceChildren(); across.replaceChildren();
    const p = followOf("paths", state), name = SCORES[state.score].name;
    renderPathsAcross(across);
    let why = followMissing(g, p, "paths.json", "path patching");
    if (!why && state.score === "m1" && !p.m1.reported) why = `M1 is not reported for ${g.contrast}: ${p.m1.why}. So there is no path patching scored with M1 for this contrast; choose "M2 at the M2 reading position".`;
    const ex = why ? null : exOf(p);
    if (!why && !ex) why = `The path patching scored with ${name} was not run for this grid.`;
    if (why) { body.append(blankNote(why)); return; }
    const one = state.pp === "one", S = ex.src.length, o = g.pair0.original.tokens, c = g.pair0.counterfactual.tokens;
    const sel = one ? ppOne(ex) : ppBoth(ex);
    const pickOne = (hd, kind, s) => update({ pp: "one", head: HEADS[hd], route: routeText(ex, kind, s) });
    const pickBoth = (layer, kind, s) => update({ pp: "both", layer, route: routeText(ex, kind, s) });
    const unit = `${name} = ${measureWords(g, ex)}, scaled so that 0 = the original's value (raw mean ${sg(ex.un.o[0], 1)}) and 1 = the counterfactual's (${sg(ex.un.c[0], 1)}, read at its position ${ex.scored_cf})`;

    // every head at once
    const over = h("div", { class: "card" }, h("h3", { class: "cardtitle", text: one ? "Every head at once: each cell is one input of one head replaced alone" : "Every layer at once: each cell is both heads of a layer patched in one run" }),
      h("p", { class: "kept" }, h("b", { text: p.kept_text }), ` (the kept pairs). Each cell: the mean of ${unit}. \u25C6 carries (at least ${DATA.carries}), \u25C7 partial (at least ${DATA.partial}), \u2248 within two standard errors of a cut-off. Click a cell, or use the arrow keys, to draw it below.`));
    if (!one && !sel) over.append(h("p", { class: "note", text: "This exploration has no joint set of one layer." }));
    else over.append(h("div", { class: "scroll" }, one ? overviewOne(g, p, ex, { sel, pick: pickOne, fkey: "over" }) : overviewBoth(g, p, ex, { sel, pick: pickBoth, fkey: "over" })));
    if (!one) over.append(h("p", { class: "note", text: "A set of one layer replaces the same input of both heads of the layer in one run. Single patches do not add up: in about a third of the K or V sets that reach " + DATA.partial + " at offset 0, neither head reaches it alone. The sets over all layers are in the table of joint sets below." }));
    body.append(over);
    if (!sel) return;

    // the picture
    const columns = routeColumns(g, p, ex), qTok = `${o[ex.scored]}(${ex.scored})`;
    const pictureCard = h("div", { class: "card" }), host = h("div", { class: "scroll" });
    body.append(pictureCard);  // in the page before its picture is drawn: the picture takes the card's width
    const stubs = columns.filter((col) => col.type === "stub"), whys = new Set(stubs.map((col) => col.why));
    const keys = h("ul", { class: "keys" },
      h("li", null, swatch("v"), "v, the value: what the head copies from a position"), h("li", null, swatch("k"), "k, the key: how much the head attends to a position"),
      h("li", null, swatch("q"), "q, the query: one vector at the query, used with every key"),
      h("li", { text: `number on a line: mean of ${name} after that one patch; a thicker line is a larger mean; \u25C6 carries, \u25C7 partial, \u2248 near a cut-off` }),
      h("li", null, h("span", { class: "sw stubkey" }), "grey stub: a position that is not patched"));
    let selectedLine;
    if (one) {
      const edges = edgeLabels(g, ex, sel.kind, sel.s), stats = patchStats(p, ex, singlePatch(ex, sel.index));
      pictureCard.append(h("div", { class: "cardhead" }, h("h3", { class: "cardtitle", text: `${HEADS[sel.hd]} (${headWords(sel.hd)}), read from ${qTok}: each of its inputs replaced alone by the counterfactual's` }), keys), host);
      const order = [...ex.src.map((_, s) => ["k", s]), ...ex.src.map((_, s) => ["v", s]), ["q", -1]];
      drawRoutes(host, { columns, rows: ex.src.map((_, s) => s), key: "routes", selected: sel, queryRole: state.score === "m1" ? "query: the shared verb" : "query: M2 reading position",
        value: (kind, s) => { const index = nodeIndex(ex, sel.hd, kind, s); return { mean: ex.mean[index], std: ex.std[index], n: p.n_kept }; }, pick: (kind, s) => pickOne(sel.hd, kind, s), tip: (kind, s) => nodeInfo(g, p, ex, nodeIndex(ex, sel.hd, kind, s)),
        move: (step) => { const at = order.findIndex(([kind, s]) => kind === sel.kind && s === sel.s), next = order[clamp(at + step, 0, order.length - 1)]; pickOne(sel.hd, next[0], next[1]); },
        measure: `${name}: ${measureWords(g, ex).replace(/, at position \d+$| at position \d+$/, "")}, read here`, zLabel: [`${HEADS[sel.hd]}: its`, "output z here"],
        label: `One box per position. Every K, V and Q input of ${HEADS[sel.hd]} is a route into its output at position ${ex.scored}, labelled with the mean of ${name} after that one patch.` });
      selectedLine = [h("b", { text: "Selected: " }), code(edges.counterfactual), " copied into ", code(edges.original), ` of ${HEADS[sel.hd]}: ${name} ${pm(stats.mean, stats.std)}, ${verdictWords(stats.verdict)}` +
        (stats.near ? ` (${stats.near}: not a firm verdict)` : "") + `; raw ${sg(ex.un.o[0], 1)} before, ${sg(stats.raw, 1)} after` + (stats.rates ? `; top prediction ${sharesText(g, stats.rates)}.` : ".") +
        (sel.auto ? " This is the largest single K, V or Q patch of the grid." : "")];
    } else {
      const stats = patchStats(p, ex, sel.joint), places = Object.keys(sel.sets[sel.layer]);
      const sources = ex.src.map((one, s) => s).filter((s) => places.includes(ex.src[s][2]));
      pictureCard.append(h("div", { class: "cardhead" }, h("h3", { class: "cardtitle", text: `Both heads of Layer ${sel.layer}, read from ${qTok}: the same input of the two heads replaced in one run` }), keys), host);
      const order = sources.flatMap((s) => [["k", s], ["v", s], ["kv", s]]);
      drawRoutes(host, { columns, rows: sources, key: "routes", selected: sel, queryRole: state.score === "m1" ? "query: the shared verb" : "query: M2 reading position",
        value: (kind, s) => (kind === "q" ? null : { ...sel.sets[sel.layer][ex.src[s][2]][kind], n: p.n_kept }), third: (s) => ({ ...sel.sets[sel.layer][ex.src[s][2]].kv, n_kept: p.n_kept }),
        pick: (kind, s) => pickBoth(sel.layer, kind, s), tip: (kind, s) => jointInfo(g, p, ex, sel.sets[sel.layer][ex.src[s][2]][kind]),
        move: (step) => { const at = order.findIndex(([kind, s]) => kind === sel.kind && s === sel.s), next = order[clamp(at + step, 0, order.length - 1)]; pickBoth(sel.layer, next[0], next[1]); },
        measure: `${name}: ${measureWords(g, ex).replace(/, at position \d+$| at position \d+$/, "")}, read here`, zLabel: [`both heads of`, `Layer ${sel.layer}: z here`],
        label: `One box per position. The K and the V inputs of both heads of Layer ${sel.layer} at ${places.map((place) => PLACE_NAME[place]).join(" and at ")} are routes, labelled with the mean of ${name} after that joint patch.` });
      selectedLine = [h("b", { text: "Selected: " }), `${jointName(sel.joint.tag)} (${sel.joint.n} inputs in one run): ${name} ${pm(stats.mean, stats.std)}, ${verdictWords(stats.verdict)}` +
        (stats.near ? ` (${stats.near}: not a firm verdict)` : "") + `; raw ${sg(ex.un.o[0], 1)} before, ${sg(stats.raw, 1)} after` + (stats.rates ? `; top prediction ${sharesText(g, stats.rates)}.` : ".") +
        (sel.auto ? " This is the largest joint set of one layer in the grid." : "") + " A grey outline is an input that has no joint set of one layer."];
    }
    const reasons = [whys.has("same") ? "before the swapped word the two runs are identical, so there is nothing to copy" : null,
                     whys.has("differ") ? "the head-initial words after the shared verb are different words in the two sentences" : null,
                     whys.has("alone") ? "a word that only one of the two sentences has at that place has no aligned position (dashed stub)" : null].filter(Boolean);
    pictureCard.append(h("p", { class: "note context" }, selectedLine),
      h("p", { class: "note context", text: `A row of the query box is one term of the head's output: the pair (k q) sets the weight on a position, and v is what is copied from it; the rows are summed and written through W_O. ` +
        (stubs.length ? `Stubs are not patched: ${reasons.join("; ")}. ` : "") + `The words are those of pair 0${g.pair0.kept ? "" : ", which is not one of the kept pairs"}; every number is a mean over the kept pairs.` +
        (state.offset ? ` At offset ${state.offset} every position the model sees is ${state.offset} higher; the picture numbers positions from 0.` : "") }));

    // what feeds the selected input
    if (one) body.append(feedsCard(g, p, ex, sel));

    // the table of edges, the MLP inputs, the joint sets, the receivers of the recursion
    const tableCard = h("div", { class: "card" }, h("h3", { class: "cardtitle", text: "Every single patch as an edge: one row per K, V or Q input of every head" }),
      h("p", { class: "kept", text: `The raw columns are the mean over the kept pairs of ${measureWords(g, ex)} (the unpatched counterfactual: at its own position ${ex.scored_cf}). The words are those of pair 0; each pair is measured with its own. Normalized ${name}: 0 = the original's value, 1 = the counterfactual's. ` +
        "The number after \u00B1 is the standard deviation over the kept pairs; hover it for the standard error. \u2248 marks a mean within two standard errors of a cut-off. Two edges can read the same: the label names a token and a position, and the vectors differ because an earlier word differs. " +
        "A V patch is scaled by the original run's attention weight on that position: where the weight is near 0, a value of 0.00 is not a test of the value (the weights are in the Attention section). Click a row to draw it above." }));
    const tableHost = h("div");
    const drawTable = () => { tableHost.replaceChildren(...edgeTable(g, p, ex, one ? sel : null, pickOne, drawTable)); markScrollers(); };
    tableHost.replaceChildren(...edgeTable(g, p, ex, one ? sel : null, pickOne, drawTable));
    tableCard.append(tableHost);
    body.append(tableCard);

    const qc = `${c[ex.scored_cf]}(${ex.scored_cf})`;
    const mlpRows = Array.from({ length: NL }, (_, i) => NL - 1 - i).map((layer) => ({ patch: singlePatch(ex, nodeIndex(ex, layer, "mlp", -1)),
      first: [`The input of the Layer ${layer} MLP at ${qTok}`, `replaced by its input at ${qc} of the counterfactual`] }));
    const jointRows = ex.joints.map((joint) => ({ patch: joint, first: [jointName(joint.tag), String(joint.n)], current: !one && sel.joint.index === ex.joints.indexOf(joint) }));
    const smallCard = h("div", { class: "card" },
      smallTable(g, p, ex, "The MLP inputs at the query. The input of a layer's MLP is the stream at the query after that layer's heads; the last one is nearly the whole final stream, so a large value says that the decision has arrived at the query, not through what.",
                 ["Input", "Patch"], mlpRows),
      smallTable(g, p, ex, "The joint sets: several inputs replaced in one run, because single patches do not add up.", ["Joint set", "Inputs replaced"], jointRows));
    if (ex.more.length) {
      const moreRows = ex.more.map((one) => ({ patch: one, first: [receiverWords(g, `${one.kind === "mlp" ? "MLP" + one.layer + "@" + one.pos : `${one.kind.toUpperCase()} of L${one.layer}H${one.head}@${one.pos} (query ${one.query})`}`),
        `${SENDER_NAME(one.via[0])} into ${receiverWords(g, one.via[1])}`] }));
      const details = h("details", null, h("summary", { text: `The ${ex.more.length} further inputs that the recursion reached (Experiment 4's rule, from a sender swap of at least ${DATA.partial})` }),
        smallTable(g, p, ex, "Each is a single patch, scored as every other patch of this exploration. An input at a position before the swapped word is 0 by construction: the two runs are identical there.", ["Input", "Reached through the sender swap"], moreRows));
      smallCard.append(details);
    } else if (ex.full) smallCard.append(h("p", { class: "note", text: `The recursion reached no further input in this exploration: no sender swap of a head or an MLP reaches ${DATA.partial}.` }));
    else smallCard.append(h("p", { class: "note", text: `At offset ${state.offset} only the single and the joint patches were run: no sender swap and no recursion.` }));
    body.append(smallCard);
  }

  // The same exploration in every seed, as small tables; a click selects the seed.
  function seedPanels(host, columnsOf, draw) {
    const records = DATA.seed_list.map((seed) => draw.record(seed)), count = Math.max(1, records.length);
    const columns = Math.max(1, ...records.map((record) => (record && record.reported ? columnsOf(record) : 0)));
    const width = clamp(Math.floor((host.clientWidth - 12 - count * 44 - (count - 1) * 14) / (count * columns)) - 1, 9, 27);
    const row = h("div", { class: "multrow follow" + (width < 15 ? " bare" : width < 20 ? " tiny" : width < 24 ? " narrow" : "") });
    row.style.setProperty("--mini-w", width + "px");
    DATA.seed_list.forEach((seed, index) => {
      const record = records[index];
      const button = h("button", { type: "button", class: "mult", "aria-pressed": String(seed === state.seed), onclick: () => update({ seed }) },
                       h("span", { class: "mtitle" }, `Seed ${seed}`, record ? h("small", { text: record.kept_text.replace(" pairs translated", " kept") }) : null));
      if (!record) button.append(h("span", { class: "mblank", text: "not run" }));
      else if (!record.reported) button.append(h("span", { class: "mblank hatched", text: record.kept_text }));
      else button.append(draw.panel(seed, record, width < 15) || h("span", { class: "mblank hatched", text: draw.none }));
      row.append(button);
    });
    host.append(row);
    return width;
  }
  function renderPathsAcross(host) {
    const one = state.pp === "one", name = SCORES[state.score].name;
    const width = seedPanels(host, (p) => { const ex = exOf(p); return !ex ? 0 : one ? 2 * ex.src.length + 3 : 3 * Object.keys(layerSets(ex)[0] || {}).length + 1; }, {
      record: (seed) => followOf("paths", { ...state, seed }),
      none: `${name} is not reported for this contrast`,
      panel: (seed, p, bare) => {
        const ex = exOf(p), g = gridOf({ ...state, seed });
        if (!ex || !g) return null;
        const table = one ? overviewOne(g, p, ex, { mini: bare ? "bare" : true }) : overviewBoth(g, p, ex, { mini: bare ? "bare" : true });
        return table;
      } });
    host.append(h("p", { class: "context", style: "margin: 4px 0 0", text: (one ? "Rows: the heads, Layer 3 head 1 at the top. Columns: K at each source position, V at each source position, Q; the numbers under them are the positions. " :
      "Rows: the layers. Columns: K, V, and K and V of both heads, per kind of source position. ") + `Colour: the mean of ${name}, on the scale of the page` + (width < 15 ? "; the cells are too narrow for their numbers here, hover one for them" : "; a leading zero is left out") +
      ". A hatched panel is a grid that is not reported, with its kept count. Click a panel to select that seed." }));
  }

  // ------------------------------------------------------------------------------------------------------------------
  // attention: the weights of every head from the M2 reading position in eight runs, and from the shared verb
  // ------------------------------------------------------------------------------------------------------------------

  // The weights [head][position] of one run. An intervened run holds only the heads above its patched site: the others are the original run's.
  function attRun(a, key) {
    const run = a.runs.find((one) => one.key === key), base = a.runs[0];
    const rowsOf = (what) => HEADS.map((_, hd) => { const at = run.layers.indexOf(Math.floor(hd / NH)); return at < 0 ? base[what][hd] : run[what][at * NH + (hd % NH)]; });
    return { key, query: run.query, m2: run.m2, mean: rowsOf("mean"), std: rowsOf("std"), counterfactual: key === "counterfactual" };
  }
  const runInfo = (key) => DATA.attention_runs.find((one) => one.key === key);
  const weightText = (value) => fixed(Math.abs(value), 2).replace(/^0\./, ".").replace(/^1\.00$/, "1.0");
  function runM2(g, a, key) {  // M2 of a run at the original's M2 reading position, in words
    if (key === "original") return "M2 0 by definition";
    if (key === "counterfactual") return "M2 1 by definition";
    const m2 = a.runs.find((one) => one.key === key).m2;
    return `M2 ${fm(m2[0])} \u00B1 ${f2(m2[1])}${markOf(m2[0], m2[1], a.n_kept) ? " " + markOf(m2[0], m2[1], a.n_kept) : ""}`;
  }

  // A heat map of heads by positions: the weights of one run from one query. tokens: the run's own; other: the other sentence's (or null).
  function weightTable(g, table, tokens, query, opts) {
    const L = g.layout, columns = Math.max(query + 1, opts.other ? opts.otherQuery + 1 : 0);
    const role = (p) => (p === L.swap ? "swapped word" : p === L.verb ? (p === query ? "shared verb, query" : "shared verb") : p === query ? "query" : "");
    const out = h("table", { class: "heat weights", "aria-label": opts.label });
    out.append(h("thead", null, h("tr", null, h("th"), Array.from({ length: columns }, (_, p) => h("th", { scope: "col", class: "role", text: p <= query ? role(p) : "" })))));
    const body = h("tbody");
    for (let hd = HEADS.length - 1; hd >= 0; hd--) {
      const row = h("tr", null, h("th", { scope: "row", text: HEADS[hd] }));
      for (let p = 0; p < columns; p++) {
        if (p > query) { row.append(h("td", { class: "nocell" })); continue; }
        const mean = table.mean[hd][p], td = h("td", { class: "cell" + (p === L.swap || p === L.verb ? " keycol" : ""), text: weightText(mean) });
        paint(td, mean);
        hover(td, () => ({ title: `${HEADS[hd]}: weight from position ${query} on position ${p}`, sub: `${opts.run}: ${tokens[query]}(${query}) attends to ${tokens[p]}(${p}) (pair 0's words)`,
                           rows: [["Weight", `${fixed(mean, 3)} \u00B1 ${fixed(table.std[hd][p], 3)}`], ["\u2003standard error", fixed(table.std[hd][p] / Math.sqrt(opts.n), 3)]], foot: opts.foot }));
        row.append(td);
      }
      body.append(row);
    }
    const key = (p) => (p === L.swap || p === L.verb ? "key" : null);
    const foot = [h("tr", null, h("th", { scope: "row", text: "position" }), Array.from({ length: columns }, (_, p) => h("td", { class: key(p), text: String(p) }))),
                  h("tr", { class: opts.counterfactual ? "cfrow" : null }, h("th", { scope: "row", text: opts.name }), Array.from({ length: columns }, (_, p) => h("td", { class: key(p), text: p <= query ? tokens[p] : "" })))];
    if (opts.other) foot.push(h("tr", { class: "otherrow" + (opts.counterfactual ? "" : " cfrow") }, h("th", { scope: "row", text: opts.otherName }),
                                Array.from({ length: columns }, (_, p) => h("td", { class: key(p), text: p <= opts.otherQuery ? opts.other[p] : "" }))));
    out.append(body, h("tfoot", null, foot));
    return h("div", { class: "scroll" }, out);
  }

  // Before and after, as arcs: for the heads of layers 2 and 3, the weight from the query on the swapped word and on the shared verb,
  // in the original run, one intervened run and the counterfactual run.
  function drawArcs(host, g, a, patched) {
    const L = g.layout, P = g.pair0, keys = ["original", patched, "counterfactual"], runs = keys.map((key) => attRun(a, key));
    const tokens = runs.map((run) => (run.counterfactual ? P.counterfactual.tokens : P.original.tokens).slice(0, run.query + 1));
    const gutter = 40, gapX = 26, available = Math.max(600, host.clientWidth), panelW = Math.floor((available - 2 * gapX) / 3);
    // three panels side by side: the columns are as narrow as that takes, and the words stand upright where they must
    const longest = Math.max(...tokens.map((one) => one.length)), cw = clamp(Math.floor((panelW - gutter - PAD) / longest), 19, 44);
    const widest = widestWord(tokens), upright = widest + 8 > cw - 2, geo = { cw, upright, tokH: upright ? Math.ceil(widest) + 12 : 22 };
    const heads = [];
    for (let hd = HEADS.length - 1; hd >= 2 * NH; hd--) heads.push(hd);  // layers 2 and 3, Layer 3 head 1 at the top
    const rowH = 60, top = 34, yRows = (r) => top + r * rowH + rowH - 6, yTokens = top + heads.length * rowH + 4;
    const W = 3 * (gutter + longest * cw + PAD) + 2 * gapX, H = yTokens + geo.tokH + 43;
    const svg = s("svg", { class: "fig arcs", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `For the heads of layers 2 and 3: the attention weight from the query on the swapped word and on the shared verb, in the original run, with the ${runInfo(patched).label}, and in the counterfactual run. The table of every head above holds these numbers run by run, and the row of small tables across the seeds below holds them together.` });
    const text = (x, y, str, cls, anchor) => svg.appendChild(s("text", { x, y, class: cls, "text-anchor": anchor || null, text: str }));
    runs.forEach((run, j) => {
      const left = j * (gutter + longest * cw + PAD + gapX), x0 = (p) => left + gutter + p * cw, xc = (p) => x0(p) + cw / 2, info = runInfo(run.key);
      const title = run.key === "original" ? `Original run (${g.original})` : run.counterfactual ? `Counterfactual run (${g.counterfactual})` : `Original run with the ${info.label}`;
      text(left, 11, title, "title");
      text(left, 25, runM2(g, a, run.key) + (run.m2 ? `, ${verdictWords(verdictOf(run.m2[0]))}${nearCut(run.m2[0], run.m2[1], a.n_kept) ? ", near a cut-off" : ""}` : ""), "dim small");
      heads.forEach((hd, r) => {
        const yb = yRows(r);
        text(left + gutter - 6, yb + 1, HEADS[hd], "dim small", "end");
        svg.append(s("path", { class: "rule", d: `M${x0(0)},${yb + 3.5} H${x0(run.query + 1)}` }));
        for (let p = 0; p <= run.query; p++) svg.append(s("circle", { class: p === L.swap || p === L.verb || p === run.query ? "arcdot key" : "arcdot", cx: xc(p), cy: yb + 3.5, r: p === L.swap || p === L.verb || p === run.query ? 2.6 : 1.4 }));
        [L.swap, L.verb].forEach((target, k) => {
          // the arc to the swapped word is the outer one, with its number above it; the arc to the shared verb is inside it, with its number under its top
          const weight = run.mean[hd][target], from = xc(run.query), to = xc(target), mid = (from + to) / 2;
          const height = (rowH - 18) * (k === 0 ? 1 : clamp((from - to) / (from - xc(L.swap)), 0.35, 0.62));
          const arc = s("path", { class: "arcw" + (weight < 0.02 ? " faint" : ""), d: `M${from},${yb} Q${mid},${yb - 2 * height} ${to},${yb}`, "stroke-width": 0.8 + 5 * clamp(weight, 0, 1) });
          const label = s("text", { class: "arcl halo" + (weight < 0.02 ? " faint" : ""), x: mid, y: k === 0 ? yb - height - 4 : yb - height + 13, "text-anchor": "middle", text: weightText(weight) });
          const tipOf = () => ({ title: `${HEADS[hd]}: weight on ${target === L.swap ? "the swapped word" : "the shared verb"}`, sub: `${title}: from ${tokens[j][run.query]}(${run.query}) to ${tokens[j][target]}(${target}) (pair 0's words)`,
                                 rows: [["Weight", `${fixed(weight, 3)} \u00B1 ${fixed(run.std[hd][target], 3)}`], ["This run", runM2(g, a, run.key)]], foot: a.kept_text });
          const hit = s("path", { class: "archit", d: arc.getAttribute("d") });  // a thin arc is hard to point at
          hover(hit, tipOf); hover(label, tipOf);
          svg.append(arc, hit, label);
        });
      });
      drawTokens(svg, tokens[j], run.counterfactual ? "c" : "o", x0, yTokens, geo, (p) => p === L.swap || p === L.verb);
      tokens[j].forEach((token, p) => text(xc(p), yTokens + geo.tokH + 11, String(p), "dim small", "middle"));
      const marks = [[L.swap, "swapped"], [L.verb, "shared verb"], [run.query, "query"]];
      marks.forEach(([p, word], k) => text(k === 0 ? x0(p + 1) - 2 : k === 1 ? x0(p) + 2 : xc(p), yTokens + geo.tokH + 24, word, "small dim", k === 0 ? "end" : k === 1 ? "start" : "middle"));
      if (info.word) text(xc(info.word === "shared verb" ? L.verb : L.swap), yTokens + geo.tokH + 37, `patched here, after ${info.site}`, "small strong", "middle");
    });
    host.append(svg);
  }

  // Key against value at the shared verb: the joint sets of the layer where they are largest, as a picture; every layer in a table.
  function keyValueCard(g, p, a) {
    const card = h("div", { class: "card" }), ex = p && p.reported ? p.m2 : null;
    card.append(h("h3", { class: "cardtitle", text: "Key against value at the shared verb (path patching scored with M2, both heads of a layer in one run)" }));
    if (!ex) { card.append(blankNote(p ? `Not reported: ${p.kept_text}.` : "The path patching has not been run for this grid.")); return card; }
    const sets = layerSets(ex), verb = ex.src.findIndex((one) => one[2] === "verb"), L = g.layout, o = g.pair0.original.tokens;
    let layer = 0;
    for (let l = 0; l < NL; l++) if (Math.max(sets[l].verb.k.mean, sets[l].verb.v.mean, sets[l].verb.kv.mean) > Math.max(sets[layer].verb.k.mean, sets[layer].verb.v.mean, sets[layer].verb.kv.mean)) layer = l;
    const host = h("div", { class: "scroll" }), flex = h("div", { class: "kvrow" }, host);
    const columns = routeColumns(g, p, ex, "m2").filter((col) => col.type === "query" || col.s === verb);
    drawRoutes(host, { columns, rows: [verb], key: "kv", width: 560, selected: null, queryRole: "query: M2 reading position",
      value: (kind) => (kind === "q" ? null : { ...sets[layer].verb[kind], n: p.n_kept }), third: () => ({ ...sets[layer].verb.kv, n_kept: p.n_kept }), pick: () => {}, tip: (kind) => jointInfo(g, p, ex, sets[layer].verb[kind]),
      measure: `M2: logit(${g.pair0.swapped_verb}) ${MINUS} logit(${g.pair0.shared_verb}), read here`, zLabel: ["both heads of", `Layer ${layer}: z here`],
      label: `The shared verb's box and the query box: the K route and the V route of both heads of Layer ${layer}, each labelled with the mean of M2 after that joint patch.` });
    const original = a && a.reported ? attRun(a, "original") : null, counter = a && a.reported ? attRun(a, "counterfactual") : null;
    const table = h("table", { class: "plain kv" }, h("thead", null, h("tr", null, h("th", { class: "t", text: "Both heads of" }), h("th", { text: "K at the shared verb: M2" }), h("th", { text: "V at the shared verb: M2" }),
      h("th", { text: "K and V: M2" }), h("th", { text: "Weight on the shared verb, original run (head 0, head 1)" }), h("th", { text: "Weight on the shared verb, counterfactual run (head 0, head 1)" }))));
    const body = h("tbody");
    for (let l = NL - 1; l >= 0; l--) {
      const one = sets[l].verb, value = (joint) => h("td", { title: `standard error ${plain(joint.std / Math.sqrt(p.n_kept), 3)}` }, h("b", { text: fm(joint.mean) }), ` \u00B1 ${f2(joint.std)}${markOf(joint.mean, joint.std, p.n_kept) ? " " + markOf(joint.mean, joint.std, p.n_kept) : ""}`);
      const weights = (run) => (run ? [0, 1].map((head) => fixed(run.mean[l * NH + head][L.verb], 2)).join(", ") : "n/a");
      body.append(h("tr", { class: l === layer ? "current" : null }, h("td", { class: "t", text: `Layer ${l}` + (l === layer ? " (drawn)" : "") }), value(one.k), value(one.v), value(one.kv), h("td", { text: weights(original) }), h("td", { text: weights(counter) })));
    }
    table.append(body);
    flex.append(h("div", { class: "scroll" }, table));
    card.append(flex, h("p", { class: "note context", text: `Drawn: Layer ${layer}, the layer whose joint patch at the shared verb (${o[L.verb]}, position ${L.verb}) is largest. A value is copied in proportion to the attention weight: ` +
      "where the original run puts almost no weight on the shared verb, a patch of its value can do almost nothing by construction, whatever the value holds. " +
      (original ? `Here the original's largest weight on the shared verb in Layer ${layer} is ${fixed(Math.max(...[0, 1].map((head) => original.mean[layer * NH + head][L.verb])), 2)}` +
        (Math.max(...[0, 1].map((head) => original.mean[layer * NH + head][L.verb])) < 0.1 ? ": the value is not tested." : ": the value is tested.") : "") }));
    return card;
  }

  function renderAttention(g) {
    const body = $("#attention-body"), across = $("#attention-across");
    $("#attention-context").replaceChildren(...contextText().flat());
    body.replaceChildren(); across.replaceChildren();
    const a = followOf("attention", state), p = followOf("paths", state);
    const patched = runInfo(state.run).word ? state.run : DATA.default_run;
    renderAttentionAcross(across, patched);
    const why = followMissing(g, a, "attention.json", "attention tables");
    if (why) { body.append(blankNote(why)); return; }
    const P = g.pair0, L = g.layout, run = attRun(a, state.run), cf = run.counterfactual;
    const tokens = cf ? P.counterfactual.tokens : P.original.tokens, other = cf ? P.original.tokens : P.counterfactual.tokens, otherQuery = cf ? L.read : L.read_counterfactual;

    // every head, one run
    const picker = h("div", { class: "seg wrap", role: "group", "aria-label": "Run" }, DATA.attention_runs.map((one) =>
      h("button", { type: "button", "aria-pressed": String(one.key === state.run), "data-fkey": "run-" + one.key, onclick: () => update({ run: one.key }) },
        one.word ? `${one.word} patched after ${one.site}` : one.key, h("small", { text: runM2(g, a, one.key) }))));
    const info = runInfo(state.run);
    const card = h("div", { class: "card" }, h("h3", { class: "cardtitle", text: "Every head at once: the attention weights from the M2 reading position, in one run" }),
      h("div", { class: "pick runpick" }, h("p", { class: "pick-label", text: "Run" }), picker),
      h("p", { class: "kept" }, h("b", { text: a.kept_text }), ` (the kept pairs). Shown: ${info.word ? `the original run with the counterfactual's residual stream written at the ${info.word} (position ${info.word === "shared verb" ? L.verb : L.swap}) after ${info.site}` : `the ${state.run} run, unpatched`}; ` +
        `the query is ${tokens[run.query]} at position ${run.query}, the M2 reading position of the ${cf ? g.counterfactual : g.original}. ${runM2(g, a, state.run)}` + (run.m2 ? ` (${verdictWords(verdictOf(run.m2[0]))}; top prediction ${sharesText(g, run.m2[2].map((count) => count / a.n_kept))})` : "") +
        ". Each cell: the mean weight of a head from the query on a position; a row sums to 1."),
      weightTable(g, run, tokens, run.query, { n: a.n_kept, run: info.label, name: cf ? "counterfactual" : "original", counterfactual: cf, other, otherQuery, otherName: cf ? "original" : "counterfactual", foot: a.kept_text,
        label: `Attention weights from the M2 reading position, ${info.label}: rows are the heads, columns the positions.` }),
      h("p", { class: "note context", text: "A leading zero is left out (.97 is 0.97). The colour is the weight on the scale of the page, 0 to 1. Under the columns are the tokens of the run that is shown and, below them, those of the other sentence at its own positions, which the run does not read. " +
        (info.word ? `A patch after ${info.site} can change only the heads above it: the rows of the layers up to ${info.site} are those of the original run.` : "") }));
    body.append(card);

    // before and after, as arcs
    const arcs = h("div", { class: "card" }, h("h3", { class: "cardtitle", text: "Before and after: where the heads of layers 2 and 3 attend from the M2 reading position" }),
      h("p", { class: "kept", text: `Each arc is a weight from the query on the swapped word (position ${L.swap}) or on the shared verb (position ${L.verb}); its thickness and its number are the mean weight over the kept pairs. ` +
        `Left the original run, right the counterfactual run, between them the original run with the ${runInfo(patched).label}` + (patched !== state.run ? " (an unpatched run is selected above, so the default patched run is drawn)" : "") + "." }));
    const arcHost = h("div", { class: "scroll" });
    arcs.append(arcHost);
    body.append(arcs);
    drawArcs(arcHost, g, a, patched);
    arcs.append(h("p", { class: "note context", text: "A weight says where a head looks. It does not say what the head copies from there, or whether the model uses it; the path patching is for that." }));

    // key against value
    body.append(keyValueCard(g, p, a));

    // from the shared verb
    const verbCard = h("div", { class: "card" }, h("h3", { class: "cardtitle", text: `The attention weights from the shared verb (${P.shared_verb}, position ${L.verb}), every head` }),
      h("p", { class: "kept", text: "The same word at the same position in both sentences, read in each unpatched run. Each cell: the mean weight of a head from the shared verb on a position." }));
    const pairRow = h("div", { class: "gridrow" });
    for (const key of ["original", "counterfactual"]) {
      const isCf = key === "counterfactual", toks = isCf ? P.counterfactual.tokens : P.original.tokens;
      pairRow.append(h("div", { class: "gridpanel" }, h("h4", null, isCf ? `Counterfactual run` : `Original run`, h("small", { text: isCf ? g.counterfactual : g.original })),
        weightTable(g, a.verb[key], toks, L.verb, { n: a.n_kept, run: `${key} run, unpatched`, name: key, counterfactual: isCf, foot: a.kept_text, label: `Attention weights from the shared verb in the ${key} run.` })));
    }
    verbCard.append(pairRow);
    body.append(verbCard);
  }

  function renderAttentionAcross(host, patched) {
    const keys = ["original", patched, "counterfactual"];
    seedPanels(host, () => 7, {
      record: (seed) => followOf("attention", { ...state, seed }),
      none: "not reported",
      panel: (seed, a, bare) => {
        const g = gridOf({ ...state, seed });
        if (!g) return null;
        const L = g.layout, runs = keys.map((key) => attRun(a, key)), table = h("table", { class: "heat mini over" }), body = h("tbody");
        table.append(h("thead", null, h("tr", null, h("th"), ["orig.", "patched", "c.f."].map((word, j) => [j ? gapCell("th") : null, h("th", { colspan: 2, class: "grp", text: word })]))));
        for (let hd = HEADS.length - 1; hd >= 0; hd--) {
          const row = h("tr", null, h("th", { scope: "row", text: HEADS[hd] }));
          runs.forEach((run, j) => {
            if (j) row.append(gapCell("td"));
            for (const target of [L.swap, L.verb]) {
              const mean = run.mean[hd][target], td = h("td", { class: "cell", text: bare ? "" : weightText(mean) });
              paint(td, mean);
              hover(td, () => ({ title: `Seed ${seed}, ${HEADS[hd]}: weight on ${target === L.swap ? "the swapped word" : "the shared verb"}`, sub: runInfo(keys[j]).label,
                                 rows: [["Weight", `${fixed(mean, 3)} \u00B1 ${fixed(run.std[hd][target], 3)}`], ["This run", runM2(g, a, keys[j])]], foot: a.kept_text }));
              row.append(td);
            }
          });
          body.append(row);
        }
        table.append(body, h("tfoot", null, h("tr", null, h("th"), runs.map((run, j) => [j ? gapCell("td") : null, h("td", { text: "sw" }), h("td", { text: "vb" })]))));
        return table;
      } });
    host.append(h("p", { class: "context", style: "margin: 4px 0 0", text: `Per seed and head: the weight from the M2 reading position on the swapped word (sw) and on the shared verb (vb), in the original run, in the original run with the ${runInfo(patched).label}, and in the counterfactual run (c.f.). ` +
      "Colour: the weight, on the scale of the page. A hatched panel is a grid that is not reported, with its kept count. Click a panel to select that seed." }));
  }

  // ------------------------------------------------------------------------------------------------------------------
  // the head-final residual patch: the grids' patch from <sep> on
  // ------------------------------------------------------------------------------------------------------------------

  function headFinalInfo(g, f, si, ci) {
    const col = f.columns[ci], n = f.n_kept, rates = f.top[si][ci].map((count) => count / n), last = si === SITES.length - 1, read = ci === f.columns.length - 1;
    const fixedBy = last && read ? "1 by construction: the logits at a position depend only on the stream there after the last layer" : last ? "0 by construction: the last layer's output at another position reaches only that position's logits" :
      si === 0 && col.position === col.position_counterfactual ? "0 by construction: the same token at the same position" : null;
    const rows = [["M2 after the patch", `${pm(f.mean[si][ci], f.std[si][ci])} \u00B7 ${verdictWords(verdictOf(f.mean[si][ci]))}`], ["\u2003standard error", plain(f.std[si][ci] / Math.sqrt(n), 3)]];
    const near = nearCut(f.mean[si][ci], f.std[si][ci], n);
    if (near) rows.push(["\u2003note", near]);
    if (fixedBy) rows.push(["\u2003by construction", fixedBy]);
    rows.push(["Raw, original unpatched", sg(f.ld.o[0], 1)], ["Raw, after the patch", sg(f.raw[si][ci], 1)], ["Raw, counterfactual unpatched", sg(f.ld.c[0], 1)]);
    [g.pair0.gold_original, g.pair0.gold_counterfactual, null].forEach((word, r) => rows.push([`On top: ${ROLE_TEXT[ROLES[r]]}${word ? ` (${word})` : ""}`, pct(rates[r])]));
    return { title: `${SITES[si]}, ${col.name}: position ${col.position}`, sub: `original: ${col.token}(${col.position}) \u00B7 copied from the counterfactual's ${col.token_counterfactual}(${col.position_counterfactual})`, rows,
             foot: `logit(${g.pair0.swapped_verb}) ${MINUS} logit(${g.pair0.shared_verb}) at position ${g.layout.read}. ${f.kept_text}.` };
  }
  function headFinalTable(g, f, mini) {
    const table = h("table", { class: "heat hf" + (mini ? " mini" : ""), "aria-label": mini ? null : "The head-final residual patch: M2 per site and patched position." });
    if (!mini) table.append(h("thead", null, h("tr", null, h("th"), f.columns.map((col) => h("th", { scope: "col", class: "role", text: col.name })))));
    const body = h("tbody");
    for (let si = SITES.length - 1; si >= 0; si--) {
      const row = h("tr", null, h("th", { scope: "row", text: mini ? siteShort(SITES[si]) : SITES[si] }));
      f.columns.forEach((col, ci) => {
        const mean = f.mean[si][ci], td = h("td", { class: "cell" }), fixedOne = si === SITES.length - 1 && ci === f.columns.length - 1;
        paintCell(td, mean, mini, f.std[si][ci], f.n_kept);
        if (!mini) td.append(h("span", { class: "sd", text: fixedOne ? "1 by construction" : "\u00B1" + f2(f.std[si][ci]) }));
        if (!mini && fixedOne) td.classList.add("fixed");
        hover(td, () => (mini ? seedTip(g, headFinalInfo(g, f, si, ci)) : headFinalInfo(g, f, si, ci)));
        row.append(td);
      });
      body.append(row);
    }
    table.append(body);
    if (mini) table.append(h("tfoot", null, h("tr", null, h("th"), f.columns.map((col) => h("td", { text: String(col.position) })))));
    else table.append(h("tfoot", null, h("tr", null, h("th", { scope: "row", text: "original" }), f.columns.map((col) => h("td", { text: `${col.position} ${col.token}` }))),
                                       h("tr", { class: "cfrow" }, h("th", { scope: "row", text: "counterfactual" }), f.columns.map((col) => h("td", { text: `${col.position_counterfactual} ${col.token_counterfactual}` })))));
    return table;
  }
  function renderHeadFinal(g) {
    const body = $("#headfinal-body"), across = $("#headfinal-across");
    $("#headfinal-context").replaceChildren(...contextText().flat());
    body.replaceChildren(); across.replaceChildren();
    const f = followOf("headfinal", state);
    seedPanels(across, (record) => record.columns.length + 1, { record: (seed) => followOf("headfinal", { ...state, seed }), none: "not reported",
      panel: (seed, record, bare) => { const grid = gridOf({ ...state, seed }); return grid ? headFinalTable(grid, record, bare ? "bare" : true) : null; } });
    across.append(h("p", { class: "context", style: "margin: 4px 0 0", text: "Per seed: sites from the Embedding (bottom) to Layer 3 (top), by the patched positions from <sep> to the M2 reading position (the numbers under the columns). " +
      "The top right cell is 1 by construction. A hatched panel is a grid that is not reported, with its kept count. Click a panel to select that seed." }));
    const why = followMissing(g, f, "headfinal.json", "head-final patch");
    if (why) { body.append(blankNote(why)); return; }
    const P = g.pair0, L = g.layout;
    const skipped = [f.not_patched.length ? `not patched: ${f.not_patched.map((one) => `${one.token}(${one.position}) of the original`).join(", ")}` : null,
                     f.not_patched_from.length ? `not patched from: ${f.not_patched_from.map((one) => `${one.token}(${one.position}) of the counterfactual`).join(", ")}` : null].filter(Boolean);
    body.append(h("div", { class: "card" }, h("h3", { class: "cardtitle", text: `M2 after a patch of one cell from <sep> on: logit(${P.swapped_verb}) ${MINUS} logit(${P.shared_verb}) at position ${L.read}` }),
      h("p", { class: "kept" }, h("b", { text: f.kept_text }), ` (the kept pairs). Each cell: mean \u00B1 standard deviation of M2 after the counterfactual's residual stream is written into the original at that site and position, from the aligned position of the counterfactual. ` +
        `Unpatched raw mean: ${sg(f.ld.o[0], 1)} in the original, ${sg(f.ld.c[0], 1)} in the counterfactual (read at its position ${L.read_counterfactual}).`),
      h("div", { class: "scroll" }, headFinalTable(g, f, false)),
      h("div", { class: "legend" }, scaleBar(), h("p", { text: `0 = the original's value, 1 = the counterfactual's. \u25C6 carries, \u25C7 partial. The cell of the M2 reading position after Layer 3 is 1 by construction; the other cells after Layer 3 are 0 by construction, ` +
        "and so is a cell at the Embedding whose two positions have the same index." + (skipped.length ? ` Positions without an aligned position are left out (${skipped.join("; ")}).` : "") }))));
  }

  // ------------------------------------------------------------------------------------------------------------------
  // everything
  // ------------------------------------------------------------------------------------------------------------------

  function renderAll() {
    hideTip();
    applyTheme();
    syncControls();
    const focused = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.fkey : null;  // a control of a follow-up section that is drawn again
    const g = gridOf(state);
    layoutStage(g);
    renderGrids(g);
    renderPicture(g);
    renderReads(g);
    renderSummary(g);
    renderAcross();
    renderPaths(g);
    renderAttention(g);
    renderHeadFinal(g);
    renderRedefined(g);
    renderTable(g);
    const theme = RAMP.join();
    if (previewsTheme !== null && previewsTheme !== theme) previews.forEach(drawPreview);
    previewsTheme = theme;
    markScrollers();
    if (focused) { const again = document.querySelector(`[data-fkey="${focused}"]`); if (again) again.focus({ preventScroll: true }); }
    document.body.dataset.grid = g ? g.name : "";
  }

  Object.assign(state, fromHash(), followFromHash());
  settle();
  buildControls();
  renderPathsControls();
  document.querySelectorAll("[data-set-theme]").forEach((button) => button.addEventListener("click", () => {
    state.theme = button.dataset.setTheme === "system" ? null : button.dataset.setTheme;
    writeHash();
    renderAll();
  }));
  window.addEventListener("popstate", (event) => {  // the browser's Back after a jump to the explorer: the state before it, and the place it came from
    const left = event.state && event.state.exp5 ? event.state : null;
    if (left) Object.assign(state, left.state);
    else if (location.hash.includes("=")) Object.assign(state, fromHash(), followFromHash());
    else return;  // a link of the contents: the state stays
    settle();
    renderAll();
    const origin = left ? document.getElementById(left.exp5) : null;
    if (origin) { setBack(null); origin.scrollIntoView({ block: "center", behavior: "instant" }); }
  });
  window.addEventListener("hashchange", () => {
    if (location.hash === hashText() || !location.hash.includes("=")) return;
    Object.assign(state, fromHash(), followFromHash());
    settle();
    renderAll();
  });
  let resizing = null;
  window.addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(renderAll, 120); });
  renderAll();
  buildFindings();
  markScrollers();
  if (location.hash.includes("=")) writeHash();
  if (opensAt) document.getElementById(opensAt).scrollIntoView({ behavior: "instant" });
})();
