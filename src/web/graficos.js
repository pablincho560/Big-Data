"use strict";
/* Librería mínima de gráficos SVG/canvas (sin dependencias, compatible con la política CSP script-src 'self').

   Reglas de diseño aplicadas (visualización de datos):
   - un color por entidad (no por posición), tomado de variables CSS --s1…--s8, así el modo oscuro cambia solo;
   - líneas de 2 px, rejilla tenue, texto en tinta (no en el color de la serie), leyenda siempre que hay 2+ series;
   - todo gráfico tiene cruz + tooltip al pasar el mouse y una vista de tabla con los mismos datos;
   - el color nunca es la única señal: las marcas de nivel llevan símbolo y texto.
*/
const G = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const SVG = new Set(["svg", "g", "path", "line", "rect", "circle", "text", "polyline", "polygon", "defs", "title"]);

  /* ---------- utilidades de DOM ---------- */
  function el(tag, attrs, ...hijos) {
    const n = SVG.has(tag) ? document.createElementNS(NS, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? "" : v);
    }
    for (const h of hijos.flat(Infinity)) {
      if (h === null || h === undefined || h === false) continue;
      n.append(h.nodeType ? h : document.createTextNode(String(h)));
    }
    return n;
  }

  /* ---------- formato numérico (punto decimal y espacio fino como separador de miles: igual que los documentos) ---------- */
  function agrupar(txt) {
    const [ent, dec] = txt.split(".");
    const g = ent.replace(/\B(?=(\d{3})+(?!\d))/g, " ");
    return dec === undefined ? g : `${g}.${dec}`;
  }
  function fmt(x, d = 3) {
    if (x === null || x === undefined || Number.isNaN(x)) return "—";
    if (!Number.isFinite(x)) return x > 0 ? "∞" : "−∞";
    const a = Math.abs(x);
    if (a !== 0 && (a < 1e-3 || a >= 1e9)) return x.toExponential(2).replace("-", "−");
    if (Number.isInteger(x)) return agrupar(String(x)).replace("-", "−");
    return agrupar(x.toFixed(d)).replace("-", "−");
  }
  const pct = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : `${fmt(x * 100, d)} %`;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  function ext(arr) {                                  // mínimo y máximo sin desbordar la pila con arreglos grandes
    let lo = Infinity, hi = -Infinity;
    for (const v of arr) { if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } }
    return [lo, hi];
  }
  function ticks(min, max, n = 5) {
    if (!(max > min)) return [min];
    const span = max - min, p0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(p0)));
    const r = p0 / mag, paso = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(min / paso - 1e-9) * paso; v <= max + paso * 1e-9; v += paso) out.push(+v.toPrecision(12));
    return out;
  }
  function hexARgb(h) {
    const s = h.replace("#", "");
    const v = s.length === 3 ? s.split("").map((c) => c + c).join("") : s;
    return [parseInt(v.slice(0, 2), 16), parseInt(v.slice(2, 4), 16), parseInt(v.slice(4, 6), 16)];
  }
  function mezcla(a, b, t) {                           // interpolación lineal entre dos colores hexadecimales
    const A = hexARgb(a), B = hexARgb(b);
    return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(",")})`;
  }

  /* ---------- tooltip compartido ---------- */
  function ponerTip(cont, tip, html, px, py) {
    tip.innerHTML = html;
    tip.style.display = "block";
    const w = cont.clientWidth, tw = tip.offsetWidth;
    tip.style.left = `${px + 14 + tw > w ? Math.max(0, px - tw - 14) : px + 14}px`;
    tip.style.top = `${Math.max(0, py - 10)}px`;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /* ---------- vista de tabla accesible de los datos de un gráfico ---------- */
  function vistaTabla(series, xEt, fmtX, fmtY) {
    const mismoX = series.every((s) => s.x.length === series[0].x.length && s.x.every((v, i) => v === series[0].x[i]));
    const cuerpo = (cols, filas) => el("div", { class: "desplaza" }, el("table", {},
      el("thead", {}, el("tr", {}, cols.map((c) => el("th", { class: "n" }, c)))),
      el("tbody", {}, filas.map((f) => el("tr", {}, f.map((v) => el("td", { class: "n" }, v)))))));
    let contenido;
    if (mismoX) {
      const n = Math.min(series[0].x.length, 400);
      contenido = cuerpo([xEt || "x", ...series.map((s) => s.nombre)],
        Array.from({ length: n }, (_, i) => [fmtX(series[0].x[i]), ...series.map((s) => fmtY(s.y[i]))]));
    } else {
      contenido = el("div", {}, series.map((s) => {
        const n = Math.min(s.x.length, 200);
        return el("div", {}, el("h3", { class: "sub" }, s.nombre),
          cuerpo([xEt || "x", "valor"], Array.from({ length: n }, (_, i) => [fmtX(s.x[i]), fmtY(s.y[i])])));
      }));
    }
    return el("details", {}, el("summary", {}, "Ver los datos del gráfico como tabla"), contenido);
  }

  /* ---------- gráfico de líneas con cruz y tooltip ---------- */
  function lineas(cont, o) {
    cont.replaceChildren();
    const W = o.ancho || 680, H = o.alto || 280, m = { l: o.margenIzq || 58, r: 16, t: 24, b: 40 };
    const S = o.series.filter((s) => s.x && s.x.length);
    if (!S.length) { cont.append(el("p", { class: "nota" }, "Sin datos para graficar.")); return; }
    const fx = o.fmtX || ((v) => fmt(v, 2)), fy = o.fmtY || ((v) => fmt(v, 3));
    const log = !!o.ylog;
    const [x0, x1] = ext(S.flatMap((s) => s.x));
    const xmin = o.xmin ?? x0, xmax = o.xmax ?? (x1 > xmin ? x1 : xmin + 1);
    const yv = S.flatMap((s) => s.y).filter((v) => Number.isFinite(v) && (!log || v > 0));
    let [y0, y1] = ext(yv);
    let ymin, ymax, yt;
    if (log) {
      ymin = Math.pow(10, Math.floor(Math.log10(o.ymin ?? y0))); ymax = Math.pow(10, Math.ceil(Math.log10(o.ymax ?? y1)));
      if (ymax <= ymin) ymax = ymin * 10;
      yt = []; for (let e = Math.log10(ymin); e <= Math.log10(ymax) + 1e-9; e++) yt.push(Math.pow(10, e));
    } else {
      ymin = o.ymin ?? Math.min(0, y0); ymax = o.ymax ?? (y1 > ymin ? y1 + (y1 - ymin) * 0.05 : ymin + 1);
      yt = ticks(ymin, ymax, 5);
    }
    const pasoY = yt.length > 1 ? Math.abs(yt[1] - yt[0]) : 1, decY = Math.min(4, Math.max(0, Math.ceil(-Math.log10(pasoY) - 1e-9)));   // mismos decimales en todas las marcas
    const ty = (v) => (log ? Math.log10(Math.max(v, 1e-300)) : v);
    const sx = (v) => m.l + ((v - xmin) / (xmax - xmin)) * (W - m.l - m.r);
    const sy = (v) => H - m.b - ((ty(v) - ty(ymin)) / (ty(ymax) - ty(ymin))) * (H - m.t - m.b);

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.titulo || "Gráfico de líneas", preserveAspectRatio: "xMidYMid meet" });
    for (const v of yt) {
      svg.append(el("line", { class: "rejilla", x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }));
      const etiqueta = log ? (v >= 1 ? fmt(v, 0) : v.toExponential(0).replace("e-", "e−")) : (o.fmtY ? fy(v) : agrupar(v.toFixed(decY)).replace("-", "−"));
      svg.append(el("text", { x: m.l - 7, y: sy(v) + 4, "text-anchor": "end" }, etiqueta));
    }
    const xt = o.xTicks || ticks(xmin, xmax, Math.max(3, Math.floor((W - m.l - m.r) / 90)));
    for (const v of o.xEntero ? xt.filter(Number.isInteger) : xt) {
      svg.append(el("line", { class: "eje", x1: sx(v), x2: sx(v), y1: H - m.b, y2: H - m.b + 4 }));
      svg.append(el("text", { x: sx(v), y: H - m.b + 17, "text-anchor": "middle" }, fx(v)));
    }
    svg.append(el("line", { class: "eje", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
    if (o.xEt) svg.append(el("text", { x: (m.l + W - m.r) / 2, y: H - 5, "text-anchor": "middle" }, o.xEt));
    if (o.yEt) svg.append(el("text", { x: m.l, y: 12, "text-anchor": "start" }, o.yEt));

    for (const h of o.horizontales || []) {
      svg.append(el("line", { class: "guia", x1: m.l, x2: W - m.r, y1: sy(h.y), y2: sy(h.y) }));
      if (h.texto) svg.append(el("text", { x: W - m.r - 2, y: sy(h.y) - 4, "text-anchor": "end" }, h.texto));
    }
    for (const v of o.verticales || []) {
      svg.append(el("line", { class: "guia", x1: sx(v.x), x2: sx(v.x), y1: m.t - 6, y2: H - m.b }));
      if (v.texto) { const der = sx(v.x) > W * 0.68; svg.append(el("text", { x: sx(v.x) + (der ? -4 : 4), y: m.t + 6, "text-anchor": der ? "end" : "start" }, v.texto)); }
    }
    for (const s of S) {
      const pts = s.x.map((v, i) => [sx(v), sy(s.y[i])]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
      const d = pts.map(([a, b], i) => `${i ? "L" : "M"}${a.toFixed(1)},${b.toFixed(1)}`).join("");
      if (s.area) svg.append(el("path", { d: `${d}L${pts[pts.length - 1][0]},${sy(ymin)}L${pts[0][0]},${sy(ymin)}Z`, style: `fill:${s.color};opacity:.12;stroke:none` }));
      svg.append(el("path", { d, fill: "none", style: `stroke:${s.color};stroke-width:2;stroke-linejoin:round;stroke-linecap:round`, "stroke-dasharray": s.dash || null }));
      if (pts.length === 1) svg.append(el("circle", { cx: pts[0][0], cy: pts[0][1], r: 4, style: `fill:${s.color}` }));       // una sola observación: se dibuja el punto
    }
    const guia = el("line", { class: "guia", y1: m.t - 6, y2: H - m.b, style: "display:none" });
    const puntos = S.map((s) => el("circle", { r: 4.5, style: `fill:${s.color};stroke:var(--superficie);stroke-width:2;display:none` }));
    svg.append(guia, ...puntos);
    const tip = el("div", { class: "pista-tip", style: "display:none" });
    const capa = el("rect", { x: m.l, y: m.t - 6, width: W - m.l - m.r, height: H - m.t - m.b + 6, fill: "transparent" });
    capa.addEventListener("mousemove", (ev) => {
      const r = svg.getBoundingClientRect(), k = W / r.width;
      const xm = xmin + (((ev.clientX - r.left) * k - m.l) / (W - m.l - m.r)) * (xmax - xmin);
      const cer = S.map((s) => { let b = 0, d = Infinity; for (let i = 0; i < s.x.length; i++) { const dd = Math.abs(s.x[i] - xm); if (dd < d) { d = dd; b = i; } } return b; });
      let ref = 0, dmin = Infinity;
      S.forEach((s, j) => { const dd = Math.abs(s.x[cer[j]] - xm); if (dd < dmin) { dmin = dd; ref = j; } });
      const xr = S[ref].x[cer[ref]];
      guia.setAttribute("x1", sx(xr)); guia.setAttribute("x2", sx(xr)); guia.style.display = "";
      let html = `<b>${esc(o.xEt ? `${o.xEt}: ` : "")}${esc(fx(xr))}</b>`;
      S.forEach((s, j) => {
        let b = 0, d = Infinity; for (let i = 0; i < s.x.length; i++) { const dd = Math.abs(s.x[i] - xr); if (dd < d) { d = dd; b = i; } }
        const v = s.y[b];
        puntos[j].setAttribute("cx", sx(s.x[b])); puntos[j].setAttribute("cy", sy(v)); puntos[j].style.display = Number.isFinite(v) ? "" : "none";
        html += `<div><i style="background:${s.color}"></i>${esc(s.nombre)}: <b>${esc(fy(v))}</b></div>`;
      });
      const rc = cont.getBoundingClientRect();
      ponerTip(cont, tip, html, ev.clientX - rc.left, ev.clientY - rc.top);
    });
    capa.addEventListener("mouseleave", () => { guia.style.display = "none"; puntos.forEach((p) => (p.style.display = "none")); tip.style.display = "none"; });
    svg.append(capa);

    cont.classList.add("grafico");
    cont.style.maxWidth = `${Math.round(W * 1.3)}px`;                                   // evita que el texto se agrande al estirarse
    if (S.length >= 2 || o.leyenda) cont.append(el("div", { class: "leyenda" }, S.map((s) => el("span", {}, el("i", { style: `background:${s.color}` }), s.nombre))));
    cont.append(svg, tip);
    if (o.tabla !== false) cont.append(vistaTabla(S, o.xEt, fx, fy));
  }

  /* ---------- histograma agrupado (una barra por serie y por intervalo) ---------- */
  function histograma(cont, o) {
    cont.replaceChildren();
    const W = o.ancho || 680, H = o.alto || 260, m = { l: 52, r: 16, t: 24, b: 38 };
    const b = o.bordes, n = b.length - 1;
    const tot = o.series.map((s) => s.valores.reduce((a, v) => a + v, 0) || 1);
    const val = o.series.map((s, j) => s.valores.map((v) => (o.normalizar === false ? v : v / tot[j])));
    let [, ymax] = ext(val.flat()); ymax = ymax > 0 ? ymax * 1.08 : 1;
    const xmin = b[0], xmax = b[n];
    const sx = (v) => m.l + ((v - xmin) / (xmax - xmin)) * (W - m.l - m.r);
    const sy = (v) => H - m.b - (v / ymax) * (H - m.t - m.b);
    const fyv = (v) => (o.normalizar === false ? fmt(v, 0) : pct(v, 0));
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.titulo || "Histograma" });
    for (const v of ticks(0, ymax, 4)) {
      svg.append(el("line", { class: "rejilla", x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }));
      svg.append(el("text", { x: m.l - 7, y: sy(v) + 4, "text-anchor": "end" }, fyv(v)));
    }
    for (const v of ticks(xmin, xmax, 6)) svg.append(el("text", { x: sx(v), y: H - m.b + 17, "text-anchor": "middle" }, fmt(v, 2)));
    svg.append(el("line", { class: "eje", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
    if (o.xEt) svg.append(el("text", { x: (m.l + W - m.r) / 2, y: H - 5, "text-anchor": "middle" }, o.xEt));
    if (o.yEt) svg.append(el("text", { x: m.l, y: 12 }, o.yEt));
    const k = o.series.length, resalte = el("rect", { y: m.t - 6, height: H - m.t - m.b + 6, style: "fill:var(--tinta);opacity:.07;display:none" });
    svg.append(resalte);
    for (let i = 0; i < n; i++) {
      const ancho = sx(b[i + 1]) - sx(b[i]), bw = Math.max(1, (ancho - 2) / k - 1);
      o.series.forEach((s, j) => {
        const alto = (H - m.b) - sy(val[j][i]);
        if (alto > 0) svg.append(el("rect", { x: sx(b[i]) + 1 + j * (bw + 1), y: sy(val[j][i]), width: bw, height: alto, rx: 1.5, style: `fill:${s.color}` }));
      });
    }
    for (const v of o.verticales || []) {
      svg.append(el("line", { class: "guia", x1: sx(v.x), x2: sx(v.x), y1: m.t - 6, y2: H - m.b }));
      if (v.texto) svg.append(el("text", { x: sx(v.x) + 4, y: m.t + 6 }, v.texto));
    }
    const tip = el("div", { class: "pista-tip", style: "display:none" });
    const capa = el("rect", { x: m.l, y: m.t - 6, width: W - m.l - m.r, height: H - m.t - m.b + 6, fill: "transparent" });
    capa.addEventListener("mousemove", (ev) => {
      const r = svg.getBoundingClientRect(), xm = xmin + ((((ev.clientX - r.left) * W) / r.width - m.l) / (W - m.l - m.r)) * (xmax - xmin);
      const i = Math.max(0, Math.min(n - 1, b.findIndex((v, ii) => xm >= v && xm < b[ii + 1])));
      resalte.setAttribute("x", sx(b[i])); resalte.setAttribute("width", sx(b[i + 1]) - sx(b[i])); resalte.style.display = "";
      let html = `<b>${esc(fmt(b[i], 3))} – ${esc(fmt(b[i + 1], 3))}</b>`;
      o.series.forEach((s, j) => { html += `<div><i style="background:${s.color}"></i>${esc(s.nombre)}: <b>${fmt(s.valores[i], 0)}</b> (${pct(val[j][i], 1)})</div>`; });
      const rc = cont.getBoundingClientRect();
      ponerTip(cont, tip, html, ev.clientX - rc.left, ev.clientY - rc.top);
    });
    capa.addEventListener("mouseleave", () => { resalte.style.display = "none"; tip.style.display = "none"; });
    svg.append(capa);
    cont.classList.add("grafico");
    cont.style.maxWidth = `${Math.round(W * 1.3)}px`;
    cont.append(el("div", { class: "leyenda" }, o.series.map((s) => el("span", {}, el("i", { style: `background:${s.color}` }), s.nombre))), svg, tip);
    const centros = b.slice(0, -1).map((v, i) => (v + b[i + 1]) / 2);
    cont.append(vistaTabla(o.series.map((s) => ({ nombre: s.nombre, x: centros, y: s.valores })), o.xEt || "intervalo (centro)", (v) => fmt(v, 3), (v) => fmt(v, 0)));
  }

  /* ---------- barras horizontales divergentes (explicabilidad local) ---------- */
  function barrasDiv(cont, items, o = {}) {
    cont.replaceChildren();
    const maximo = o.maximo || Math.max(1e-9, ...items.map((i) => Math.abs(i.valor)));
    cont.classList.add("razones");
    for (const it of items) {
      const w = Math.min(50, (Math.abs(it.valor) / maximo) * 50);
      const pos = it.valor >= 0;
      cont.append(el("div", { class: "fila", title: it.ayuda || "" },
        el("span", {}, it.etiqueta, it.sub ? el("span", { class: "mut" }, ` · ${it.sub}`) : null),
        el("div", { class: "pista" }, el("b", { style: `${pos ? "left:50%" : `right:50%`};width:${w}%;background:var(${pos ? "--div-pos" : "--div-neg"})` })),
        el("span", { class: `num d ${pos ? "pos" : "neg"}` }, `${pos ? "+" : ""}${fmt(it.valor, o.dec ?? 2)}`)));
    }
  }

  /* ---------- mapa de calor en canvas (pesos y gradientes) ---------- */
  function calor(cont, M, o = {}) {
    cont.replaceChildren();
    const filas = M.length, cols = M[0].length, celda = o.celda || Math.max(3, Math.min(Math.floor(900 / cols), Math.floor(420 / filas), 24));
    const cv = el("canvas", { class: "calor", width: cols * celda, height: filas * celda, role: "img", "aria-label": o.titulo || "Mapa de calor" });
    const [lo, hi] = ext(M.flat()), tope = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    const pintar = () => {
      const c = cv.getContext("2d"), neg = css("--div-neg"), mid = css("--div-mid"), pos = css("--div-pos");
      for (let i = 0; i < filas; i++) for (let j = 0; j < cols; j++) {
        const t = M[i][j] / tope;
        c.fillStyle = t >= 0 ? mezcla(mid, pos, Math.min(1, t)) : mezcla(mid, neg, Math.min(1, -t));
        c.fillRect(j * celda, i * celda, celda, celda);
      }
    };
    pintar();
    cont._pintar = pintar;
    window.addEventListener("tema", pintar);
    cont.classList.add("grafico");
    const tip = el("div", { class: "pista-tip", style: "display:none" });
    cv.addEventListener("mousemove", (ev) => {
      const r = cv.getBoundingClientRect(), j = Math.floor(((ev.clientX - r.left) / r.width) * cols), i = Math.floor(((ev.clientY - r.top) / r.height) * filas);
      if (i < 0 || j < 0 || i >= filas || j >= cols) return;
      const rc = cont.getBoundingClientRect();
      ponerTip(cont, tip, `<b>${esc(o.filasEt ? o.filasEt(i) : `fila ${i}`)}</b> → <b>${esc(o.colsEt ? o.colsEt(j) : `neurona ${j}`)}</b><div>valor: <b>${fmt(M[i][j], 5)}</b></div>`, ev.clientX - rc.left, ev.clientY - rc.top);
    });
    cv.addEventListener("mouseleave", () => (tip.style.display = "none"));
    cont.append(cv, tip, el("p", { class: "nota" }, `${o.pie || ""} Escala simétrica: azul negativo, gris cero, rojo positivo (máximo absoluto ${fmt(tope, 4)}).`));
  }

  /* ---------- tabla ordenable ---------- */
  function tabla(columnas, filas, o = {}) {
    let orden = { k: null, asc: true };
    const maximo = o.max || 300;
    const cuerpo = el("tbody");
    const cab = el("tr", {}, columnas.map((c) => el("th", { class: `${c.n ? "n" : ""} ${o.ordenable === false ? "" : "ord"}`, title: c.ayuda || "",
      onclick: () => { if (o.ordenable === false) return; orden = { k: c.k, asc: orden.k === c.k ? !orden.asc : false }; pintar(); } }, c.t)));
    function pintar() {
      let f = filas.slice();
      if (orden.k !== null) f.sort((a, b) => { const x = a[orden.k], y = b[orden.k]; const r = (typeof x === "number" && typeof y === "number") ? x - y : String(x ?? "").localeCompare(String(y ?? ""), "es"); return orden.asc ? r : -r; });
      cuerpo.replaceChildren(...f.slice(0, maximo).map((fila) => el("tr", {}, columnas.map((c) => el("td", { class: c.n ? "n" : "" }, c.f ? c.f(fila[c.k], fila) : (typeof fila[c.k] === "number" ? fmt(fila[c.k], c.d ?? 3) : (fila[c.k] ?? "—")))))));
      if (f.length > maximo) cuerpo.append(el("tr", {}, el("td", { colspan: columnas.length, class: "mut" }, `Se muestran ${maximo} de ${fmt(f.length, 0)} filas.`)));
    }
    pintar();
    return el("div", { class: `desplaza ${o.alta ? "alta" : ""}` }, el("table", {}, el("thead", {}, cab), cuerpo));
  }

  const kpi = (valor, etiqueta, clase = "") => el("div", { class: "kpi" }, el("b", { class: clase }, valor), el("span", {}, etiqueta));

  return { el, fmt, pct, css, ext, ticks, mezcla, lineas, histograma, barrasDiv, calor, tabla, kpi, esc };
})();
if (typeof module !== "undefined") module.exports = G;
