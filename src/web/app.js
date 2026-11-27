"use strict";
/* Núcleo de la interfaz: carga de estado, pestañas, tema y los paneles «Simulador en vivo» y «Lote de cuentas».
   Los demás paneles están en paneles.js y el laboratorio XOR en laboratorio.js. Todo habla con src/interfaz.py (API local). */
const App = { estado: null, rep: null, paneles: {}, montados: new Set() };
const { el, fmt, pct } = G;

async function api(ruta, cuerpo) {
  const r = await fetch(ruta, cuerpo ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cuerpo) } : undefined);
  let d = {};
  try { d = await r.json(); } catch (_) { /* respuesta sin cuerpo JSON */ }
  if (!r.ok) throw new Error(d.error || `Error ${r.status} al llamar ${ruta}`);
  return d;
}
function descargar(nombre, texto, tipo = "text/csv;charset=utf-8") {
  const a = el("a", { href: URL.createObjectURL(new Blob(["﻿", texto], { type: tipo })), download: nombre });
  document.body.append(a); a.click(); a.remove();
}
function aCsv(columnas, filas) {
  const q = (v) => { const s = v === null || v === undefined ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return [columnas.join(","), ...filas.map((f) => columnas.map((c) => q(f[c])).join(","))].join("\n");
}
const NIVEL = {
  ALTO: { texto: "Alto", accion: "Bloqueo preventivo y revisión inmediata por el oficial de cumplimiento (posible ROS ante la UIAF)." },
  MEDIO: { texto: "Medio", accion: "Revisión analítica y monitoreo reforzado de la cuenta." },
  BAJO: { texto: "Bajo", accion: "Sin alerta: la operación sigue su curso normal." },
};
const chip = (n) => el("span", { class: `etiqueta ${n}` }, NIVEL[n] ? NIVEL[n].texto : n);
const NOTA_SIN_MOTOR = (E) => el("p", { class: "aviso" }, `El motor de puntuación no está disponible (${E.error_motor || "sin modelo entrenado"}). Entrene primero: python src/modelo_red_densa.py --backend numpy`);

/* =============================== SIMULADOR EN VIVO =============================== */
App.paneles.simulador = {
  montar(sec) {
    const E = App.estado;
    if (!E.motor_listo) { sec.append(NOTA_SIN_MOTOR(E)); return; }
    if (!E.auditoria_disponible) sec.append(el("p", { class: "aviso" }, "El modelo cargado no es el de NumPy: se puede puntuar pero no auditar capa por capa. Entrene con --backend numpy."));
    const valores = {};
    let fondo = E.fondo_defecto, presets = null, contador = 0, temporizador = null;
    const campos = {};
    const estadoTxt = el("p", { class: "nota", "aria-live": "polite" }, "Elija un caso o ajuste los parámetros: la cuenta se vuelve a evaluar sola.");
    const ver = el("div"), porQue = el("div"), redCaja = el("div", { class: "red-wrap" }), audit = el("div"), txCaja = el("div");

    const crearCampo = (p) => {
      const num = el("input", { type: "number", min: p.min, max: p.max, step: p.paso, id: `f-${p.nombre}` });
      const rng = el("input", { type: "range", min: p.min, max: p.max, step: p.paso, "aria-label": p.etiqueta });
      const sinc = (v, origen) => { valores[p.nombre] = Number(v); if (origen !== num) num.value = v; if (origen !== rng) rng.value = v; programar(); };
      num.addEventListener("input", (e) => sinc(e.target.value, num));
      rng.addEventListener("input", (e) => sinc(e.target.value, rng));
      campos[p.nombre] = (v) => { num.value = v; rng.value = v; valores[p.nombre] = Number(v); };
      return el("div", { class: "campo" }, el("label", { for: `f-${p.nombre}` }, p.etiqueta), el("div", { class: "linea" }, rng, num), p.ayuda ? el("p", { class: "nota" }, p.ayuda) : null);
    };
    const grupos = [...new Set(E.parametros.map((p) => p.grupo))];
    const formulario = grupos.map((g) => el("div", { class: "grupo" }, el("h3", {}, g), E.parametros.filter((p) => p.grupo === g).map(crearCampo)));

    function programar() { clearTimeout(temporizador); temporizador = setTimeout(evaluar, 550); }
    function aplicar(par) { Object.entries(par).forEach(([k, v]) => { valores[k] = Number(v); if (campos[k]) campos[k](v); }); }
    async function cargarPresets() {
      presets = (await api(`/api/presets?fondo=${encodeURIComponent(fondo)}`)).presets;
    }
    async function usarPreset(nombre) {
      try { if (!presets) await cargarPresets(); aplicar(presets[nombre]); await evaluar(); }
      catch (e) { ver.replaceChildren(el("p", { class: "aviso" }, e.message)); }
    }
    async function evaluar() {
      clearTimeout(temporizador);
      const mi = ++contador;
      estadoTxt.textContent = "Evaluando con el motor completo (reglas T1–T5 → variables Oro → normalización → red)…";
      ver.style.opacity = ".55";
      try {
        const r = await api("/api/simular", { fondo, parametros: valores });
        if (mi !== contador) return;
        const ajustes = Object.entries(r.parametros).filter(([k, v]) => k in valores && Math.abs(valores[k] - v) > 1e-9);      // el servidor recorta al rango permitido
        if (ajustes.length) aplicar(Object.fromEntries(ajustes));
        pintar(r);
        const et = (k) => (E.parametros.find((q) => q.nombre === k) || { etiqueta: k }).etiqueta;
        estadoTxt.textContent = `Evaluada contra el fondo «${r.fondo.escenario}» (${fmt(r.fondo.cuentas, 0)} cuentas, ${fmt(r.fondo.transacciones, 0)} transacciones, ${r.fondo.ventana} días).`
          + (ajustes.length ? ` Se ajustó al rango permitido: ${ajustes.map(([k, v]) => `${et(k)} → ${fmt(v, 2)}`).join("; ")}.` : "");
      } catch (e) {
        if (mi !== contador) return;
        ver.replaceChildren(el("p", { class: "aviso" }, e.message)); estadoTxt.textContent = "No se pudo evaluar: corrija el parámetro indicado.";
      } finally { if (mi === contador) ver.style.opacity = ""; }
    }

    /* ---------- veredicto ---------- */
    function pintar(r) {
      const d = r.detalle, nivel = d.nivel;
      const pos = (v) => `${Math.max(0, Math.min(100, v * 100))}%`;
      ver.replaceChildren(
        el("div", { class: "veredicto" },
          el("div", { class: "cifra" }, pct(d.probabilidad_estimada, 1), el("small", {}, "probabilidad estimada de fraude")),
          el("div", {},
            el("div", { class: "fila-h" }, chip(nivel), el("strong", {}, `Riesgo ${NIVEL[nivel].texto.toLowerCase()}`)),
            el("p", { style: "margin:6px 0 0" }, NIVEL[nivel].accion))),
        el("div", { class: "medidor", style: `--m:${pos(d.umbral_medio)};--a:${pos(d.umbral_alto)}`, role: "img", "aria-label": `Puntaje ${fmt(d.puntaje, 3)} sobre una escala de 0 a 1` },
          el("i", { style: `left:${pos(d.puntaje)}` }),
          el("span", { style: `left:${pos(d.umbral_medio)}` }, `◆ medio ≥ ${fmt(d.umbral_medio, 2)}`),
          el("span", { style: `left:${pos(d.umbral_alto)}` }, `▲ alto ≥ ${fmt(d.umbral_alto, 2)}`)),
        el("div", { class: "kpis" },
          G.kpi(fmt(d.puntaje, 4), "puntaje de la red σ(z)"),
          G.kpi(`${fmt(d.ranking, 0)} de ${fmt(d.de, 0)}`, `posición en el fondo (percentil ${fmt(d.percentil * 100, 1)})`),
          G.kpi(fmt(r.caso.transacciones_simuladas, 0), `transacciones creadas (${r.caso.recepciones} recibidas, ${r.caso.envios} enviadas)`)),
        el("p", { class: "nota" }, "El nivel se decide con el puntaje de la red frente a los umbrales calibrados en validación. La probabilidad aplica la corrección de prior (pesos de clase balanceados inflan el puntaje): odds reales = odds del modelo × prevalencia/(1 − prevalencia). Es apoyo a la decisión del analista, no la reemplaza."));
      pintarRazones(d); pintarRed(d); pintarAuditoria(d); pintarTx(r);
    }
    function pintarRazones(d) {
      const R = d.razones, arriba = R.filter((x) => x.caida_logit > 0.05).slice(0, 8), abajo = R.filter((x) => x.caida_logit < -0.05).slice(-4);
      const items = [...arriba, ...abajo].map((x) => ({ etiqueta: x.descripcion, sub: x.variable, valor: x.caida_logit, ayuda: `Si «${x.variable}» valiera su media de entrenamiento, el logit cambiaría en ${fmt(-x.caida_logit, 3)}.` }));
      const caja = el("div");
      if (items.length) G.barrasDiv(caja, items, { dec: 2 });
      porQue.replaceChildren(
        el("h2", {}, "¿Por qué esta puntuación? Explicabilidad local"),
        el("p", { class: "nota" }, "Cada barra es cuánto cae el logit z de la red si esa variable se reemplaza por su media de entrenamiento (oclusión). Rojo: empuja la cuenta hacia fraude. Azul: la aleja."),
        items.length ? caja : el("p", { class: "nota" }, "Ninguna variable cambia el logit en más de 0.05: la cuenta se parece al promedio."),
        el("div", { class: "leyenda", style: "margin-top:8px" }, el("span", {}, el("i", { style: "background:var(--div-pos)" }), "sube el puntaje"), el("span", {}, el("i", { style: "background:var(--div-neg)" }), "baja el puntaje")));
    }

    /* ---------- diagrama de la red ---------- */
    function pintarRed(d) {
      const arq = d.arquitectura, hid = d.capas.slice(0, -1), sal = d.capas[d.capas.length - 1];
      const W = 980, H = 250, C = 20, GAP = 2;
      const bloques = [
        { titulo: "Entrada", sub: `${arq[0]} variables (z)`, vals: d.variables.map((v) => v.z), cols: 7, tipo: "z", nombres: d.variables.map((v) => v.nombre) },
        ...hid.map((c, k) => ({ titulo: `Oculta ${k + 1}`, sub: `${c.neuronas} neuronas · ${c.activas} activas`, vals: c.a, zs: c.z, cols: c.neuronas === 64 ? 8 : c.neuronas === 32 ? 8 : 4, tipo: "a" })),
      ];
      const ancho = bloques.map((b) => b.cols * C), sepTotal = W - 60 - ancho.reduce((s, v) => s + v, 0) - 78;
      const sep = sepTotal / bloques.length;
      let x = 20; const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Red ${arq.join("-")}: del vector de entrada a la probabilidad de fraude` });
      const cy = 132, pos = [];
      bloques.forEach((b, i) => {
        const filas = Math.ceil(b.vals.length / b.cols), alto = filas * C, y0 = cy - alto / 2;
        pos.push({ x0: x, x1: x + ancho[i], y0, y1: y0 + alto });
        const maxA = Math.max(1e-9, ...b.vals);
        b.vals.forEach((v, k) => {
          const cx = x + (k % b.cols) * C, cyy = y0 + Math.floor(k / b.cols) * C;
          let estilo, tit;
          if (b.tipo === "z") { estilo = `fill:var(${v >= 0 ? "--div-pos" : "--div-neg"});opacity:${(0.12 + 0.88 * Math.min(1, Math.abs(v) / 3)).toFixed(2)}`; tit = `${b.nombres[k]}: z = ${fmt(v, 3)}`; }
          else if (v > 0) { estilo = `fill:var(--marca);opacity:${(0.15 + 0.85 * v / maxA).toFixed(2)}`; tit = `neurona ${k + 1}: z = ${fmt(b.zs[k], 3)}, a = ReLU(z) = ${fmt(v, 3)}`; }
          else { estilo = "fill:none;stroke:var(--linea-fuerte);stroke-width:1"; tit = `neurona ${k + 1}: z = ${fmt(b.zs[k], 3)} ≤ 0 → apagada (a = 0)`; }
          svg.append(el("rect", { class: "c", x: cx + GAP / 2, y: cyy + GAP / 2, width: C - GAP, height: C - GAP, rx: 3, style: estilo }, el("title", {}, tit)));
        });
        svg.append(el("text", { x, y: y0 - 22, style: "font-weight:650" }, b.titulo), el("text", { x, y: y0 - 8, class: "suave" }, b.sub));
        x += ancho[i] + sep;
      });
      const r = 38, xs = x + r, ys = cy;                                       // x ya incluye la separación tras el último bloque
      pos.forEach((p, i) => {                                                 // cintas «todas con todas» entre bloques
        const q = i + 1 < pos.length ? pos[i + 1] : { x0: xs - r, y0: ys - 6, y1: ys + 6 };
        const m = (p.x1 + q.x0) / 2;
        const nPar = arq[i] * arq[i + 1] + arq[i + 1];                        // pesos + sesgos de la capa
        svg.insertBefore(el("path", { d: `M${p.x1 + 2},${p.y0} C${m},${p.y0} ${m},${q.y0} ${q.x0 - 2},${q.y0} L${q.x0 - 2},${q.y1} C${m},${q.y1} ${m},${p.y1} ${p.x1 + 2},${p.y1}Z`, style: "fill:var(--linea);opacity:.55" }), svg.firstChild);
        svg.append(el("text", { x: m, y: cy + 4, "text-anchor": "middle", class: "suave" }, `W${i + 1}: ${arq[i]}×${arq[i + 1]}`), el("text", { x: m, y: cy + 19, "text-anchor": "middle", class: "suave" }, `${fmt(nPar, 0)} parám.`));
      });
      svg.append(el("circle", { cx: xs, cy: ys, r, style: `fill:var(--${d.puntaje >= d.umbral_alto ? "critico" : d.puntaje >= d.umbral_medio ? "alerta" : "bueno"});opacity:.9` }),
        el("text", { x: xs, y: ys - 2, "text-anchor": "middle", style: "font-weight:700;font-size:15px;fill:#fff" }, fmt(d.puntaje, 3)),
        el("text", { x: xs, y: ys + 14, "text-anchor": "middle", style: "font-size:11px;fill:#fff" }, "σ(z)"),
        el("text", { x: xs, y: ys - r - 24, "text-anchor": "middle", style: "font-weight:650" }, "Salida"),
        el("text", { x: xs, y: ys - r - 9, "text-anchor": "middle", class: "suave" }, `z = ${fmt(sal.z[0], 3)}`));
      redCaja.replaceChildren(svg, el("p", { class: "nota" }, "Cada celda es una neurona. Entrada: rojo = variable por encima de la media de entrenamiento, azul = por debajo. Ocultas: intensidad de a = ReLU(z); celda vacía = neurona apagada (z ≤ 0). Pase el mouse sobre una celda para ver su valor."));
    }

    /* ---------- auditoría interna ---------- */
    function pintarAuditoria(d) {
      const tVar = G.tabla([
        { k: "nombre", t: "variable" }, { k: "descripcion", t: "qué mide" },
        { k: "crudo", t: "x (crudo)", n: true, d: 2 }, { k: "log", t: "signo·ln(1+|x|)", n: true, d: 3 },
        { k: "media_entrenamiento", t: "μ", n: true, d: 3 }, { k: "desv_entrenamiento", t: "σ", n: true, d: 3 },
        { k: "z", t: "z = (log − μ)/σ", n: true, f: (v) => el("b", { class: v > 0 ? "pos" : v < 0 ? "neg" : "" }, fmt(v, 3)) }], d.variables, { alta: true });
      const capas = d.capas.slice(0, -1).map((c, k) => el("details", {}, el("summary", {}, `Capa oculta ${k + 1}: ${c.neuronas} neuronas, ${c.activas} activas (${fmt(100 * c.activas / c.neuronas, 0)} %)`),
        el("p", { class: "nota" }, `z = a_anterior · W${k + 1} + b${k + 1}    a = ReLU(z) = max(0, z)`),
        G.tabla([{ k: "n", t: "neurona", n: true, d: 0 }, { k: "z", t: "z", n: true, d: 4 }, { k: "a", t: "a = ReLU(z)", n: true, d: 4 }, { k: "e", t: "estado", f: (v) => el("span", { class: v ? "ok" : "mut" }, v ? "activa" : "apagada") }],
          c.z.map((z, i) => ({ n: i + 1, z, a: c.a[i], e: c.a[i] > 0 })), { ordenable: true })));
      const S = d.salida, odds = S.p / (1 - S.p), oddsReal = odds * d.factor_prior, pReal = oddsReal / (1 + oddsReal);
      const ult = d.capas[d.capas.length - 2];
      const salida = el("div", {},
        G.tabla([{ k: "neurona", t: "neurona de la capa 3", n: true, d: 0 }, { k: "a", t: "aᵢ", n: true, d: 4 }, { k: "w", t: "wᵢ", n: true, d: 4 },
          { k: "producto", t: "aᵢ·wᵢ", n: true, f: (v) => el("b", { class: v > 0 ? "pos" : v < 0 ? "neg" : "" }, fmt(v, 4)) }], S.contribuciones),
        el("div", { class: "formula", style: "margin-top:8px" },
          `z = Σ aᵢ·wᵢ + b = ${fmt(S.suma_productos, 4)} + (${fmt(S.sesgo, 4)}) = ${fmt(S.z, 4)}\n` +
          `p = σ(z) = 1/(1 + e^(−z)) = ${fmt(S.p, 5)}          ← puntaje de la red\n` +
          `odds = p/(1 − p) = ${fmt(odds, 3)}      factor de prior = ${fmt(d.factor_prior, 5)}\n` +
          `odds reales = odds × factor = ${fmt(oddsReal, 3)}   →   probabilidad estimada = odds/(1 + odds) = ${fmt(pReal, 5)}`));
      audit.replaceChildren(
        el("h2", {}, "Auditoría interna de la red"),
        el("p", { class: "nota" }, "Todo lo que la red hizo con esta cuenta, en el orden en que lo hizo. Los números son los del motor real, no una reconstrucción."),
        el("details", { open: true }, el("summary", {}, `1. Variables de entrada: crudo → logaritmo con signo → normalización (${d.variables.length} variables)`),
          el("p", { class: "nota" }, "μ y σ se calcularon solo con el conjunto de entrenamiento y se reutilizan tal cual: así la cuenta se mide contra lo que la red vio al aprender."), tVar),
        ...capas.map((c) => c),
        el("details", { open: true }, el("summary", {}, `2. Neurona de salida: ${ult.neuronas} activaciones × pesos + sesgo → sigmoide → probabilidad`), salida),
        el("details", {}, el("summary", {}, "3. Calidad de los datos que recibió el motor (Plata)"),
          el("div", { class: "kpis" }, Object.entries(d.calidad).map(([k, v]) => G.kpi(fmt(v, 0), k.replace(/_/g, " "))))));
    }
    function pintarTx(r) {
      txCaja.replaceChildren(el("details", {}, el("summary", {}, `Transacciones creadas para el caso (${r.caso.transacciones_simuladas}; ${r.caso.contrapartes_creadas} contrapartes nuevas)`),
        el("p", { class: "nota" }, "«CUENTA-SIM» es la cuenta evaluada. Estas operaciones se inyectan en un escenario real de fondo y pasan por las mismas reglas T1–T5 que cualquier transacción."),
        G.tabla([{ k: "origen", t: "origen" }, { k: "destino", t: "destino" }, { k: "monto", t: "monto", n: true, d: 2 }, { k: "paso", t: "día", n: true, d: 0 }], r.caso.tabla)));
    }

    /* ---------- estructura ---------- */
    const selFondo = el("select", { id: "fondo", onchange: async (e) => { fondo = e.target.value; presets = null; await evaluar(); } },
      E.escenarios_demo.map((s) => el("option", { value: s, selected: s === fondo }, s)));
    const bPreset = (id, titulo, sub) => el("button", { class: `b ${id === "normal" || id === "sospechoso" ? "" : "s"}`, type: "button", onclick: () => usarPreset(id) }, titulo, el("small", {}, sub));
    sec.append(el("div", { class: "cols" },
      el("div", {},
        el("div", { class: "tarjeta" }, el("h2", {}, "Cuenta a evaluar"),
          el("p", { class: "nota" }, "Se construyen transacciones reales (con contrapartes) para una cuenta nueva y se puntúan con el motor completo."),
          el("div", { class: "presets", style: "margin:10px 0" },
            bPreset("normal", "Cargar caso normal", "cuenta real de bajo riesgo"), bPreset("sospechoso", "Cargar caso sospechoso", "estructuración con ciclo"),
            bPreset("pitufeo", "Pitufeo (fan-in)", "muchos aportes, un giro"), bPreset("triangulacion", "Triangulación (ciclo)", "el dinero vuelve al origen")),
          el("div", { class: "campo" }, el("label", { for: "fondo" }, "Escenario de fondo (el comportamiento normal contra el cual se compara)"), selFondo),
          formulario, el("div", { style: "margin-top:12px" }, el("button", { class: "b", type: "button", onclick: evaluar }, "Evaluar cuenta")), estadoTxt)),
      el("div", {},
        el("div", { class: "tarjeta" }, el("h2", {}, "Veredicto"), ver),
        el("div", { class: "tarjeta" }, porQue),
        el("div", { class: "tarjeta" }, el("h2", {}, "La señal viajando por la red"), redCaja),
        el("div", { class: "tarjeta" }, audit),
        el("div", { class: "tarjeta" }, txCaja))));
    ver.append(el("p", { class: "nota" }, "Cargando el primer caso…"));
    usarPreset("normal");
  },
};

/* =============================== LOTE DE CUENTAS =============================== */
App.paneles.lote = {
  montar(sec) {
    const E = App.estado;
    if (!E.motor_listo) { sec.append(NOTA_SIN_MOTOR(E)); return; }
    let res = null;
    const filtro = { nivel: "", texto: "", pmin: 0, soloReal: false };
    const origen = el("select", { id: "origen" }, E.escenarios_demo.map((s) => el("option", { value: `demo:${s}`, selected: s === E.fondo_defecto }, `Escenario de prueba ${s}`)), el("option", { value: "archivos" }, "Subir mis archivos CSV"));
    const fc = el("input", { type: "file", accept: ".csv" }), ft = el("input", { type: "file", accept: ".csv" });
    const ventana = el("input", { type: "number", min: 1, placeholder: "automática" });
    const cajaArchivos = el("div", { style: "display:none", class: "g2" }, el("div", {}, el("label", {}, "cuentas.csv (cuenta_id, saldo_inicial, …)"), fc), el("div", {}, el("label", {}, "transacciones.csv (cuenta_origen, cuenta_destino, monto, paso, …)"), ft));
    origen.addEventListener("change", () => { cajaArchivos.style.display = origen.value === "archivos" ? "" : "none"; });
    const msg = el("p", { class: "nota", "aria-live": "polite" }), salida = el("div");
    const boton = el("button", { class: "b", type: "button", onclick: ejecutar }, "Puntuar el lote");

    async function ejecutar() {
      boton.disabled = true; msg.textContent = "Puntuando: Plata → Oro → normalización → red…"; salida.replaceChildren();
      try {
        const cuerpo = { inicio_ventana: ventana.value ? Number(ventana.value) : null };
        if (origen.value === "archivos") {
          if (!fc.files[0] || !ft.files[0]) throw new Error("Seleccione los dos archivos: cuentas.csv y transacciones.csv.");
          if (fc.files[0].size + ft.files[0].size > 75 * 2 ** 20) throw new Error("Los archivos suman más de 75 MB; use src/puntuar_lote.py desde la línea de comandos.");
          cuerpo.cuentas_csv = await fc.files[0].text(); cuerpo.transacciones_csv = await ft.files[0].text();
        } else cuerpo.demo = origen.value.slice(5);
        res = await api("/api/puntuar", cuerpo);
        msg.textContent = `Listo: ${fmt(res.total, 0)} cuentas puntuadas.`;
        pintar();
      } catch (e) { msg.textContent = ""; salida.replaceChildren(el("p", { class: "aviso" }, e.message)); }
      finally { boton.disabled = false; }
    }
    function filas() {
      return res.alertas.filter((a) => (!filtro.nivel || a.nivel === filtro.nivel) && (!filtro.texto || String(a.cuenta_id).includes(filtro.texto.trim()))
        && a.puntaje_riesgo >= filtro.pmin && (!filtro.soloReal || a.es_fraude_real === 1));
    }
    function pintar() {
      const I = res.informe, R = res.resumen_real, tablaCaja = el("div"), conteo = el("p", { class: "nota" });
      const demo = R !== null;
      const cols = [
        { k: "ranking", t: "#", n: true, d: 0 }, { k: "cuenta_id", t: "cuenta", n: true, d: 0, f: (v) => String(v) },
        { k: "puntaje_riesgo", t: "puntaje de la red", n: true, d: 4, ayuda: "σ(z): sirve para ordenar; no es una probabilidad" },
        { k: "probabilidad_estimada", t: "prob. estimada", n: true, f: (v) => pct(v, 1), ayuda: "con corrección de prior" },
        { k: "nivel", t: "nivel", f: (v) => chip(v) },
        { k: "razon_1", t: "razón 1" }, { k: "razon_2", t: "razón 2" }, { k: "razon_3", t: "razón 3" },
        { k: "sin_transacciones", t: "sin transacciones", f: (v) => (v ? "sí" : "no") }];
      if (demo) cols.push({ k: "es_fraude_real", t: "fraude real (demo)", n: true, d: 0 });
      const redibujar = () => {
        const f = filas();
        conteo.textContent = `${fmt(f.length, 0)} cuentas cumplen el filtro (de ${fmt(res.mostrando, 0)} mostradas; el motor puntuó ${fmt(res.total, 0)}).`;
        tablaCaja.replaceChildren(G.tabla(cols, f, { max: 200, alta: true }));
      };
      const ctrl = el("div", { class: "fila-h", style: "margin:10px 0" },
        el("div", {}, el("label", {}, "Nivel"), el("select", { onchange: (e) => { filtro.nivel = e.target.value; redibujar(); } }, [["", "Todos"], ["ALTO", "Alto"], ["MEDIO", "Medio"], ["BAJO", "Bajo"]].map(([v, t]) => el("option", { value: v }, t)))),
        el("div", {}, el("label", {}, "Cuenta contiene"), el("input", { type: "search", placeholder: "ej. 4770", oninput: (e) => { filtro.texto = e.target.value; redibujar(); } })),
        el("div", {}, el("label", {}, "Puntaje mínimo"), el("input", { type: "number", min: 0, max: 1, step: 0.05, value: 0, style: "width:90px", oninput: (e) => { filtro.pmin = Number(e.target.value) || 0; redibujar(); } })),
        demo ? el("div", {}, el("label", { style: "display:flex;gap:6px;align-items:center" }, el("input", { type: "checkbox", onchange: (e) => { filtro.soloReal = e.target.checked; redibujar(); } }), "solo fraudes reales")) : null,
        el("button", { class: "b s", type: "button", onclick: () => descargar("alertas_filtradas.csv", aCsv(cols.map((c) => c.k), filas())) }, "Descargar lo filtrado (CSV)"));
      const driv = I.deriva || {};
      salida.replaceChildren(
        el("div", { class: "tarjeta" }, el("h2", {}, "Resumen del lote"),
          el("div", { class: "kpis" }, G.kpi(fmt(I.cuentas_puntuadas, 0), "cuentas puntuadas"), G.kpi(fmt(I.cuentas_alto, 0), "nivel alto", "pos"), G.kpi(fmt(I.cuentas_medio, 0), "nivel medio"), G.kpi(fmt(I.cuentas_bajo, 0), "nivel bajo"),
            G.kpi(fmt(I.transacciones_rechazadas, 0), "transacciones a cuarentena"), G.kpi(fmt(I.duplicados_colapsados, 0), "duplicados colapsados"),
            G.kpi(driv.estado || "—", `deriva del puntaje (PSI ${fmt(driv.psi_puntaje, 3)})`, driv.estado === "ALERTA" ? "mal" : "")),
          el("p", { class: "nota" }, `Modelo ${I.version_modelo}. La deriva (PSI) compara la distribución del lote con la de entrenamiento: menor a 0.10 estable, 0.10–0.25 vigilar, mayor a 0.25 alerta.`),
          driv.variables_mayor_psi ? el("p", { class: "nota" }, "Variables con mayor PSI: ", Object.entries(driv.variables_mayor_psi).map(([k, v]) => `${k} (${fmt(v, 3)})`).join(", ")) : null,
          demo ? el("div", {}, el("h3", { class: "sub" }, "Qué tan bien ordena (solo en los escenarios de prueba, donde se conoce la etiqueta)"),
            el("div", { class: "kpis" }, [1, 5, 10].map((q) => G.kpi(`${R[`aciertos_top${q}pct`]} de ${R[`revisadas_top${q}pct`]}`, `fraudes en el ${q} % con mayor puntaje (precisión ${pct(R[`aciertos_top${q}pct`] / R[`revisadas_top${q}pct`], 0)})`))),
            el("p", { class: "nota" }, `Prevalencia real del escenario: ${pct(R.prevalencia, 1)}; ${fmt(R.fraudes_reales, 0)} fraudes. Revisar al azar el 1 % encontraría en promedio ${fmt(R.prevalencia * R.revisadas_top1pct, 1)}.`)) : null),
        el("div", { class: "tarjeta" }, el("h2", {}, "Tabla de alertas"), el("p", { class: "nota" }, "Clic en un encabezado para ordenar. La tabla está ordenada por riesgo; «razón 1–3» son las variables que más pesan (oclusión)."), ctrl, conteo, tablaCaja));
      redibujar();
    }
    sec.append(el("div", { class: "tarjeta" }, el("h2", {}, "Puntuar un lote de cuentas"),
      el("p", { class: "nota" }, "El archivo se procesa en su equipo (127.0.0.1) y no se guarda. Puede usar un escenario de prueba o subir cuentas.csv y transacciones.csv con el contrato de datos de la capa Plata."),
      el("div", { class: "fila-h", style: "margin-top:10px" }, el("div", {}, el("label", { for: "origen" }, "Fuente"), origen), el("div", {}, el("label", {}, "Inicio de ventana (día)"), ventana), boton),
      cajaArchivos, msg), salida);
  },
};

/* =============================== ARRANQUE, PESTAÑAS Y TEMA =============================== */
const TABS = [["simulador", "Simulador en vivo"], ["lote", "Lote de cuentas"], ["etapas", "Etapas de datos"], ["desempeno", "Desempeño"],
  ["umbral", "Umbral y costo"], ["entrenamiento", "Entrenamiento"], ["laboratorio", "Laboratorio XOR"], ["documentos", "Documentos"]];

function activar(id) {
  if (!TABS.some(([t]) => t === id)) id = "simulador";
  document.querySelectorAll("nav.pestanas button").forEach((b) => { const on = b.dataset.id === id; b.classList.toggle("on", on); b.setAttribute("aria-selected", on); });
  document.querySelectorAll("section.panel").forEach((s) => s.classList.toggle("on", s.id === `p-${id}`));
  if (!App.montados.has(id)) {
    App.montados.add(id);
    const sec = document.getElementById(`p-${id}`);
    try {
      if (id === "laboratorio") Lab.montar(sec); else App.paneles[id].montar(sec);
    } catch (e) { console.error(e); sec.append(el("p", { class: "aviso" }, `No se pudo construir este panel: ${e.message}`)); }
  }
  try { history.replaceState(null, "", `#${id}`); } catch (_) { /* sin historial en vistas previas */ }
}

function insignias() {
  const E = App.estado, m = E.modelo, caja = document.getElementById("insignias");
  const b = (t, v) => el("span", { class: "insignia" }, `${t} `, el("b", {}, v));
  caja.replaceChildren(m ? b("modelo", m.version) : b("modelo", "sin entrenar"), m ? b("backend", m.backend) : null,
    b("datos", E.datos_reales ? "AMLSim real" : "sintéticos de demostración"), m ? b("sha256", String(m.sha256_modelo).slice(0, 8)) : null);
  const av = document.getElementById("avisos");
  av.replaceChildren(E.datos_reales ? null : el("p", { class: "aviso" }, "Las cifras de esta pantalla provienen de datos sintéticos generados por el proyecto (no del repositorio AMLSim): sirven para ver el sistema funcionando, no para sacar conclusiones sobre fraude real. Con los datos reales: python src/pipeline.py --origen AMLSim-master.zip --backend numpy"));
}

function iniciarTema() {
  const raiz = document.documentElement, boton = document.getElementById("tema");
  try { const t = localStorage.getItem("tema"); if (t === "dark" || t === "light") raiz.setAttribute("data-theme", t); } catch (_) { /* almacenamiento bloqueado */ }
  boton.addEventListener("click", () => {
    const oscuro = raiz.getAttribute("data-theme") === "dark" || (!raiz.hasAttribute("data-theme") && matchMedia("(prefers-color-scheme: dark)").matches);
    const nuevo = oscuro ? "light" : "dark";
    raiz.setAttribute("data-theme", nuevo);
    try { localStorage.setItem("tema", nuevo); } catch (_) { /* sin almacenamiento */ }
    window.dispatchEvent(new Event("tema"));
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  iniciarTema();
  document.getElementById("pestanas").append(...TABS.map(([id, t]) => el("button", { type: "button", role: "tab", "data-id": id, onclick: () => activar(id) }, t)));
  try {
    [App.estado, App.rep] = await Promise.all([api("/api/estado"), api("/api/reportes")]);
  } catch (e) {
    document.getElementById("avisos").append(el("p", { class: "aviso" }, `No se pudo contactar el servidor local: ${e.message}`)); return;
  }
  insignias();
  activar(location.hash.replace("#", "") || "simulador");
  window.addEventListener("hashchange", () => activar(location.hash.replace("#", "")));
});
