"use strict";
/* Paneles de análisis: Etapas de datos, Desempeño, Umbral y costo, Entrenamiento y Documentos.
   Cada panel solo lee los reportes que ya generaron los scripts (reportes/*.json y *.csv): no recalcula nada de la red,
   salvo la matriz de confusión y el costo, que se obtienen de la curva de umbral guardada (101 umbrales de 0.00 a 1.00). */
const fig = (nombre, alt) => el("img", { class: "fig", src: `/figuras/${nombre}`, alt, loading: "lazy" });
const tarjeta = (titulo, ...hijos) => el("div", { class: "tarjeta" }, titulo ? el("h2", {}, titulo) : null, ...hijos);
const sinReporte = (que, como) => el("p", { class: "aviso" }, `Aún no existe ${que}. Genérelo con: ${como}`);
const sel = (opciones, valor, fn, id) => el("select", { id, onchange: (e) => fn(e.target.value) }, opciones.map(([v, t]) => el("option", { value: v, selected: String(v) === String(valor) }, t)));
const campoEt = (et, ctrl) => el("div", {}, el("label", {}, et), ctrl);
const subpestanas = (cont, defs) => {                // pequeñas pestañas internas (Bronce / Plata / Oro, etc.)
  const barra = el("div", { class: "fila-h", style: "margin-bottom:12px;gap:6px", role: "tablist" }), cuerpo = el("div");
  const botones = defs.map(([id, t, fn]) => el("button", { class: "b s", type: "button", role: "tab", onclick: () => ir(id) }, t));
  function ir(id) { botones.forEach((b, i) => b.classList.toggle("on", defs[i][0] === id)); botones.forEach((b, i) => { b.style.borderColor = defs[i][0] === id ? "var(--marca)" : ""; b.style.fontWeight = defs[i][0] === id ? "650" : ""; }); cuerpo.replaceChildren(); defs.find((d) => d[0] === id)[2](cuerpo); }
  barra.append(...botones); cont.append(barra, cuerpo); ir(defs[0][0]);
};
const DESC_COLS = [["n", "n"], ["media", "media"], ["desv", "desv."], ["min", "mín."], ["p5", "p5"], ["p25", "p25"], ["mediana", "mediana"], ["p75", "p75"], ["p95", "p95"], ["p99", "p99"], ["max", "máx."], ["ceros", "ceros"]];
const filaDesc = (nombre, d) => ({ variable: nombre, ...d });
const tablaDesc = (filas) => G.tabla([{ k: "variable", t: "variable" }, ...DESC_COLS.map(([k, t]) => ({ k, t, n: true, d: k === "n" || k === "ceros" ? 0 : 2 }))], filas, { ordenable: false });

/* =============================== ETAPAS DE DATOS =============================== */
App.paneles.etapas = {
  montar(sec) {
    const R = App.rep, ET = R.etapas;
    if (!ET) { sec.append(sinReporte("el resumen de etapas", "python src/estadisticas_etapas.py")); return; }
    const escenarios = Object.keys(ET.plata.escenarios);
    let esc = escenarios[0];
    const P = ET.plata.escenarios;
    sec.append(tarjeta("De los archivos crudos a las variables de la red",
      el("p", { class: "nota" }, "Bronce guarda los archivos tal cual llegaron (inmutables, con huella SHA‑256). Plata aplica las reglas C1–C5 (cuentas) y T1–T5 (transacciones), manda a cuarentena lo inválido y colapsa duplicados. Oro resume cada cuenta en 33 variables; la red usa 28 (se excluyen 5 «de fuga»)."),
      G.tabla([{ k: "esc", t: "escenario" }, { k: "cb", t: "cuentas Bronce", n: true, d: 0 }, { k: "cp", t: "cuentas Plata", n: true, d: 0 }, { k: "cc", t: "cuentas a cuarentena", n: true, d: 0 },
        { k: "tb", t: "transacciones Bronce", n: true, d: 0 }, { k: "tp", t: "transacciones Plata", n: true, d: 0 }, { k: "tc", t: "a cuarentena", n: true, d: 0 }, { k: "td", t: "duplicados colapsados", n: true, d: 0 },
        { k: "perd", t: "pérdida de transacciones", n: true, f: (v) => pct(v, 2) }, { k: "prev", t: "prevalencia de fraude", n: true, f: (v) => pct(v, 2) }],
      escenarios.map((e) => ({ esc: e, cb: P[e].cuentas_bronce, cp: P[e].cuentas_plata, cc: P[e].cuentas_cuarentena, tb: P[e].tx_bronce, tp: P[e].tx_plata, tc: P[e].tx_cuarentena, td: P[e].tx_colapsadas, perd: P[e].tasa_perdida_tx, prev: P[e].prevalencia })), { ordenable: false }),
      R.figuras.includes("etapa_embudo.png") ? fig("etapa_embudo.png", "Embudo Bronce, Plata y cuarentena por escenario") : null));
    const cuerpo = el("div");
    const selEsc = sel(escenarios.map((e) => [e, e]), esc, (v) => { esc = v; sub.recargar(); }, "esc-etapas");
    sec.append(tarjeta(null, el("div", { class: "fila-h" }, campoEt("Escenario", selEsc))), cuerpo);
    const sub = { recargar: () => subpestanas2() };
    const defs = [["bronce", "Bronce", (c) => bronce(c)], ["plata", "Plata", (c) => plata(c)], ["oro", "Oro", (c) => oro(c)]];
    function subpestanas2() { cuerpo.replaceChildren(); subpestanas(cuerpo, defs.map(([id, t, fn]) => [id, t, fn])); }
    subpestanas2();

    function bronce(c) {
      const B = ET.bronce[esc], ca = B.cuentas, tx = B.transacciones;
      c.append(tarjeta("Bronce: lo que llegó, sin tocar",
        B.manifiesto ? el("div", {}, el("p", { class: "nota" }, "Manifiesto de ingesta (huellas SHA‑256 de cada archivo):"), G.tabla([{ k: "archivo", t: "archivo" }, { k: "bytes", t: "bytes", n: true, d: 0 }, { k: "sha256", t: "sha256" }], Object.entries(B.manifiesto.archivos || B.manifiesto).map(([a, v]) => ({ archivo: a, bytes: v.bytes ?? "", sha256: String(v.sha256 ?? v).slice(0, 16) })), { ordenable: false }))
          : el("p", { class: "nota" }, "Sin manifiesto: estos datos son sintéticos (no hay archivos de AMLSim que firmar)."),
        el("h3", { class: "sub" }, "Cuentas (nodes.csv)"),
        el("div", { class: "kpis" }, G.kpi(fmt(ca.filas, 0), "filas"), G.kpi(fmt(ca.ids_duplicados, 0), "ids duplicados", ca.ids_duplicados ? "mal" : "ok"), G.kpi(fmt(ca.fraude, 0), "cuentas fraudulentas"), G.kpi(pct(ca.prevalencia, 2), "prevalencia"),
          G.kpi(fmt(ca.fraude_paso_centinela, 0), "fraudes con paso centinela (−1)"), G.kpi(fmt(ca.no_fraude_con_paso, 0), "no‑fraude con paso (debe ser 0)", ca.no_fraude_con_paso ? "mal" : "ok")),
        tablaDesc([filaDesc("saldo_inicial", ca.saldo)]),
        el("h3", { class: "sub" }, "Transacciones (transactions.csv)"),
        el("div", { class: "kpis" }, G.kpi(fmt(tx.filas, 0), "filas"), G.kpi(fmt(tx.dias_distintos, 0), `días distintos (${fmt(tx.paso_min, 0)}–${fmt(tx.paso_max, 0)})`), G.kpi(fmt(tx.cv_tx_por_dia, 3), "coef. de variación de tx por día"),
          G.kpi(fmt(tx.autotransferencias, 0), "autotransferencias (regla T)"), G.kpi(fmt(tx.duplicados_exactos, 0), "duplicados exactos"), G.kpi(`${fmt(tx.montos_menores_umbral, 0)} (${pct(tx.prop_montos_menores_umbral, 1)})`, `montos < ${fmt(ET.umbral_monto_pequeno, 0)}`),
          G.kpi(fmt(tx.cuentas_inexistentes, 0), "cuentas inexistentes", tx.cuentas_inexistentes ? "mal" : "ok"), G.kpi(fmt(tx.cuentas_sin_transacciones, 0), "cuentas sin transacciones")),
        tablaDesc([filaDesc("monto", tx.monto), filaDesc("tx por día", tx.tx_por_dia), filaDesc("grado de salida", tx.grado_salida), filaDesc("grado de entrada", tx.grado_entrada)]),
        R.figuras.includes("etapa_bronce_distribuciones.png") ? fig("etapa_bronce_distribuciones.png", "Distribuciones de saldo y monto en Bronce") : null));
      const perfil = (R.etapas_bronce_columnas || []).filter((f) => f.escenario === esc);
      if (perfil.length) c.append(tarjeta("Perfil de cada columna de cada archivo (Bronce)",
        el("p", { class: "nota" }, "Nulos, valores no numéricos, únicos y el centinela −1 por columna: el primer control de calidad antes de limpiar."),
        G.tabla([{ k: "archivo", t: "archivo" }, { k: "columna", t: "columna" }, { k: "tipo", t: "tipo" }, { k: "filas", t: "filas", n: true, d: 0 }, { k: "nulos", t: "nulos", n: true, d: 0 }, { k: "no_numericos", t: "no numéricos", n: true, d: 0 },
          { k: "unicos", t: "únicos", n: true, d: 0 }, { k: "min", t: "mín.", n: true, d: 2 }, { k: "mediana", t: "mediana", n: true, d: 2 }, { k: "max", t: "máx.", n: true, d: 2 }, { k: "ceros", t: "ceros", n: true, d: 0 }, { k: "negativos", t: "negativos", n: true, d: 0 }, { k: "centinela_menos1", t: "= −1", n: true, d: 0 }], perfil)));
    }
    function plata(c) {
      const reglas = (ET.plata.reglas || []).filter((r) => r.escenario === esc), pe = P[esc];
      c.append(tarjeta("Plata: reglas, cuarentena y validaciones",
        el("div", { class: "kpis" }, G.kpi(`${fmt(pe.cuentas_bronce, 0)} → ${fmt(pe.cuentas_plata, 0)}`, "cuentas Bronce → Plata"), G.kpi(`${fmt(pe.tx_bronce, 0)} → ${fmt(pe.tx_plata, 0)}`, "transacciones Bronce → Plata"),
          G.kpi(fmt(pe.tx_colapsadas, 0), "duplicados colapsados (se suman en «n_duplicados»)"), G.kpi(pct(pe.tasa_perdida_tx, 2), "pérdida de transacciones"),
          G.kpi(fmt(pe.cuentas_sin_transacciones, 0), "cuentas sin transacciones"), G.kpi(fmt(pe.fraude_con_paso_registrado, 0), "fraudes con paso registrado")),
        el("p", { class: "nota" }, "Cada regla cuenta cuántos registros de Bronce incumplen. Un registro puede incumplir más de una; la cuarentena es la unión, no la suma."),
        G.tabla([{ k: "tabla", t: "tabla" }, { k: "regla", t: "regla" }, { k: "descripcion", t: "qué verifica" }, { k: "registros", t: "registros", n: true, d: 0 }, { k: "pct_de_bronce", t: "% de Bronce", n: true, f: (v) => pct(v / 100, 3) }, { k: "barra", t: "", f: (_, f) => el("div", { class: "barra", style: `width:${Math.min(160, Math.max(2, Math.sqrt(f.registros) * 4))}px` }) }], reglas.map((r) => ({ ...r, barra: 0 })), { ordenable: false }),
        el("h3", { class: "sub" }, `Validaciones automáticas (${Object.values(ET.plata.validaciones).filter(Boolean).length} de ${Object.keys(ET.plata.validaciones).length} aprobadas)`),
        el("div", { class: "g3" }, Object.entries(ET.plata.validaciones).map(([k, v]) => el("div", { class: v ? "ok" : "mal" }, `${v ? "✓" : "✗"} `, el("span", { style: "color:var(--tinta);font-weight:400" }, k)))),
        R.figuras.includes("etapa_plata_reglas.png") ? fig("etapa_plata_reglas.png", "Registros afectados por regla de Plata") : null));
    }
    function oro(c) {
      const O = ET.oro, d = R.etapas_oro_descriptivas || O.descriptivas, v = R.etapas_oro_vif || O.vif, psi = R.etapas_oro_psi_escenarios || [];
      c.append(tarjeta("Oro: 33 variables por cuenta",
        el("div", { class: "kpis" }, G.kpi(fmt(O.n_cuentas, 0), "cuentas (3 escenarios)"), G.kpi(fmt(O.n_variables, 0), "variables"), G.kpi(fmt(O.nulos, 0), "nulos", O.nulos ? "mal" : "ok"), G.kpi(fmt(O.infinitos, 0), "infinitos", O.infinitos ? "mal" : "ok"),
          G.kpi(`${O.vif_mayor_10} de ${O.n_variables - (O.constantes || []).length}`, "variables con VIF > 10"), G.kpi(fmt(O.numero_de_condicion, 0), "número de condición")),
        el("p", { class: "nota" }, `Variable constante excluida de las pruebas: ${(O.constantes || []).join(", ") || "ninguna"}. Variables «de fuga» (5): ${(ET.variables_fuga || []).join(", ")}. Reflejan huellas del simulador (montos pequeños, duplicados) que un banco real no tendría; la red final no las usa.`),
        G.tabla([{ k: "escenario", t: "escenario" }, { k: "cuentas", t: "cuentas", n: true, d: 0 }, { k: "fraudulentas", t: "fraudulentas", n: true, d: 0 }, { k: "prevalencia", t: "prevalencia", n: true, f: (x) => pct(x, 2) }], O.prevalencia_por_escenario, { ordenable: false }),
        R.figuras.includes("etapa_oro_prevalencia.png") ? fig("etapa_oro_prevalencia.png", "Prevalencia de fraude por escenario") : null),
        tarjeta("Estadística descriptiva de cada variable (todas las cuentas)",
          G.tabla([{ k: "variable", t: "variable" }, { k: "es_variable_de_fuga", t: "fuga", f: (x) => (x ? el("span", { class: "mal" }, "sí") : "no") }, { k: "media", t: "media", n: true, d: 2 }, { k: "desv", t: "desv.", n: true, d: 2 }, { k: "min", t: "mín.", n: true, d: 2 }, { k: "mediana", t: "mediana", n: true, d: 2 },
            { k: "max", t: "máx.", n: true, d: 2 }, { k: "pct_ceros", t: "% ceros", n: true, f: (x) => pct(x, 1) }, { k: "asimetria", t: "asimetría", n: true, d: 2 }, { k: "curtosis", t: "curtosis", n: true, d: 2 },
            { k: "media_fraude", t: "media (fraude)", n: true, d: 2 }, { k: "media_no_fraude", t: "media (no fraude)", n: true, d: 2 }], d, { alta: true }),
          R.figuras.includes("etapa_oro_distribuciones.png") ? fig("etapa_oro_distribuciones.png", "Distribuciones de variables Oro por clase") : null),
        tarjeta("Relaciones entre variables",
          el("div", { class: "g2" },
            el("div", {}, el("h3", { class: "sub" }, "Correlación de Spearman con la etiqueta"), (() => { const b = el("div"); G.barrasDiv(b, Object.entries(O.rho_con_etiqueta).slice(0, 14).map(([k, x]) => ({ etiqueta: k, valor: x })), { maximo: 1, dec: 3 }); return b; })(),
              el("p", { class: "nota" }, "Se ven las 14 de mayor valor absoluto; las más altas son justo las «de fuga».")),
            el("div", {}, el("h3", { class: "sub" }, "Pares con |ρ| alto"), G.tabla([{ k: "a", t: "variable A" }, { k: "b", t: "variable B" }, { k: "rho", t: "ρ", n: true, d: 3 }], O.pares_correlacion_alta, { ordenable: false }))),
          R.figuras.includes("etapa_oro_correlacion.png") ? fig("etapa_oro_correlacion.png", "Matriz de correlación de Spearman") : null,
          el("h3", { class: "sub" }, "Multicolinealidad: factor de inflación de la varianza (VIF)"),
          el("p", { class: "nota" }, "VIF mayor a 10 indica que la variable casi se deduce de las demás. Para una red no es un problema de estimación (no interpretamos coeficientes) pero sí de estabilidad de importancias."),
          G.tabla([{ k: "variable", t: "variable" }, { k: "vif", t: "VIF", n: true, d: 1 }, { k: "es_variable_de_fuga", t: "fuga", f: (x) => (x ? "sí" : "no") }], v, { alta: true })),
        tarjeta("Deriva entre escenarios: PSI contra el escenario de entrenamiento",
          el("p", { class: "nota" }, "PSI (índice de estabilidad poblacional) por variable: menor a 0.10 estable, 0.10–0.25 vigilar, mayor a 0.25 alerta. Mide si el escenario de prueba «se parece» al de entrenamiento."),
          (() => {
            const vars = [...new Set(psi.map((r) => r.variable))], escs = [...new Set(psi.map((r) => r.escenario))];
            const fila = (vr) => Object.fromEntries([["variable", vr], ...escs.map((e) => [e, (psi.find((r) => r.variable === vr && r.escenario === e) || {}).psi])]);
            const estado = (x) => (x === undefined ? "—" : el("span", { class: x > 0.25 ? "mal" : x > 0.1 ? "pos" : "ok" }, `${x > 0.25 ? "▲" : x > 0.1 ? "◆" : "●"} ${fmt(x, 3)}`));
            return G.tabla([{ k: "variable", t: "variable" }, ...escs.map((e) => ({ k: e, t: e, n: true, f: estado }))], vars.map(fila), { alta: true });
          })(),
          R.figuras.includes("etapa_oro_psi.png") ? fig("etapa_oro_psi.png", "PSI por variable y escenario") : null));
    }
  },
};

/* =============================== DESEMPEÑO =============================== */
App.paneles.desempeno = {
  montar(sec) {
    const D = App.rep.diagnostico;
    if (!D) { sec.append(sinReporte("el diagnóstico del modelo", "python src/diagnostico_entrenamiento.py")); return; }
    const conjuntos = Object.keys(D.curvas);
    let cj = conjuntos.find((c) => c.includes("fanin")) || conjuntos[0];
    const umbralDesp = App.estado.modelo ? App.estado.modelo.umbral_alto : 0.5;
    let idx = Math.round(umbralDesp * 100);
    const cabecera = el("div"), roc = el("div"), pr = el("div"), conf = el("div"), hist = el("div"), cal = el("div");
    const sliderT = el("input", { type: "range", min: 0, max: 100, step: 1, value: idx, "aria-label": "Umbral de decisión" });
    const lecturaT = el("span", { class: "num" });
    sliderT.addEventListener("input", () => { idx = Number(sliderT.value); pintarUmbral(); });

    function pintar() {
      const C = D.curvas[cj], ca = D.calibracion[cj];
      cabecera.replaceChildren(el("div", { class: "kpis" }, G.kpi(fmt(C.red_densa.roc_auc, 4), "ROC‑AUC red"), G.kpi(fmt(C.red_densa.pr_auc, 4), "PR‑AUC red"), G.kpi(fmt(C.logistica.roc_auc, 4), "ROC‑AUC logística"), G.kpi(fmt(C.logistica.pr_auc, 4), "PR‑AUC logística"),
        G.kpi(pct(C.red_densa.prevalencia, 2), "prevalencia (línea base de PR‑AUC)")),
      el("p", { class: "nota" }, "ROC‑AUC es la probabilidad de que una cuenta fraudulenta reciba más puntaje que una normal. PR‑AUC pesa más cuando el fraude es raro: una red sin información tendría PR‑AUC ≈ prevalencia."));
      G.lineas(roc, { series: [{ nombre: `Red densa (AUC ${fmt(C.red_densa.roc_auc, 3)})`, color: "var(--s7)", x: C.red_densa.roc.fpr, y: C.red_densa.roc.tpr }, { nombre: `Regresión logística (AUC ${fmt(C.logistica.roc_auc, 3)})`, color: "var(--s3)", x: C.logistica.roc.fpr, y: C.logistica.roc.tpr },
        { nombre: "Azar", color: "var(--tinta-2)", dash: "5 4", x: [0, 1], y: [0, 1] }], xEt: "tasa de falsos positivos (1 − especificidad)", yEt: "tasa de verdaderos positivos (recall)", xmin: 0, xmax: 1, ymin: 0, ymax: 1, alto: 300, ancho: 520 });
      G.lineas(pr, { series: [{ nombre: `Red densa (PR‑AUC ${fmt(C.red_densa.pr_auc, 3)})`, color: "var(--s7)", x: C.red_densa.pr.recall, y: C.red_densa.pr.precision }, { nombre: `Regresión logística (PR‑AUC ${fmt(C.logistica.pr_auc, 3)})`, color: "var(--s3)", x: C.logistica.pr.recall, y: C.logistica.pr.precision }],
        xEt: "recall (fraudes detectados)", yEt: "precisión (de las alertas, cuántas son fraude)", xmin: 0, xmax: 1, ymin: 0, ymax: 1, alto: 300, ancho: 520, horizontales: [{ y: C.red_densa.prevalencia, texto: `azar = prevalencia ${pct(C.red_densa.prevalencia, 1)}` }] });
      pintarUmbral();
      const t = (k) => ca[k].tabla.filter((r) => r.n > 0);
      G.lineas(cal, { series: [{ nombre: `Puntaje crudo (ECE ${fmt(ca.crudo.ece, 3)})`, color: "var(--s2)", x: t("crudo").map((r) => r.prob_media), y: t("crudo").map((r) => r.frecuencia_fraude) },
        { nombre: `Probabilidad ajustada por prior (ECE ${fmt(ca.ajustado.ece, 3)})`, color: "var(--s1)", x: t("ajustado").map((r) => r.prob_media), y: t("ajustado").map((r) => r.frecuencia_fraude) },
        { nombre: "Calibración perfecta", color: "var(--tinta-2)", dash: "5 4", x: [0, 1], y: [0, 1] }], xEt: "probabilidad predicha (media del intervalo)", yEt: "frecuencia real de fraude", xmin: 0, xmax: 1, ymin: 0, ymax: 1, alto: 300, ancho: 520 });
    }
    function pintarUmbral() {
      const fila = D.curva_umbral[cj][idx], H = D.histograma_puntajes[cj], tn = fila.tn, fp = fila.fp, fn = fila.fn, tp = fila.tp, total = tn + fp + fn + tp;
      lecturaT.textContent = `umbral = ${fmt(fila.umbral, 2)}`;
      const celda = (v, etiqueta, bueno) => el("div", { style: `background:color-mix(in srgb, var(${bueno ? "--s3" : "--s2"}) ${Math.round(18 + 62 * v / Math.max(1, Math.max(tn, fp, fn, tp)))}%, var(--superficie))` }, el("b", { class: "num", style: "font-size:20px" }, fmt(v, 0)), el("div", { class: "mut", style: "font-size:12px" }, etiqueta));
      conf.replaceChildren(
        el("div", { class: "fila-h" }, el("div", { style: "flex:1;min-width:220px" }, el("label", {}, "Umbral de decisión (alerta si puntaje ≥ umbral)"), sliderT), lecturaT,
          el("button", { class: "b s", type: "button", onclick: () => { idx = Math.round(umbralDesp * 100); sliderT.value = idx; pintarUmbral(); } }, `Volver al umbral desplegado (${fmt(umbralDesp, 2)})`)),
        el("div", { class: "matriz", style: "margin-top:10px" }, el("div", { class: "h" }), el("div", { class: "h" }, "predicho: no fraude"), el("div", { class: "h" }, "predicho: fraude"),
          el("div", { class: "h" }, "real: no fraude"), celda(tn, "verdaderos negativos", true), celda(fp, "falsos positivos", false),
          el("div", { class: "h" }, "real: fraude"), celda(fn, "falsos negativos", false), celda(tp, "verdaderos positivos", true)),
        el("div", { class: "kpis", style: "margin-top:10px" }, G.kpi(pct(fila.precision, 1), "precisión = TP/(TP+FP)"), G.kpi(pct(fila.recall, 1), "recall = TP/(TP+FN)"), G.kpi(pct(fila.especificidad, 1), "especificidad = TN/(TN+FP)"),
          G.kpi(fmt(fila.f1, 3), "F1 = 2PR/(P+R)"), G.kpi(pct(fila.exactitud_balanceada, 1), "exactitud balanceada"), G.kpi(pct(fila.accuracy, 1), "exactitud simple"), G.kpi(`${fmt(fila.alertas, 0)} (${pct(fila.tasa_alertas, 1)})`, "alertas a revisar")),
        el("p", { class: "nota" }, `Con ${fmt(total, 0)} cuentas, la exactitud simple engaña: marcar todas como «no fraude» ya daría ${pct((tn + fp) / total, 1)}. Por eso se mira recall, precisión y PR‑AUC.`));
      G.histograma(hist, { bordes: H.bordes, series: [{ nombre: "No fraude", color: "var(--s1)", valores: H.no_fraude }, { nombre: "Fraude", color: "var(--s2)", valores: H.fraude }], xEt: "puntaje de la red", yEt: "% de cada clase", alto: 240, ancho: 520, verticales: [{ x: fila.umbral, texto: `umbral ${fmt(fila.umbral, 2)}` }] });
    }
    const selC = sel(conjuntos.map((c) => [c, c]), cj, (v) => { cj = v; pintar(); }, "conj-desemp");
    sec.append(tarjeta("Desempeño sobre datos que la red no vio", el("div", { class: "fila-h" }, campoEt("Conjunto de evaluación", selC)),
      el("p", { class: "nota" }, "«validación interna» sale del mismo escenario de entrenamiento (se usó para detener el entrenamiento). Los escenarios de prueba son otros archivos de AMLSim que la red nunca vio: el que importa."), cabecera),
    el("div", { class: "g2" }, tarjeta("Curva ROC", roc), tarjeta("Curva precisión‑recall", pr)),
    el("div", { class: "g2" }, tarjeta("Matriz de confusión y métricas al umbral elegido", conf), tarjeta("Distribución del puntaje por clase", hist)),
    el("div", { class: "g2" },
      tarjeta("Calibración: ¿el puntaje se puede leer como probabilidad?", cal,
        el("p", { class: "nota" }, "Con pesos de clase balanceados la red ve el fraude mucho más frecuente de lo que es: sus puntajes quedan inflados. Corregir el prior (odds × prevalencia/(1 − prevalencia)) acerca la curva a la diagonal sin cambiar el orden de las cuentas.")),
      App.rep.importancia_variables ? tarjeta("Importancia por permutación (caída de PR‑AUC al barajar cada variable)", (() => { const b = el("div"); G.barrasDiv(b, App.rep.importancia_variables.slice(0, 15).map((r) => ({ etiqueta: r.variable, valor: r.caida_pr_auc, sub: `± ${fmt(r.desv, 3)}` })), { dec: 3 }); return b; })(),
        el("p", { class: "nota" }, "Cuánto pierde el modelo cuando se destruye la información de una variable. Variables correlacionadas se reparten el crédito: lea el orden, no los valores exactos.")) : null));
    pintar();
    const M = App.rep.resumen_metricas;
    if (M) sec.append(tarjeta("Resumen de métricas (todos los experimentos)", G.tabla([{ k: "experimento", t: "experimento" }, { k: "modelo", t: "modelo" }, { k: "conjunto", t: "conjunto" }, { k: "pr_auc", t: "PR‑AUC", n: true, d: 4 }, { k: "roc_auc", t: "ROC‑AUC", n: true, d: 4 },
      { k: "recall_top5%", t: "recall @top 5 %", n: true, d: 3 }, { k: "precision_top5%", t: "precisión @top 5 %", n: true, d: 3 }, { k: "recall_top10%", t: "recall @top 10 %", n: true, d: 3 }, { k: "prevalencia", t: "prevalencia", n: true, d: 4 }], M),
      el("p", { class: "nota" }, "«con_variables_de_fuga» usa las 33 variables; «sin_variables_de_fuga» usa las 28 que despliega el motor. La caída entre ambas es el costo de quitar huellas del simulador: la medida honesta del desempeño.")));
    const U = App.rep.estadistica_univariada, MS = App.rep.resumen_multisemilla, BI = App.rep.bootstrap_ic, MC = App.rep.mcnemar;
    if (U || MS || BI || MC) {
      const bloques = [];
      if (U) bloques.push(el("div", {}, el("h3", { class: "sub" }, "Variables que separan fraude de no fraude (Mann‑Whitney, δ de Cliff, Benjamini‑Hochberg)"),
        G.tabla([{ k: "variable", t: "variable" }, { k: "es_variable_de_fuga", t: "fuga", f: (x) => (x ? "sí" : "no") }, { k: "mediana_fraude", t: "mediana fraude", n: true, d: 3 }, { k: "mediana_no_fraude", t: "mediana no fraude", n: true, d: 3 }, { k: "cliffs_delta", t: "δ de Cliff", n: true, d: 3 }, { k: "magnitud", t: "magnitud" }, { k: "p_ajustado_BH", t: "p ajustado (BH)", n: true, d: 4 }],
          U.slice().sort((a, b) => Math.abs(b.cliffs_delta) - Math.abs(a.cliffs_delta)), { alta: true })));
      if (MS) bloques.push(el("div", {}, el("h3", { class: "sub" }, "Red densa frente a regresión logística: repetición con varias semillas (Wilcoxon pareado)"),
        G.tabla([{ k: "experimento", t: "experimento" }, { k: "conjunto", t: "conjunto" }, { k: "metrica", t: "métrica" }, { k: "red_media", t: "red", n: true, d: 4 }, { k: "red_sd", t: "± sd", n: true, d: 4 }, { k: "log_media", t: "logística", n: true, d: 4 }, { k: "log_sd", t: "± sd", n: true, d: 4 },
          { k: "dif_media_red_menos_log", t: "diferencia", n: true, d: 4 }, { k: "p_wilcoxon", t: "p Wilcoxon", n: true, d: 4 }, { k: "semillas_donde_red_gana", t: "semillas donde gana la red", n: true, d: 0 }, { k: "n_semillas", t: "de", n: true, d: 0 }], MS, { ordenable: false })));
      if (BI) bloques.push(el("div", {}, el("h3", { class: "sub" }, "Intervalos de confianza bootstrap del 95 %"),
        G.tabla([{ k: "experimento", t: "experimento" }, { k: "conjunto", t: "conjunto" }, { k: "cantidad", t: "cantidad" }, { k: "estimado", t: "estimado", n: true, d: 4 }, { k: "IC95_inf", t: "IC inf.", n: true, d: 4 }, { k: "IC95_sup", t: "IC sup.", n: true, d: 4 }, { k: "IC_excluye_cero", t: "IC excluye 0", f: (x) => (x === true || x === "True" ? "sí" : "no") }], BI, { ordenable: false })));
      if (MC) bloques.push(el("div", {}, el("h3", { class: "sub" }, "Prueba de McNemar (exacta) sobre los aciertos de cada modelo en su umbral (el que maximiza F1 en validación)"),
        G.tabla([{ k: "experimento", t: "experimento" }, { k: "conjunto", t: "conjunto" }, { k: "red_acierta_log_falla", t: "red acierta, log. falla", n: true, d: 0 }, { k: "log_acierta_red_falla", t: "log. acierta, red falla", n: true, d: 0 }, { k: "p_mcnemar_exacto", t: "p exacto", n: true, d: 4 }], MC, { ordenable: false }),
        el("p", { class: "nota" }, "Precaución: las cuentas de un mismo escenario no son independientes (comparten contrapartes); McNemar supone independencia, así que un p pequeño es indicio, no prueba.")));
      sec.append(tarjeta("Pruebas estadísticas", ...bloques));
    } else sec.append(tarjeta("Pruebas estadísticas", sinReporte("el informe de pruebas estadísticas", "python src/pruebas_estadisticas.py --backend numpy")));
  },
};

/* =============================== UMBRAL Y COSTO =============================== */
App.paneles.umbral = {
  montar(sec) {
    const D = App.rep.diagnostico;
    if (!D) { sec.append(sinReporte("el diagnóstico del modelo", "python src/diagnostico_entrenamiento.py")); return; }
    const conjuntos = Object.keys(D.curva_umbral);
    let cj = conjuntos.find((c) => c.includes("fanin")) || conjuntos[0], cFN = 10, cFP = 1;
    const m = App.estado.modelo || {};
    const grafCosto = el("div"), grafMetricas = el("div"), resumen = el("div");
    const inCFN = el("input", { type: "number", min: 0, step: 1, value: cFN, oninput: (e) => { cFN = Math.max(0, Number(e.target.value) || 0); pintar(); } });
    const inCFP = el("input", { type: "number", min: 0, step: 0.5, value: cFP, oninput: (e) => { cFP = Math.max(0, Number(e.target.value) || 0); pintar(); } });
    function pintar() {
      const T = D.curva_umbral[cj], costo = T.map((r) => cFN * r.fn + cFP * r.fp), n = T[0].tp + T[0].fp + T[0].fn + T[0].tn;
      const iCosto = costo.indexOf(Math.min(...costo)), iF1 = T.reduce((b, r, i) => (r.f1 > T[b].f1 ? i : b), 0);
      const iAlto = Math.round((m.umbral_alto ?? 0.8) * 100), iMedio = Math.round((m.umbral_medio ?? 0.5) * 100);
      const u = T.map((r) => r.umbral);
      G.lineas(grafCosto, { series: [{ nombre: "Costo total (FN×costo_FN + FP×costo_FP)", color: "var(--s1)", x: u, y: costo, area: true }], xEt: "umbral", yEt: "costo total en unidades de costo", xmin: 0, xmax: 1, ymin: 0, alto: 260, ancho: 560,
        verticales: [{ x: T[iCosto].umbral, texto: `mínimo ${fmt(T[iCosto].umbral, 2)}` }], fmtY: (v) => fmt(v, 0) });
      G.lineas(grafMetricas, { series: [{ nombre: "Precisión", color: "var(--s2)", x: u, y: T.map((r) => r.precision) }, { nombre: "Recall", color: "var(--s1)", x: u, y: T.map((r) => r.recall) }, { nombre: "Especificidad", color: "var(--s3)", x: u, y: T.map((r) => r.especificidad) }, { nombre: "F1", color: "var(--s7)", x: u, y: T.map((r) => r.f1) }],
        xEt: "umbral", yEt: "métrica", xmin: 0, xmax: 1, ymin: 0, ymax: 1, alto: 260, ancho: 560, verticales: [{ x: T[iF1].umbral, texto: `F1 máx. ${fmt(T[iF1].umbral, 2)}` }] });
      const filas = [["Mínimo costo con estos costos", iCosto], ["Máximo F1", iF1], [`Umbral «alto» desplegado (${fmt(m.umbral_alto, 3)})`, iAlto], [`Umbral «medio» desplegado (${fmt(m.umbral_medio, 3)})`, iMedio]].map(([nombre, i]) => ({ nombre, ...T[i], costo: costo[i], por_cuenta: costo[i] / n }));
      const base = cFN * (T[0].fn + T[0].tp);                                    // costo de no hacer nada: todo fraude pasa
      resumen.replaceChildren(G.tabla([{ k: "nombre", t: "criterio" }, { k: "umbral", t: "umbral", n: true, d: 2 }, { k: "tp", t: "TP", n: true, d: 0 }, { k: "fp", t: "FP", n: true, d: 0 }, { k: "fn", t: "FN", n: true, d: 0 }, { k: "tn", t: "TN", n: true, d: 0 },
        { k: "precision", t: "precisión", n: true, f: (x) => pct(x, 1) }, { k: "recall", t: "recall", n: true, f: (x) => pct(x, 1) }, { k: "f1", t: "F1", n: true, d: 3 }, { k: "alertas", t: "alertas", n: true, d: 0 }, { k: "costo", t: "costo total", n: true, d: 0 }, { k: "ahorro", t: "ahorro vs no hacer nada", n: true, f: (_, f) => pct(1 - f.costo / base, 1) }], filas, { ordenable: false }),
      el("p", { class: "nota" }, `Regla útil: conviene alertar mientras la precisión de la última alerta supere costo_FP/(costo_FP + costo_FN) = ${pct(cFP / Math.max(1e-9, cFP + cFN), 1)}. Con costo_FN = ${fmt(cFN, 0)} y costo_FP = ${fmt(cFP, 0)}, el umbral de menor costo es ${fmt(T[iCosto].umbral, 2)}: genera ${fmt(T[iCosto].alertas, 0)} alertas y deja pasar ${fmt(T[iCosto].fn, 0)} fraudes. «No hacer nada» costaría ${fmt(base, 0)}. Los costos son supuestos del analista, no datos del banco: cámbielos y vea cómo se mueve el umbral.`));
    }
    sec.append(tarjeta("Umbral de decisión y costo de los errores",
      el("p", { class: "nota" }, "Un falso negativo (fraude que pasa) y un falso positivo (alerta que resulta normal) no cuestan lo mismo. Fije la relación y la curva muestra qué umbral minimiza el costo total. Estos costos son supuestos editables."),
      el("div", { class: "fila-h" }, campoEt("Conjunto", sel(conjuntos.map((c) => [c, c]), cj, (v) => { cj = v; pintar(); })), campoEt("Costo de un falso negativo", inCFN), campoEt("Costo de un falso positivo", inCFP))),
    el("div", { class: "g2" }, tarjeta("Costo total según el umbral", grafCosto), tarjeta("Precisión, recall, especificidad y F1", grafMetricas)), tarjeta("Umbrales candidatos", resumen));
    pintar();
  },
};

/* =============================== ENTRENAMIENTO =============================== */
App.paneles.entrenamiento = {
  montar(sec) {
    const D = App.rep.diagnostico;
    if (!D) { sec.append(sinReporte("el diagnóstico del entrenamiento", "python src/diagnostico_entrenamiento.py")); return; }
    const Hh = D.historia, n = Hh.perdida_entrenamiento.length, ep = Array.from({ length: n }, (_, i) => i + 1), mejor = D.mejor_epoca;
    const porCapa = (M, k) => M.map((f) => f[k]), nCapas = Hh.norma_gradiente[0].length;
    const colCapa = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s7)"];
    const R = D.reproducibilidad, N = D.normalizacion;
    const insig = (ok, texto) => el("span", { class: `ins ${ok ? "ok" : "mal"}` }, `${ok ? "✓" : "✗"} ${texto}`);
    sec.append(tarjeta("Resumen del entrenamiento",
      el("div", { class: "kpis" }, G.kpi(fmt(D.epocas_entrenadas, 0), `épocas (máx. ${D.hiperparametros.epocas_max})`), G.kpi(fmt(mejor, 0), "mejor época (PR‑AUC de validación)"), G.kpi(fmt(D.n_parametros, 0), "parámetros entrenables"),
        G.kpi(`${fmt(D.segundos, 1)} s`, "tiempo (NumPy puro)"), G.kpi(fmt(D.resumen.J_ent_inicial, 4) + " → " + fmt(D.resumen.J_ent_final, 4), "pérdida de entrenamiento"), G.kpi(fmt(D.resumen.J_val_en_mejor, 4), "pérdida de validación en la mejor época"),
        G.kpi(fmt(D.pr_auc_validacion_mejor, 4), "PR‑AUC de validación (mejor)")),
      el("div", { class: "kpis" }, el("div", { class: "kpi" }, insig(D.gradient_check_error_max < 1e-5, `gradient checking: error relativo máx. ${fmt(D.gradient_check_error_max, 3)}`), el("span", {}, "retropropagación contra diferencias centrales (20 parámetros reales)")),
        el("div", { class: "kpi" }, insig(R.comparado && R.coincide, R.comparado ? `reproducible: diferencia máx. ${fmt(R.diferencia_maxima, 3)}` : "reproducibilidad no comparada"), el("span", {}, "reentrenar con la misma semilla da el mismo modelo guardado")),
        el("div", { class: "kpi" }, insig(N.entrenamiento.media_abs_max < 1e-6 && Math.abs(N.entrenamiento.desv_max - 1) < 1e-6, `normalización: |media| ≤ ${fmt(N.entrenamiento.media_abs_max, 2)}, σ ∈ [${fmt(N.entrenamiento.desv_min, 3)}, ${fmt(N.entrenamiento.desv_max, 3)}]`), el("span", {}, "entradas con media 0 y desviación 1 (variables constantes excluidas)"))),
      el("p", { class: "nota" }, `Arquitectura ${D.arquitectura.join("‑")} con activación ReLU en las 3 capas ocultas y sigmoide en la salida. Pérdida: entropía cruzada ponderada por clase (peso fraude ${fmt(D.pesos_clase["1"], 2)}, no fraude ${fmt(D.pesos_clase["0"], 2)}) + L2. Optimizador Adam. Early stopping: se conserva la época ${mejor}, la de mayor PR‑AUC en validación.`)));
    const g = (id) => el("div", { id });
    const gP = g("g-perd"), gA = g("g-acc"), gPR = g("g-pr"), gG = g("g-grad"), gU = g("g-upd"), gD = g("g-dead");
    sec.append(el("div", { class: "g2" }, tarjeta("Pérdida J por época", gP, el("p", { class: "nota" }, "J baja en entrenamiento y se aplana en validación: la distancia entre ambas curvas es el sobreajuste. La línea vertical es la época que se conserva.")),
      tarjeta("Exactitud por época", gA, el("p", { class: "nota" }, "La exactitud simple se infla con clases desbalanceadas; la balanceada promedia el recall de ambas clases.")),
      tarjeta("PR‑AUC de validación (criterio de parada)", gPR), tarjeta("Norma del gradiente ‖∇J‖ por capa", gG, el("p", { class: "nota" }, "Escala logarítmica. Si las capas iniciales tuvieran gradientes órdenes de magnitud menores que la salida, habría desvanecimiento del gradiente; aquí el cociente capa 1 / capa de salida al final es " + fmt(D.resumen.cociente_capa1_capa_salida_final, 2) + ".")),
      tarjeta("Razón de actualización ‖ΔW‖/‖W‖", gU, el("p", { class: "nota" }, "Cuánto cambia cada capa por paso respecto de su tamaño. Referencia práctica: alrededor de 1e‑3; mucho más es inestable, mucho menos, aprendizaje casi detenido.")),
      tarjeta("Fracción de neuronas ReLU muertas", gD, el("p", { class: "nota" }, "Neuronas que valen 0 para todo el lote: no aportan ni reciben gradiente. Una fracción alta indicaría tasa de aprendizaje o inicialización mal elegidas."))));
    const nom = (k) => `capa ${k + 1}${k === nCapas - 1 ? " (salida)" : ""}`;
    G.lineas(gP, { series: [{ nombre: "Entrenamiento", color: "var(--s1)", x: ep, y: Hh.perdida_entrenamiento }, { nombre: "Validación", color: "var(--s2)", x: ep, y: Hh.perdida_validacion }], xEt: "época", yEt: "pérdida J", ymin: 0, alto: 260, ancho: 520, fmtX: (v) => fmt(v, 0), xEntero: true, verticales: [{ x: mejor, texto: `mejor: ${mejor}` }] });
    G.lineas(gA, { series: [{ nombre: "Entrenamiento", color: "var(--s1)", x: ep, y: Hh.accuracy_entrenamiento }, { nombre: "Validación", color: "var(--s2)", x: ep, y: Hh.accuracy_validacion }, { nombre: "Validación balanceada", color: "var(--s7)", x: ep, y: Hh.exactitud_balanceada_validacion }], xEt: "época", yEt: "exactitud", ymin: 0.4, ymax: 1, alto: 260, ancho: 520, fmtX: (v) => fmt(v, 0), xEntero: true, verticales: [{ x: mejor, texto: `mejor: ${mejor}` }] });
    G.lineas(gPR, { series: [{ nombre: "PR‑AUC validación", color: "var(--s7)", x: ep, y: Hh.pr_auc_validacion }], xEt: "época", yEt: "PR‑AUC", ymin: 0, ymax: 1, alto: 260, ancho: 520, fmtX: (v) => fmt(v, 0), xEntero: true, verticales: [{ x: mejor, texto: `mejor: ${mejor}` }] });
    G.lineas(gG, { series: Array.from({ length: nCapas }, (_, k) => ({ nombre: nom(k), color: colCapa[k], x: ep, y: porCapa(Hh.norma_gradiente, k) })), xEt: "época", yEt: "‖∇J‖ (lote de entrenamiento)", ylog: true, alto: 260, ancho: 520, fmtX: (v) => fmt(v, 0), xEntero: true });
    G.lineas(gU, { series: Array.from({ length: nCapas }, (_, k) => ({ nombre: nom(k), color: colCapa[k], x: ep, y: porCapa(Hh.razon_actualizacion, k) })), xEt: "época", yEt: "‖ΔW‖ / ‖W‖", ylog: true, alto: 260, ancho: 520, fmtX: (v) => fmt(v, 0), xEntero: true, horizontales: [{ y: 1e-3, texto: "referencia 1e‑3" }] });
    G.lineas(gD, { series: Array.from({ length: Hh.fraccion_relu_muertas[0].length }, (_, k) => ({ nombre: `capa oculta ${k + 1}`, color: colCapa[k], x: ep, y: porCapa(Hh.fraccion_relu_muertas, k) })), xEt: "época", yEt: "fracción de neuronas muertas", ymin: 0, ymax: 1, alto: 260, ancho: 520, fmtX: (v) => fmt(v, 0), xEntero: true });

    /* parámetros: matrices W y gradientes del lote */
    const calorCaja = el("div"), resCapas = el("div");
    let capa = 0, tipo = "W", pesos = null;
    const pintarCalor = () => {
      const M = pesos[tipo === "W" ? "W" : "dW_lote"][capa], arq = pesos.arquitectura, vars = pesos.variables;
      G.calor(calorCaja, M, { filasEt: (i) => (capa === 0 ? vars[i] : `neurona ${i + 1} de la capa ${capa}`), colsEt: (j) => `neurona ${j + 1} de la capa ${capa + 1}`,
        pie: `${tipo === "W" ? `W${capa + 1}` : `∂J/∂W${capa + 1} (un lote)`}: ${arq[capa]} filas (entradas) × ${arq[capa + 1]} columnas (neuronas). ` });
    };
    const bloquePesos = tarjeta("Pesos y gradientes de la red entrenada", el("p", { class: "nota" }, "Cada celda es un peso (o su gradiente sobre un lote de entrenamiento). Rojo/azul indican signo; la intensidad, magnitud. En la capa 1, una fila entera casi plana significa que la red ignora esa variable."), el("p", { class: "nota" }, "Cargando pesos…"));
    sec.append(bloquePesos);
    api("/api/pesos").then((p) => {
      pesos = p;
      const S = (v, f) => sel(v, f.val, f.fn);
      bloquePesos.replaceChildren(el("h2", {}, "Pesos y gradientes de la red entrenada"),
        el("p", { class: "nota" }, "Cada celda es un peso (o su gradiente sobre un lote de entrenamiento). Rojo/azul indican el signo; la intensidad, la magnitud."),
        el("div", { class: "fila-h" }, campoEt("Capa", S(p.W.map((_, k) => [k, `capa ${k + 1}: ${p.arquitectura[k]} → ${p.arquitectura[k + 1]}`]), { val: capa, fn: (v) => { capa = Number(v); pintarCalor(); } })),
          campoEt("Mostrar", S([["W", "pesos W"], ["dW", `gradiente ∂J/∂W (lote de ${p.lote.n}, ${p.lote.fraude} fraudes, J = ${fmt(p.lote.perdida, 4)})`]], { val: tipo, fn: (v) => { tipo = v; pintarCalor(); } }))),
        calorCaja,
        el("h3", { class: "sub" }, "Resumen por capa"),
        G.tabla([{ k: "capa", t: "capa", n: true, d: 0 }, { k: "forma", t: "forma de W", f: (v) => v.join(" × ") }, { k: "parametros", t: "parámetros", n: true, d: 0 }, { k: "W_media", t: "media de W", n: true, d: 4 }, { k: "W_desv", t: "desv. de W", n: true, d: 4 }, { k: "W_min", t: "mín.", n: true, d: 3 }, { k: "W_max", t: "máx.", n: true, d: 3 },
          { k: "W_norma", t: "‖W‖", n: true, d: 3 }, { k: "dW_norma_lote", t: "‖∂J/∂W‖ (lote)", n: true, d: 5 }, { k: "dW_max_abs_lote", t: "|∂J/∂W| máx.", n: true, d: 5 }, { k: "pesos_casi_cero_pct", t: "% pesos casi 0", n: true, d: 2 }], D.resumen_capas, { ordenable: false }));
      pintarCalor();
    }).catch((e) => bloquePesos.append(el("p", { class: "aviso" }, e.message)));

    /* gradient checking */
    sec.append(tarjeta("Verificación del gradiente (retropropagación vs. diferencias centrales)",
      el("p", { class: "nota" }, "Para 15 pesos y 5 sesgos elegidos al azar se compara ∂J/∂θ de la retropropagación con (J(θ+ε) − J(θ−ε)) / 2ε, ε = 1e‑6, sobre un lote real. Un error relativo menor a 1e‑5 confirma que las derivadas están bien deducidas."),
      G.tabla([{ k: "parametro", t: "parámetro" }, { k: "analitico", t: "analítico (backprop)", n: true, d: 10 }, { k: "numerico", t: "numérico (dif. centrales)", n: true, d: 10 }, { k: "error_relativo", t: "error relativo", n: true, f: (v) => el("span", { class: v < 1e-5 ? "ok" : "mal" }, fmt(v, 2)) }], D.gradient_check_real, { ordenable: false })));

    /* hiperparámetros */
    sec.append(tarjeta("Hiperparámetros y arquitectura",
      el("div", { class: "g2" },
        G.tabla([{ k: "k", t: "hiperparámetro" }, { k: "v", t: "valor", n: true, d: 6 }], Object.entries(D.hiperparametros).map(([k, v]) => ({ k, v })), { ordenable: false }),
        G.tabla([{ k: "capa", t: "capa" }, { k: "forma", t: "entradas → neuronas" }, { k: "p", t: "parámetros (W + b)", n: true, d: 0 }], D.parametros_por_capa.map((p, k) => ({ capa: k + 1 === D.parametros_por_capa.length ? `${k + 1} (salida, σ)` : `${k + 1} (ReLU)`, forma: `${D.arquitectura[k]} → ${D.arquitectura[k + 1]}`, p })), { ordenable: false }))));

    /* mini-traza didáctica */
    const E = App.rep.ejemplo_didactico;
    if (E) {
      const v = (a) => Array.isArray(a) ? `[${a.map((x) => (Array.isArray(x) ? `[${x.map((y) => fmt(y, 6)).join(", ")}]` : fmt(x, 6))).join(", ")}]` : fmt(a, 6);
      sec.append(tarjeta("Un paso de entrenamiento a mano (2 entradas → 2 neuronas ocultas → 1 salida)",
        el("p", { class: "nota" }, `Los mismos pasos que hace la red de ${fmt(D.n_parametros, 0)} parámetros, con números que se pueden verificar con calculadora. Coincide con RedDensaNumpy: ${E.coincide_con_RedDensaNumpy ? "sí" : "NO"}.`),
        el("div", { class: "formula" }, `Datos      x = ${v(E.x)}   y = ${E.y}   η = ${E.lr}\nPesos      W1 = ${v(E.W1)}   b1 = ${v(E.b1)}\n           W2 = ${v(E.W2)}   b2 = ${v(E.b2)}`),
        el("h3", { class: "sub" }, "1. Propagación hacia adelante"),
        el("div", { class: "formula" }, `z1 = x·W1 + b1 = ${v(E.z1)}        a1 = ReLU(z1) = ${v(E.a1)}\nz2 = a1·W2 + b2 = ${v(E.z2)}        p = σ(z2) = ${v(E.p)}\nJ = −[y·ln p + (1−y)·ln(1−p)] = ${v(E.perdida)}`),
        el("h3", { class: "sub" }, "2. Retropropagación (regla de la cadena, de la salida hacia la entrada)"),
        el("div", { class: "formula" }, `dz2 = p − y = ${v(E.dz2)}\ndW2 = a1ᵀ·dz2 = ${v(E.dW2)}      db2 = dz2 = ${v(E.db2)}\nda1 = dz2·W2ᵀ = ${v(E.da1)}\ndz1 = da1 ⊙ 1[z1 > 0] = ${v(E.dz1)}\ndW1 = xᵀ·dz1 = ${v(E.dW1)}      db1 = dz1 = ${v(E.db1)}`),
        el("h3", { class: "sub" }, "3. Corrección de los pesos: w ← w − η·∂J/∂w"),
        el("div", { class: "formula" }, `W1' = ${v(E.W1_nuevo)}   b1' = ${v(E.b1_nuevo)}\nW2' = ${v(E.W2_nuevo)}   b2' = ${v(E.b2_nuevo)}\nNueva pasada: p' = ${v(E.p_nuevo)}   J' = ${v(E.perdida_nueva)}   (J bajó de ${v(E.perdida)} a ${v(E.perdida_nueva)}: el paso corrigió en la dirección correcta)`),
        el("h3", { class: "sub" }, "4. Comprobación numérica de dos derivadas"),
        G.tabla([{ k: "parametro", t: "parámetro" }, { k: "analitico", t: "analítico", n: true, d: 10 }, { k: "numerico", t: "numérico", n: true, d: 10 }], E.verificacion_numerica, { ordenable: false })));
    }
    const nombres = ["curvas_aprendizaje.png", "gradientes_por_capa.png", "matrices_confusion.png", "calibracion.png"].filter((f) => App.rep.figuras.includes(f));
    if (nombres.length) sec.append(tarjeta("Figuras estáticas (versión para el informe)", el("details", {}, el("summary", {}, "Ver las figuras que usa el documento técnico"), nombres.map((f) => fig(f, f.replace(".png", "").replace(/_/g, " "))))));
  },
};

/* =============================== DOCUMENTOS =============================== */
App.paneles.documentos = {
  montar(sec) {
    const E = App.estado, R = App.rep;
    const docs = E.documentos || [];
    sec.append(tarjeta("Documentación del proyecto",
      docs.length ? el("ul", {}, docs.map((d) => el("li", {}, el("a", { href: `/docs/${encodeURIComponent(d)}`, download: d }, d)))) : sinReporte("la documentación", "python src/generar_documentacion.py"),
      el("p", { class: "nota" }, "01 es el informe técnico con resultados; 02 es la guía de sustentación (matemática, código bloque por bloque, trazabilidad, preguntas del profesor). Se regeneran desde los reportes: si cambia los datos o reentrena, vuelva a generarlos.")));
    const reportes = ["resumen_metricas.csv", "importancia_variables.csv", "estadistica_univariada.csv", "resumen_multisemilla.csv", "bootstrap_ic.csv", "mcnemar.csv", "calibracion.csv", "log_entrenamiento.csv", "etapas_bronce_columnas.csv", "etapas_plata_reglas.csv",
      "etapas_oro_descriptivas.csv", "etapas_oro_correlacion_spearman.csv", "etapas_oro_vif.csv", "etapas_oro_psi_escenarios.csv", "diagnostico_entrenamiento.json", "ejemplo_didactico.json", "etapas_resumen.json", "pesos_y_gradientes.json"];
    sec.append(tarjeta("Reportes de datos (CSV y JSON)", el("div", { class: "g3" }, reportes.map((r) => el("a", { href: `/reportes/${r}`, download: r }, r))), el("p", { class: "nota" }, "Si un enlace no abre, ese reporte aún no se generó con el pipeline.")));
    sec.append(tarjeta(`Figuras (${R.figuras.length})`, el("div", { class: "g2" }, R.figuras.map((f) => el("figure", { style: "margin:0" }, fig(f, f.replace(".png", "").replace(/_/g, " ")), el("figcaption", { class: "nota" }, f))))));
  },
};
