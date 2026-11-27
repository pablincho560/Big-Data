"use strict";
/* Laboratorio: una red densa 2 → h → 1 aprende XOR en el navegador, con las MISMAS ecuaciones de src/red_densa_numpy.py.

   Para cada época se calcula (lote completo de 4 puntos):
     z1 = X·W1 + b1        a1 = f(z1)        z2 = a1·W2 + b2        p = σ(z2)
     J  = −(1/n) Σ [ y·ln p + (1−y)·ln(1−p) ]
     dz2 = (p − y)/n       dW2 = a1ᵀ·dz2     db2 = Σ dz2
     da1 = dz2·W2ᵀ         dz1 = da1 ⊙ f′(z1)   dW1 = Xᵀ·dz1   db1 = Σ dz1
     w ← w − η·∇J   (descenso de gradiente)   o   Adam (m, v, corrección de sesgo)
   Todo el núcleo numérico (clase Red) es independiente del DOM: se prueba con node (tests/prueba_laboratorio.js).
*/
const Lab = (() => {
  function mulberry32(semilla) {                       // generador pseudoaleatorio reproducible
    let a = semilla | 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function normal(rng) { let u = 0, v = 0; while (!u) u = rng(); while (!v) v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const sigmoide = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const ACT = {
    tanh: { f: Math.tanh, df: (z, a) => 1 - a * a },
    relu: { f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0) },
  };
  const XOR = { X: [[0, 0], [0, 1], [1, 0], [1, 1]], y: [0, 1, 1, 0] };
  const matriz = (f, c, g) => Array.from({ length: f }, () => Array.from({ length: c }, g));

  class Red {
    constructor({ ocultas = 8, activacion = "tanh", semilla = 1, lr = 0.5, optimizador = "gd" } = {}) {
      Object.assign(this, { h: ocultas, activacion, semilla, lr, optimizador, beta1: 0.9, beta2: 0.999, eps: 1e-8, t: 0 });
      const rng = mulberry32(semilla), n1 = activacion === "relu" ? Math.sqrt(2 / 2) : Math.sqrt(2 / (2 + ocultas)), n2 = Math.sqrt(2 / (ocultas + 1));
      this.W1 = matriz(2, ocultas, () => normal(rng) * n1);
      this.b1 = Array(ocultas).fill(activacion === "relu" ? 0.1 : 0);   // sesgo > 0 en ReLU: evita que z sea exactamente 0 (el "quiebre" donde la derivada no existe)
      this.W2 = matriz(ocultas, 1, () => normal(rng) * n2);
      this.b2 = [0];
      this.m = this._ceros(); this.v = this._ceros();
    }
    _ceros() { return { W1: matriz(2, this.h, () => 0), b1: Array(this.h).fill(0), W2: matriz(this.h, 1, () => 0), b2: [0] }; }

    forward(X) {
      const f = ACT[this.activacion].f;
      const z1 = X.map((x) => this.b1.map((b, j) => b + x[0] * this.W1[0][j] + x[1] * this.W1[1][j]));
      const a1 = z1.map((fila) => fila.map(f));
      const z2 = a1.map((fila) => this.b2[0] + fila.reduce((s, a, j) => s + a * this.W2[j][0], 0));
      return { z1, a1, z2, p: z2.map(sigmoide) };
    }
    perdida(X, y) {
      const { p } = this.forward(X), e = 1e-12;
      return -p.reduce((s, pi, i) => s + y[i] * Math.log(Math.min(1 - e, Math.max(e, pi))) + (1 - y[i]) * Math.log(Math.min(1 - e, Math.max(e, 1 - pi))), 0) / X.length;
    }
    gradientes(X, y) {
      const n = X.length, { df } = ACT[this.activacion], { z1, a1, p } = this.forward(X);
      const dz2 = p.map((pi, i) => (pi - y[i]) / n);
      const dW2 = matriz(this.h, 1, (_, j) => 0), dW1 = matriz(2, this.h, () => 0), db1 = Array(this.h).fill(0);
      let db2 = 0;
      for (let i = 0; i < n; i++) {
        db2 += dz2[i];
        for (let j = 0; j < this.h; j++) {
          dW2[j][0] += a1[i][j] * dz2[i];
          const dz1 = dz2[i] * this.W2[j][0] * df(z1[i][j], a1[i][j]);       // da1 = dz2·W2ᵀ  y  dz1 = da1 ⊙ f′(z1)
          db1[j] += dz1; dW1[0][j] += X[i][0] * dz1; dW1[1][j] += X[i][1] * dz1;
        }
      }
      return { W1: dW1, b1: db1, W2: dW2, b2: [db2] };
    }
    paso(X, y) {
      const g = this.gradientes(X, y);
      this.t += 1;
      for (const nom of ["W1", "b1", "W2", "b2"]) {
        const P = this[nom], G_ = g[nom], M = this.m[nom], V = this.v[nom];
        const tocar = (i, j) => {
          const gr = j === null ? G_[i] : G_[i][j];
          let delta;
          if (this.optimizador === "adam") {
            const mm = j === null ? (M[i] = this.beta1 * M[i] + (1 - this.beta1) * gr) : (M[i][j] = this.beta1 * M[i][j] + (1 - this.beta1) * gr);
            const vv = j === null ? (V[i] = this.beta2 * V[i] + (1 - this.beta2) * gr * gr) : (V[i][j] = this.beta2 * V[i][j] + (1 - this.beta2) * gr * gr);
            delta = this.lr * (mm / (1 - Math.pow(this.beta1, this.t))) / (Math.sqrt(vv / (1 - Math.pow(this.beta2, this.t))) + this.eps);
          } else delta = this.lr * gr;
          if (j === null) P[i] -= delta; else P[i][j] -= delta;
        };
        P.forEach((fila, i) => (Array.isArray(fila) ? fila.forEach((_, j) => tocar(i, j)) : tocar(i, null)));
      }
      return g;
    }
    /* Verificación de gradientes por diferencias centrales: (J(w+ε) − J(w−ε)) / 2ε contra la fórmula analítica. */
    verificar(X, y, eps = 1e-5) {
      const g = this.gradientes(X, y);
      let maximo = 0, n = 0;
      for (const nom of ["W1", "b1", "W2", "b2"]) {
        const P = this[nom];
        const una = (i, j) => {
          const ref = j === null ? P[i] : P[i][j], ana = j === null ? g[nom][i] : g[nom][i][j];
          const poner = (v) => { if (j === null) P[i] = v; else P[i][j] = v; };
          poner(ref + eps); const jp = this.perdida(X, y);
          poner(ref - eps); const jm = this.perdida(X, y);
          poner(ref);
          const num = (jp - jm) / (2 * eps);
          maximo = Math.max(maximo, Math.abs(ana - num) / Math.max(1e-8, Math.abs(ana) + Math.abs(num)));
          n += 1;
        };
        P.forEach((fila, i) => (Array.isArray(fila) ? fila.forEach((_, j) => una(i, j)) : una(i, null)));
      }
      return { error_relativo_max: maximo, parametros_verificados: n };
    }
    /* Un solo ejemplo, con todas las cantidades intermedias (para seguirlas a mano). */
    traza(x, yi) {
      const f = ACT[this.activacion], z1 = this.b1.map((b, j) => b + x[0] * this.W1[0][j] + x[1] * this.W1[1][j]);
      const a1 = z1.map(f.f), z2 = this.b2[0] + a1.reduce((s, a, j) => s + a * this.W2[j][0], 0), p = sigmoide(z2);
      const dz2 = p - yi, da1 = this.W2.map((w) => w[0] * dz2), dz1 = da1.map((d, j) => d * f.df(z1[j], a1[j]));
      return { x, y: yi, z1, a1, z2, p, perdida: -(yi * Math.log(p) + (1 - yi) * Math.log(1 - p)), dz2, dW2: a1.map((a) => a * dz2), da1, dz1, dW1: [dz1.map((d) => x[0] * d), dz1.map((d) => x[1] * d)] };
    }
    exactitud(X, y) { const { p } = this.forward(X); return p.reduce((s, pi, i) => s + ((pi >= 0.5 ? 1 : 0) === y[i] ? 1 : 0), 0) / X.length; }
    normas(X, y) {
      const g = this.gradientes(X, y), nor = (M) => Math.sqrt(M.flat().reduce((s, v) => s + v * v, 0));
      return { capa1: Math.sqrt(nor(g.W1) ** 2 + nor([g.b1]) ** 2), capa2: Math.sqrt(nor(g.W2) ** 2 + g.b2[0] ** 2) };
    }
  }

  /* ---------------------------- interfaz (solo en el navegador) ---------------------------- */
  function montar(cont) {
    const el = G.el, { X, y } = XOR;
    let red, hist, corriendo = false, marco = null;
    const cfg = { ocultas: 8, activacion: "tanh", optimizador: "gd", lr: 0.5, semilla: 3, porCuadro: 25, maxEpocas: 8000 };
    const reiniciar = () => { red = new Red(cfg); hist = { epoca: [], perdida: [], g1: [], g2: [], exactitud: [] }; registrar(); pintarTodo(); };
    function registrar() {
      const n = red.normas(X, y);
      hist.epoca.push(hist.epoca.length); hist.perdida.push(red.perdida(X, y)); hist.g1.push(n.capa1); hist.g2.push(n.capa2); hist.exactitud.push(red.exactitud(X, y));
    }
    const avanzar = (k) => { for (let i = 0; i < k; i++) { red.paso(X, y); registrar(); } };

    const cv = el("canvas", { width: 320, height: 320, class: "calor", style: "width:320px;max-width:100%;image-rendering:auto", role: "img", "aria-label": "Frontera de decisión de la red sobre el plano (x1, x2)" });
    const gPerd = el("div"), gGrad = el("div"), lectura = el("div"), pasoCaja = el("div"), estado = el("p", { class: "nota", "aria-live": "polite" });
    const campo = (et, ctrl) => el("div", { class: "campo" }, el("label", {}, et), ctrl);
    const sel = (op, val, fn) => { const s = el("select", { onchange: (e) => fn(e.target.value) }, op.map(([v, t]) => el("option", { value: v, selected: String(v) === String(val) }, t))); return s; };
    const num = (val, fn, min, max, paso) => el("input", { type: "number", value: val, min, max, step: paso, onchange: (e) => fn(+e.target.value) });
    const btn = (t, fn, s = true) => el("button", { class: `b ${s ? "s" : ""}`, type: "button", onclick: fn }, t);
    const bPlay = btn("Entrenar", () => alternar(), false);

    function colorFondo(p) { const a = G.css("--s1"), b = G.css("--s2"), n = G.css("--superficie"); return p < 0.5 ? G.mezcla(n, a, (0.5 - p) * 2 * 0.85) : G.mezcla(n, b, (p - 0.5) * 2 * 0.85); }
    function pintarFrontera() {
      const c = cv.getContext("2d"), N = 40, lo = -0.4, hi = 1.4, px = cv.width / N, pts = [];
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) pts.push([lo + ((j + 0.5) / N) * (hi - lo), hi - ((i + 0.5) / N) * (hi - lo)]);
      const { p } = red.forward(pts);
      pts.forEach((_, k) => { c.fillStyle = colorFondo(p[k]); c.fillRect((k % N) * px, Math.floor(k / N) * px, px + 1, px + 1); });
      const sx = (v) => ((v - lo) / (hi - lo)) * cv.width, sy = (v) => cv.height - ((v - lo) / (hi - lo)) * cv.height;
      X.forEach((x, i) => { c.beginPath(); c.arc(sx(x[0]), sy(x[1]), 9, 0, 2 * Math.PI); c.fillStyle = y[i] ? G.css("--s2") : G.css("--s1"); c.fill(); c.lineWidth = 3; c.strokeStyle = G.css("--superficie"); c.stroke(); });
    }
    function pintarTodo() {
      pintarFrontera();
      const e = hist.epoca.length - 1;
      G.lineas(gPerd, { series: [{ nombre: "Pérdida J (entropía cruzada)", color: "var(--s1)", x: hist.epoca, y: hist.perdida }], xEt: "época", yEt: "pérdida", ylog: true, alto: 220, ancho: 560, tabla: false, fmtX: (v) => G.fmt(v, 0), xEntero: true });
      G.lineas(gGrad, { series: [{ nombre: "‖∇‖ capa 1 (W1, b1)", color: "var(--s7)", x: hist.epoca, y: hist.g1 }, { nombre: "‖∇‖ capa de salida (W2, b2)", color: "var(--s3)", x: hist.epoca, y: hist.g2 }], xEt: "época", yEt: "norma del gradiente", ylog: true, alto: 220, ancho: 560, tabla: false, fmtX: (v) => G.fmt(v, 0), xEntero: true });
      const { p } = red.forward(X);
      lectura.replaceChildren(
        el("div", { class: "kpis" }, G.kpi(G.fmt(e, 0), "épocas"), G.kpi(G.fmt(hist.perdida[e], 5), "pérdida J"), G.kpi(G.pct(hist.exactitud[e], 0), "exactitud en los 4 puntos"), G.kpi(G.fmt(red.t, 0), "pasos del optimizador")),
        G.tabla([{ k: "x1", t: "x₁", n: true, d: 0 }, { k: "x2", t: "x₂", n: true, d: 0 }, { k: "y", t: "y (XOR)", n: true, d: 0 }, { k: "p", t: "p = σ(z₂)", n: true, d: 4 }, { k: "ok", t: "¿acierta?", f: (v) => el("span", { class: v ? "ok" : "mal" }, v ? "sí" : "no") }],
          X.map((x, i) => ({ x1: x[0], x2: x[1], y: y[i], p: p[i], ok: (p[i] >= 0.5 ? 1 : 0) === y[i] })), { ordenable: false }));
      pintarPaso();
    }
    let muestra = 1;
    function pintarPaso() {
      const t = red.traza(X[muestra], y[muestra]), f = (v) => G.fmt(v, 4);
      const fila = (nom, vals) => el("tr", {}, el("th", {}, nom), vals.map((v) => el("td", { class: "n" }, f(v))));
      pasoCaja.replaceChildren(
        el("div", { class: "fila-h" }, campo("Ejemplo a seguir", sel(X.map((x, i) => [i, `(${x[0]}, ${x[1]}) → y=${y[i]}`]), muestra, (v) => { muestra = +v; pintarPaso(); }))),
        el("div", { class: "desplaza" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "cantidad"), t.z1.map((_, j) => el("th", { class: "n" }, `n${j + 1}`)))),
          el("tbody", {}, fila("z₁ = x·W₁ + b₁", t.z1), fila("a₁ = f(z₁)", t.a1), fila("W₂ (salida)", red.W2.map((w) => w[0])), fila("da₁ = W₂·dz₂", t.da1), fila("dz₁ = da₁ ⊙ f′(z₁)", t.dz1), fila("dW₂ = a₁·dz₂", t.dW2), fila("dW₁ fila x₁", t.dW1[0]), fila("dW₁ fila x₂", t.dW1[1])))),
        el("div", { class: "formula" }, `z₂ = Σ a₁·W₂ + b₂ = ${f(t.z2)}     p = σ(z₂) = ${f(t.p)}     J = ${f(t.perdida)}\ndz₂ = p − y = ${f(t.dz2)}   (con 4 ejemplos el gradiente del lote divide entre n = 4)`));
    }
    function alternar() {
      corriendo = !corriendo; bPlay.textContent = corriendo ? "Pausar" : "Entrenar";
      if (corriendo) bucle(); else if (marco) cancelAnimationFrame(marco);
    }
    function bucle() {
      if (!corriendo) return;
      avanzar(cfg.porCuadro);
      pintarFrontera();
      if (hist.epoca.length % (cfg.porCuadro * 4) < cfg.porCuadro) pintarTodo();
      if (hist.epoca.length >= cfg.maxEpocas || hist.perdida[hist.perdida.length - 1] < 1e-3) { corriendo = false; bPlay.textContent = "Entrenar"; pintarTodo(); estado.textContent = `Detenido en la época ${hist.epoca.length - 1}: ${hist.perdida[hist.perdida.length - 1] < 1e-3 ? "la pérdida bajó de 0.001" : "límite de épocas"}.`; return; }
      marco = requestAnimationFrame(bucle);
    }
    window.addEventListener("tema", () => red && pintarFrontera());

    cont.replaceChildren(
      el("div", { class: "tarjeta" }, el("h2", {}, "Laboratorio: una red que aprende XOR, paso a paso"),
        el("p", { class: "nota" }, "XOR no se puede separar con una recta: sin capa oculta ni no linealidad, ninguna red lo aprende. Aquí ve la misma mecánica que usa el modelo de riesgo (propagación hacia adelante, entropía cruzada, retropropagación, actualización) sobre 4 puntos y unas pocas neuronas. Los colores del fondo son p = σ(z₂): azul → clase 0, naranja → clase 1.")),
      el("div", { class: "cols" },
        el("div", { class: "tarjeta" }, el("h2", {}, "Controles"),
          campo("Neuronas ocultas", sel([[2, "2"], [4, "4"], [8, "8"], [16, "16"]], cfg.ocultas, (v) => { cfg.ocultas = +v; reiniciar(); })),
          campo("Activación oculta", sel([["tanh", "tanh"], ["relu", "ReLU"]], cfg.activacion, (v) => { cfg.activacion = v; reiniciar(); })),
          campo("Optimizador", sel([["gd", "Descenso de gradiente  w ← w − η·∇J"], ["adam", "Adam"]], cfg.optimizador, (v) => { cfg.optimizador = v; cfg.lr = v === "adam" ? 0.05 : 0.5; reiniciar(); })),
          campo("Tasa de aprendizaje η", num(cfg.lr, (v) => { cfg.lr = v; red.lr = v; }, 0.001, 5, 0.01)),
          campo("Semilla (inicialización)", num(cfg.semilla, (v) => { cfg.semilla = v; reiniciar(); }, 1, 9999, 1)),
          el("div", { class: "fila-h" }, bPlay, btn("1 época", () => { avanzar(1); pintarTodo(); }), btn("100 épocas", () => { avanzar(100); pintarTodo(); }), btn("Reiniciar", reiniciar)),
          el("div", { class: "grupo" }, el("h3", {}, "Verificación del gradiente"),
            el("p", { class: "nota" }, "Compara ∂J/∂w de la retropropagación con (J(w+ε) − J(w−ε)) / 2ε para cada parámetro."),
            btn("Verificar gradiente", () => { const r = red.verificar(X, y); estado.textContent = `Gradient checking sobre ${r.parametros_verificados} parámetros: error relativo máximo ${G.fmt(r.error_relativo_max, 3)} ${r.error_relativo_max < 1e-6 ? "(correcto: coincide con las diferencias finitas)" : "(revise la implementación)"}.`; }),
            estado),
          el("div", { style: "margin-top:12px" }, cv)),
        el("div", {},
          el("div", { class: "tarjeta" }, el("h2", {}, "Pérdida y gradientes por época"), gPerd, el("p", { class: "nota" }, "Escala logarítmica. La norma del gradiente cae a medida que la red se acerca a un mínimo; si se queda en cero con la pérdida alta, la red está atascada."), gGrad),
          el("div", { class: "tarjeta" }, el("h2", {}, "Estado actual"), lectura),
          el("div", { class: "tarjeta" }, el("h2", {}, "Un ejemplo, a mano"), el("p", { class: "nota" }, "Todas las cantidades de la retropropagación para un único ejemplo; son las mismas filas que verá en la guía matemática."), pasoCaja))));
    reiniciar();
  }
  return { Red, mulberry32, XOR, montar };
})();
if (typeof module !== "undefined") module.exports = Lab;
