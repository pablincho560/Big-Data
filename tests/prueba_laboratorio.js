"use strict";
/* Prueba del núcleo numérico del laboratorio XOR (src/web/laboratorio.js) con node, sin navegador.
   Comprueba: (1) el gradiente analítico coincide con las diferencias centrales, (2) la pérdida baja y XOR se aprende
   para varias semillas, (3) el ejemplo a mano coincide con el lote de tamaño 1, (4) la ejecución es reproducible. */
const path = require("path");
const Lab = require(path.join(__dirname, "..", "src", "web", "laboratorio.js"));
const { X, y } = Lab.XOR;
let fallos = 0;
const ok = (cond, msg) => { console.log(`${cond ? "OK   " : "FALLA"} ${msg}`); if (!cond) fallos++; };

for (const act of ["tanh", "relu"]) {
  const r = new Lab.Red({ ocultas: 8, activacion: act, semilla: 5 });
  const v = r.verificar(X, y);
  ok(v.error_relativo_max < 1e-5, `gradient check (${act}, inicial): error relativo máx = ${v.error_relativo_max.toExponential(2)} sobre ${v.parametros_verificados} parámetros`);
  for (let i = 0; i < 50; i++) r.paso(X, y);
  const v2 = r.verificar(X, y);
  ok(v2.error_relativo_max < 1e-5, `gradient check (${act}, tras 50 pasos): ${v2.error_relativo_max.toExponential(2)}`);
}

for (const [opt, lr, act] of [["gd", 0.5, "tanh"], ["adam", 0.05, "tanh"], ["adam", 0.02, "relu"]]) {
  let conv = 0;
  const semillas = [1, 2, 3, 4, 5, 6, 7, 8];
  for (const s of semillas) {
    const r = new Lab.Red({ ocultas: 8, activacion: act, semilla: s, lr, optimizador: opt });
    const j0 = r.perdida(X, y);
    for (let e = 0; e < 8000 && r.perdida(X, y) > 1e-3; e++) r.paso(X, y);
    if (r.exactitud(X, y) === 1 && r.perdida(X, y) < j0) conv++;
  }
  ok(conv === semillas.length, `XOR aprendido con ${opt}/${act}: ${conv}/${semillas.length} semillas con exactitud 100 %`);
}

const a = new Lab.Red({ ocultas: 4, semilla: 9 });
const t = a.traza([1, 0], 1), g = new Lab.Red({ ocultas: 4, semilla: 9 }).gradientes([[1, 0]], [1]);
const dif = Math.max(...t.dW1[0].map((v, j) => Math.abs(v - g.W1[0][j])), ...t.dW2.map((v, j) => Math.abs(v - g.W2[j][0])));
ok(dif < 1e-12, `traza de un ejemplo = gradiente de un lote de tamaño 1 (diferencia ${dif.toExponential(1)})`);

const r1 = new Lab.Red({ semilla: 4 }), r2 = new Lab.Red({ semilla: 4 });
for (let i = 0; i < 200; i++) { r1.paso(X, y); r2.paso(X, y); }
ok(r1.perdida(X, y) === r2.perdida(X, y), "misma semilla → misma trayectoria (reproducible)");
process.exit(fallos ? 1 : 0);
