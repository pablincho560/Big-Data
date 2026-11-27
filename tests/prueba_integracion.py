"""Pruebas de integración del motor de riesgo (requiere haber corrido el pipeline: Bronce -> ... -> Modelo).

  1. Sin sesgo entrenamiento/producción: el motor reproduce los puntajes que generó el pipeline.
  2. Datos sucios: se rechazan y se reportan; las cuentas válidas se puntúan igual.
  3. Entrada por fecha (en lugar de `paso`): misma puntuación.
  4. Cuenta sin transacciones: se puntúa y queda marcada.
  5. Integridad: un modelo alterado no se carga.
  6. Monitoreo: datos distorsionados activan la deriva; los normales no.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from config import RUTA_MODELOS, RUTA_REPORTES                      # noqa: E402
from motor_riesgo import MotorRiesgo                                # noqa: E402

ESC = "20K_fanin200"
ok = lambda msg: print(f"[OK] {msg}")


def crudo():
    d = RAIZ / "data" / "bronce" / ESC
    nodes, tx = pd.read_csv(d / "nodes.csv"), pd.read_csv(d / "transactions.csv")
    cuentas = nodes.rename(columns={"nodeid": "cuenta_id", "init_balance": "saldo_inicial"})[["cuenta_id", "saldo_inicial"]]
    t = tx.rename(columns={"sourceNodeId": "cuenta_origen", "targetNodeId": "cuenta_destino",
                           "value": "monto", "time": "paso"})
    return nodes, cuentas, t


nodes, cuentas, tx = crudo()
motor = MotorRiesgo()

# 1) sin sesgo entrenamiento / producción
alertas, inf = motor.puntuar(cuentas, tx)
ref = pd.read_csv(RUTA_REPORTES / f"puntajes_{ESC}.csv").set_index("cuenta_id")["puntaje_riesgo"]
comp = alertas.set_index("cuenta_id")["puntaje_riesgo"].reindex(ref.index)
dif = (comp - ref).abs().max()
assert dif < 1e-3, f"el motor difiere del pipeline (dif máx = {dif})"
ok(f"puntajes del motor = puntajes del pipeline en {len(ref):,} cuentas (dif. máx = {dif:.1e})")

y = nodes.set_index("nodeid")["isFraud"].reindex(alertas["cuenta_id"]).to_numpy()
k = int(0.05 * len(y))
print(f"     (información) recall en el top 5 %: {y[:k].sum() / y.sum():.1%}, precisión: {y[:k].mean():.1%}")

# 2) datos sucios
sucio = pd.concat([tx, pd.DataFrame({"cuenta_origen": [0, 1, 999999, 3, 4], "cuenta_destino": [2, 1, 0, 5, 6],
                                     "monto": [-5, 50, 80, np.nan, 90], "paso": [1, 1, 1, 1, 0]})], ignore_index=True)
cuentas_sucias = pd.concat([cuentas, pd.DataFrame({"cuenta_id": [0, 20001], "saldo_inicial": [10, -3]})])
al2, inf2 = motor.puntuar(cuentas_sucias, sucio)
assert inf2["transacciones_rechazadas"] >= 5 and inf2["cuentas_rechazadas"] == 2
a, b = alertas.set_index("cuenta_id")["puntaje_riesgo"], al2.set_index("cuenta_id")["puntaje_riesgo"]
assert (a - b.reindex(a.index)).abs().max() < 1e-3
ok(f"datos sucios: {inf2['transacciones_rechazadas']} transacciones y {inf2['cuentas_rechazadas']} cuentas rechazadas; el resto no cambia")

# 3) entrada por fecha
tf = tx.drop(columns="paso").assign(fecha=pd.Timestamp("2017-01-01") + pd.to_timedelta(tx["paso"] - 1, unit="D"))
al3, _ = motor.puntuar(cuentas, tf)
assert (a - al3.set_index("cuenta_id")["puntaje_riesgo"].reindex(a.index)).abs().max() < 1e-3
ok("entrada por fecha equivale a entrada por paso")

# 4) cuenta sin transacciones
aislada = pd.concat([cuentas, pd.DataFrame({"cuenta_id": [777777], "saldo_inicial": [1000.0]})])
al4, _ = motor.puntuar(aislada, tx)
fila = al4[al4["cuenta_id"] == 777777].iloc[0]
assert bool(fila["sin_transacciones"])
ok(f"cuenta sin transacciones puntuada ({fila['puntaje_riesgo']:.3f}) y marcada")

# 5) integridad
tmp = Path(tempfile.mkdtemp())
for f in RUTA_MODELOS.iterdir():
    if f.is_file():
        shutil.copy(f, tmp / f.name)
arch = tmp / motor.meta["archivo_modelo"]
arch.write_bytes(arch.read_bytes() + b"\x00")
try:
    MotorRiesgo(tmp)
    raise SystemExit("[FALLA] cargó un modelo alterado")
except RuntimeError:
    ok("un modelo alterado se rechaza (SHA-256)")
shutil.rmtree(tmp)

# 6) deriva
assert inf["deriva"]["estado"] != "ALERTA"
raro = tx.assign(monto=tx["monto"] * 8)
_, inf6 = motor.puntuar(cuentas, raro)
assert inf6["deriva"]["estado"] == "ALERTA"
ok(f"deriva: normal = {inf['deriva']['estado']} (PSI {inf['deriva']['psi_puntaje']}), "
   f"montos x8 = {inf6['deriva']['estado']} (PSI {inf6['deriva']['psi_puntaje']})")
print("\nPruebas de integración: todas correctas")
