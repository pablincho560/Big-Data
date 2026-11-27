"""Pruebas del simulador de casos y de la auditoría interna de la red (src/simulador.py y MotorRiesgo.auditar).

  1. La auditoría reproduce el cálculo a mano: z = a·W + b capa por capa, ReLU, sigmoide; coincide con el puntaje del motor.
  2. La neurona de salida: Σ aᵢ·wᵢ + b = z y σ(z) = puntaje; la probabilidad ajustada cumple la fórmula de odds.
  3. La explicabilidad por oclusión: la caída de logit de cada variable se recalcula a mano.
  4. construir_caso(): el número de transacciones coincide con la fórmula (recepciones, envíos, ciclo).
  5. validar_parametros(): recorta fuera de rango, rechaza texto y no-finitos.
  6. Los casos de demostración: «normal» cae en BAJO y «sospechoso» en ALTO, y el resultado es determinista.
  7. Una cuenta que no existe da un error claro.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from config import ESCENARIOS, ESCENARIO_ENTRENAMIENTO, RUTA_ORO             # noqa: E402
from motor_riesgo import MotorRiesgo                                         # noqa: E402
from simulador import (ID_OBJETIVO, cargar_fondo, construir_caso, presets_desde_oro, puntaje_caso,   # noqa: E402
                       validar_parametros)
from utils import leer_tabla                                                 # noqa: E402

ok = lambda msg: print(f"[OK] {msg}")
motor = MotorRiesgo()
assert hasattr(motor.modelo, "traza"), "esta prueba requiere el modelo NumPy (--backend numpy)"
esc = [e for e in ESCENARIOS if e != ESCENARIO_ENTRENAMIENTO][0]
cuentas, tx, _ = cargar_fondo(esc)
ventana = int(tx["paso"].max())
presets = presets_desde_oro(leer_tabla(RUTA_ORO / "oro_cuentas"), ventana, motor=motor, fondo=(cuentas, tx))

# 1-3) auditoría de un caso sospechoso (activa varias neuronas)
c, t, ID, par = construir_caso(presets["sospechoso"], cuentas, tx)
d = motor.auditar(c, t, ID)
W, b = motor.modelo.W, motor.modelo.b
a = np.array([v["z"] for v in d["variables"]])
assert len(a) == len(motor.columnas) == d["arquitectura"][0]
for k, capa in enumerate(d["capas"]):
    z = a @ W[k] + b[k]
    assert np.allclose(z, capa["z"], atol=1e-9), f"z de la capa {k + 1} no coincide con a·W + b"
    a = np.maximum(z, 0) if k < len(d["capas"]) - 1 else 1 / (1 + np.exp(-z))
    assert np.allclose(a, capa["a"], atol=1e-9), f"activación de la capa {k + 1}"
    if capa["tipo"] == "ReLU":
        assert capa["activas"] == int((np.array(capa["a"]) > 0).sum())
ok(f"auditoría: las {len(d['capas'])} capas (z = a·W + b, ReLU, sigmoide) se reproducen a mano con precisión 1e-9")

S = d["salida"]
assert abs(sum(x["producto"] for x in S["contribuciones"]) - S["suma_productos"]) < 1e-12
assert abs(S["suma_productos"] + S["sesgo"] - S["z"]) < 1e-9
assert abs(1 / (1 + np.exp(-S["z"])) - d["puntaje"]) < 1e-9
odds = d["puntaje"] / (1 - d["puntaje"]) * d["factor_prior"]
assert abs(odds / (1 + odds) - d["probabilidad_estimada"]) < 1e-9
assert d["nivel"] == "ALTO" and d["puntaje"] >= d["umbral_alto"]
ok("neurona de salida: Σ aᵢ·wᵢ + b = z, σ(z) = puntaje y la probabilidad ajustada cumple odds×prevalencia/(1−prevalencia)")

x = np.array([[v["z"] for v in d["variables"]]])
for r in d["razones"][:5] + d["razones"][-2:]:
    j = motor.columnas.index(r["variable"])
    xo = x.copy(); xo[0, j] = 0.0
    lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
    esperado = float(lg(motor.modelo.predict_proba(x))[0] - lg(motor.modelo.predict_proba(xo))[0])
    assert abs(esperado - r["caida_logit"]) < 1e-9, r["variable"]
assert [r["caida_logit"] for r in d["razones"]] == sorted((r["caida_logit"] for r in d["razones"]), reverse=True)
ok("explicabilidad: la caída de logit por oclusión se recalcula a mano para las 5 variables principales y las 2 últimas")

# 4) conteo de transacciones
caso = {"saldo_inicial": 1500, "n_remitentes": 4, "tx_por_remitente": 3, "monto_recibido": 150, "n_destinatarios": 2,
        "tx_por_destinatario": 5, "monto_enviado": 90, "dia_inicio": 10, "dias_actividad": 20, "largo_ciclo": 4, "monto_ciclo": 80}
c2, t2, ID2, p2 = construir_caso(caso, cuentas, tx)
nuevas = t2.iloc[len(tx):]
esperado = 4 * 3 + 2 * 5 + 4
assert len(nuevas) == esperado, (len(nuevas), esperado)
assert int((nuevas["cuenta_destino"] == ID2).sum()) == 4 * 3 + 1 and int((nuevas["cuenta_origen"] == ID2).sum()) == 2 * 5 + 1
assert len(c2) == len(cuentas) + 1 + 4 + 2 + 3 and nuevas["paso"].between(1, ventana).all() and (nuevas["monto"] > 0).all()
ok(f"construir_caso: {esperado} transacciones = 4·3 recepciones + 2·5 envíos + ciclo de 4; contrapartes y rangos correctos")

# 5) validación de parámetros
v = validar_parametros({"monto_enviado": -5, "n_remitentes": 10 ** 6, "largo_ciclo": 1}, ventana)
assert v["monto_enviado"] >= 1 and v["n_remitentes"] <= 200 and 0 <= v["largo_ciclo"] <= 8
for malo in ({"monto_enviado": "abc"}, {"saldo_inicial": float("nan")}, {"n_remitentes": float("inf")}):
    try:
        validar_parametros(malo, ventana); raise AssertionError(f"debió rechazar {malo}")
    except ValueError:
        pass
assert "parametro_inexistente" not in validar_parametros({"parametro_inexistente": 1}, ventana)
ok("validar_parametros: recorta rangos, rechaza texto/NaN/inf e ignora claves desconocidas")

# 6) casos de demostración y determinismo
pn, ps = puntaje_caso(motor, presets["normal"], cuentas, tx), puntaje_caso(motor, presets["sospechoso"], cuentas, tx)
assert pn < motor.umbral_medio and ps >= motor.umbral, (pn, ps)
assert puntaje_caso(motor, presets["sospechoso"], cuentas, tx) == ps
ok(f"casos de demostración: normal = {pn:.3f} (BAJO), sospechoso = {ps:.3f} (ALTO), resultado determinista")
print(f"     (información) pitufeo = {puntaje_caso(motor, presets['pitufeo'], cuentas, tx):.3f}, "
      f"triangulación = {puntaje_caso(motor, presets['triangulacion'], cuentas, tx):.3f}")

# 7) cuenta inexistente
try:
    motor.auditar(c, t, 123456789)
    raise AssertionError("debió fallar")
except ValueError as e:
    assert "no existe" in str(e)
ok("cuenta inexistente: error claro en español")
print("Todas las pruebas del simulador y la auditoría pasaron.")
