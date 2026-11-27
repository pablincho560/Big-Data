"""Pruebas de las estadísticas de Bronce, Plata y Oro (src/estadisticas_etapas.py).

  1. describir(): coincide con numpy/pandas a mano en una serie conocida; ignora NaN; serie vacía.
  2. psi(): ~0 para la misma distribución, grande para una desplazada, simétrico en lo esencial y nunca negativo.
  3. perfil_columnas(): cuenta nulos, no numéricos, únicos y centinelas -1 de un CSV pequeño armado a propósito.
  4. Conciliación con los datos reales de la corrida (requiere haber corrido estadisticas_etapas.py):
       - filas de Bronce = líneas de los CSV;  - Bronce - cuarentena - colapsadas = Plata;
       - cuentas Oro = suma de cuentas Plata;  - prevalencias = fraudes / cuentas;  - validaciones V01.. todas aprobadas;
       - el CSV de reglas suma lo mismo que el JSON.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from config import RUTA_BRONCE, RUTA_ORO, RUTA_REPORTES                       # noqa: E402
from estadisticas_etapas import describir, perfil_columnas, psi               # noqa: E402
from utils import leer_tabla                                                  # noqa: E402

ok = lambda msg: print(f"[OK] {msg}")

# 1) describir
d = describir([1, 2, 3, 4, 100, np.nan])
assert d["n"] == 5 and d["media"] == 22.0 and d["mediana"] == 3.0 and d["min"] == 1 and d["max"] == 100
assert abs(d["desv"] - np.std([1, 2, 3, 4, 100], ddof=1)) < 1e-12 and d["ceros"] == 0 and d["negativos"] == 0
assert describir([np.nan, np.nan]) == {"n": 0}
assert describir([0, 0, -1])["ceros"] == 2 and describir([0, 0, -1])["negativos"] == 1
ok("describir(): media, mediana, desviación muestral (ddof=1), ceros, negativos y NaN correctos")

# 2) PSI
rng = np.random.default_rng(0)
a = rng.normal(0, 1, 20000)
assert psi(a, rng.normal(0, 1, 20000)) < 0.02
assert psi(a, rng.normal(1.0, 1, 20000)) > 0.25
assert psi(a, a) == 0.0 or psi(a, a) < 1e-9
assert psi(a, rng.normal(0.3, 1, 20000)) > psi(a, rng.normal(0.1, 1, 20000)) > 0
ok("psi(): ~0 sin cambio, >0.25 con un desplazamiento de 1 desviación y crece con el desplazamiento")

# 3) perfil de columnas
txt = pd.DataFrame({"monto": ["10", "20", "", "abc", "-1"], "tipo": ["a", "b", "a", "b", "c"], "paso": ["1", "2", "-1", "-1", "3"]})
fil = {f["columna"]: f for f in perfil_columnas(txt, "E", "x.csv")}
assert fil["monto"]["nulos"] == 1 and fil["monto"]["no_numericos"] == 1 and fil["monto"]["centinela_menos1"] == 1
assert fil["tipo"]["tipo"] == "texto" and fil["tipo"]["unicos"] == 3
assert fil["paso"]["centinela_menos1"] == 2 and fil["paso"]["min"] == -1 and fil["paso"]["max"] == 3
ok("perfil_columnas(): nulos, no numéricos, únicos, tipo y centinelas −1 contados a mano")

# 4) conciliación con la corrida
res = json.loads((RUTA_REPORTES / "etapas_resumen.json").read_text(encoding="utf-8"))
oro = leer_tabla(RUTA_ORO / "oro_cuentas")
total_plata = 0
for esc, P in res["plata"]["escenarios"].items():
    bron = RUTA_BRONCE / esc
    n_tx_csv = sum(1 for _ in open(bron / "transactions.csv", encoding="utf-8")) - 1
    n_nodos_csv = sum(1 for _ in open(bron / "nodes.csv", encoding="utf-8")) - 1
    B = res["bronce"][esc]
    assert B["transacciones"]["filas"] == n_tx_csv == P["tx_bronce"], f"{esc}: filas de transacciones de Bronce"
    assert B["cuentas"]["filas"] == n_nodos_csv == P["cuentas_bronce"], f"{esc}: filas de cuentas de Bronce"
    assert P["tx_bronce"] - P["tx_cuarentena"] - P["tx_colapsadas"] == P["tx_plata"], f"{esc}: Bronce - cuarentena - colapsadas != Plata"
    assert P["cuentas_bronce"] - P["cuentas_cuarentena"] == P["cuentas_plata"], f"{esc}: cuentas Bronce - cuarentena != Plata"
    assert abs(P["tasa_perdida_tx"] - (P["tx_bronce"] - P["tx_plata"]) / P["tx_bronce"]) < 1e-9
    g = oro[oro["escenario"] == esc]
    assert len(g) == P["cuentas_plata"], f"{esc}: cuentas en Oro != cuentas en Plata"
    assert abs(g["es_fraude"].mean() - P["prevalencia"]) < 1e-12
    total_plata += P["cuentas_plata"]
assert res["oro"]["n_cuentas"] == total_plata == len(oro)
assert res["oro"]["nulos"] == 0 and res["oro"]["infinitos"] == 0
ok(f"conciliación Bronce → Plata → Oro en {len(res['plata']['escenarios'])} escenarios (filas, cuarentena, colapsos, prevalencia)")

assert all(res["plata"]["validaciones"].values()), [k for k, v in res["plata"]["validaciones"].items() if not v]
ok(f"las {len(res['plata']['validaciones'])} validaciones automáticas de Plata están aprobadas")

reglas = pd.read_csv(RUTA_REPORTES / "etapas_plata_reglas.csv")
assert len(reglas) == len(res["plata"]["reglas"])
assert reglas["registros"].sum() == sum(r["registros"] for r in res["plata"]["reglas"])
ok("etapas_plata_reglas.csv coincide con etapas_resumen.json")

ps = pd.read_csv(RUTA_REPORTES / "etapas_oro_psi_escenarios.csv")
assert (ps["psi"] >= 0).all() and ps["variable"].nunique() >= 28
ok(f"PSI: {len(ps)} valores no negativos en {ps['variable'].nunique()} variables")
print("Todas las pruebas de etapas pasaron.")
