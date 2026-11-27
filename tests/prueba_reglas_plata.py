"""Siembra errores a propósito y comprueba que cada regla de Plata aísla exactamente lo esperado.

Como el dataset oficial viene casi limpio, varias reglas no encuentran casos reales; esta prueba demuestra
que funcionan.     python tests/prueba_reglas_plata.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from plata_limpieza import limpiar_cuentas, limpiar_transacciones  # noqa: E402

resultados = []


def verificar(nombre, condicion):
    resultados.append(bool(condicion))
    print(f"[{'OK' if condicion else 'FALLA'}] {nombre}")


# ---------------------------------------------------------------- cuentas con errores sembrados
nodes = pd.DataFrame({
    "nodeid":       ["0",  "1",  "2",  "3",  "abc", "5",  "6",  "6",  "8",  "9"],
    "isFraud":      ["0",  "1",  "0",  "1",  "0",   "2",  "0",  "0",  "1",  "0"],
    "init_balance": ["100", "200", "-5", "300", "50", "10", "20", "20", "",  "40"],
    "fraudStep":    ["-1", "7",  "-1", "-1", "-1",  "-1", "-1", "-1", "-1", "12"],
})
cu, q, n = limpiar_cuentas(nodes, "prueba", "mem")
codigos = q.groupby("regla").size().to_dict() if q is not None else {}
verificar("C1: texto en cuenta_id y nulo en saldo -> cuarentena (2)", codigos.get("C1") == 2)
verificar("C2: es_fraude=2 y saldo negativo -> cuarentena (2)", codigos.get("C2") == 2)
verificar("C3: cuenta_id repetido -> cuarentena (1)", codigos.get("C3") == 1)
verificar("C4: centinela -1 convertido a nulo y marcado como no registrado", cu["paso_fraude"].isna().sum() >= 3 and (cu["paso_fraude"] == -1).sum() == 0)
verificar("C5: cuenta NO fraudulenta con paso de fraude -> paso corregido a nulo", n["C5"] == 1 and cu.loc[cu["cuenta_id"] == 9, "paso_fraude"].isna().all())
verificar("Conciliación de cuentas: bronce = plata + cuarentena", n["bronce"] == n["plata"] + len(q))

# ---------------------------------------------------------------- transacciones con errores sembrados
ids = {0, 1, 2, 3}
tx = pd.DataFrame({
    "sourceNodeId": ["0",   "0",   "1",   "x",   "2",  "0",   "1",   "3",   "3",   "0"],
    "targetNodeId": ["1",   "1",   "2",   "1",   "3",  "99",  "1",   "3",   "0",   "2"],
    "value":        ["100.004", "100.001", "-50", "10", "5", "10", "20", "7", "30.5", ""],
    "time":         ["5",   "5",   "6",   "6",   "0",  "6",   "7",   "8",   "9",   "10"],
})
t, qt, nt = limpiar_transacciones(tx, ids, "prueba", "mem")
cod = qt.groupby("regla").size().to_dict()
verificar("T1: texto en origen y nulo en monto -> cuarentena (2)", cod.get("T1") == 2)
verificar("T2: monto negativo y paso 0 -> cuarentena (2)", cod.get("T2") == 2)
verificar("T3: cuenta destino inexistente -> cuarentena (1)", cod.get("T3") == 1)
verificar("T4: autotransferencia -> cuarentena (2)", cod.get("T4") == 2)
verificar("T5: duplicados (tras redondear al centavo) colapsados en 1 fila con n_registros_origen=2",
          nt["T5"] == 1 and int(t.loc[(t["cuenta_origen"] == 0) & (t["cuenta_destino"] == 1), "n_registros_origen"].iloc[0]) == 2)
verificar("Conciliación de transacciones: bronce = suma n_registros_origen + cuarentena",
          nt["bronce"] == nt["suma_n_registros_origen"] + len(qt))

print(f"\n{sum(resultados)} de {len(resultados)} verificaciones correctas")
sys.exit(0 if all(resultados) else 1)
