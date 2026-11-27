"""Genera 3 escenarios sintéticos con el MISMO formato crudo de AMLSim (nodes.csv / transactions.csv),
con duplicados, autotransferencias y el centinela -1. Sirve para probar el pipeline sin descargar nada.

    python tests/datos_sinteticos.py [n_cuentas]          # escribe data/origen_sintetico/<escenario>/{nodes,transactions}.csv
    python src/bronce_ingesta.py --origen data/origen_sintetico   # y de ahí Bronce, con manifiesto y SHA-256

Los archivos se escriben en una carpeta de ORIGEN (no directamente en data/bronce/) para que Bronce pase por la misma ingesta
inmutable que los datos oficiales. La marca SINTETICO.txt hace que el manifiesto diga «sintetico: true» y que la interfaz y los
documentos avisen que las cifras no son de AMLSim oficial.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
ESCENARIOS = {"20K_fanin200cycle200": (40, 40), "20K_fanin200": (40, 0), "20K_cycle200": (0, 40)}


def generar(n, n_fanin, n_ciclos, semilla):
    rng = np.random.default_rng(semilla)
    es_fraude = np.zeros(n, dtype=int)
    reserva = list(rng.permutation(n))
    tx = []

    def monto_fraude():
        return rng.uniform(20, 99) if rng.random() < 0.5 else rng.uniform(100, 600)

    for _ in range(n_fanin):                               # pitufeo: muchos -> uno
        k = int(rng.integers(6, 13))
        grupo = [reserva.pop() for _ in range(k + 1)]
        es_fraude[grupo] = 1
        t0 = int(rng.integers(1, 120))
        for s in grupo[1:]:
            for _ in range(int(rng.integers(1, 3))):
                tx.append((s, grupo[0], monto_fraude(), t0 + int(rng.integers(0, 5))))
        destino = int(rng.integers(0, n))                  # el nodo central reenvía lo acumulado (fan-in -> salida)
        if destino != grupo[0]:
            tx.append((grupo[0], destino, rng.uniform(300, 900), t0 + 6))
    for _ in range(n_ciclos):                              # triangulación: A -> B -> C -> ... -> A
        k = int(rng.integers(3, 5))                        # ciclos de 3 o 4 cuentas (los que capta oro_variables)
        grupo = [reserva.pop() for _ in range(k)]
        es_fraude[grupo] = 1
        t0 = int(rng.integers(1, 120))
        for i in range(k):
            tx.append((grupo[i], grupo[(i + 1) % k], monto_fraude(), t0 + i))

    for _ in range(n * 6):                                 # tráfico normal (también lo hacen las fraudulentas)
        a, b = rng.integers(0, n, 2)
        tx.append((a, b, rng.uniform(100.04, 599.91), int(rng.integers(1, 150))))

    tx = pd.DataFrame(tx, columns=["sourceNodeId", "targetNodeId", "value", "time"])
    tx["value"] = tx["value"].round(4)
    tx = tx[tx.sourceNodeId != tx.targetNodeId]
    fraudes = tx[tx.sourceNodeId.isin(np.where(es_fraude)[0])]
    tx = pd.concat([tx, fraudes.sample(frac=0.12, random_state=semilla),   # duplicados exactos (solo fraude)
                    pd.DataFrame({"sourceNodeId": [5] * 15, "targetNodeId": [5] * 15,
                                  "value": [200.0] * 15, "time": [10] * 15})], ignore_index=True)
    tx["value"] = tx["value"].round(2)
    tx = tx.sample(frac=1, random_state=semilla).reset_index(drop=True)

    paso = np.where((es_fraude == 1) & (rng.random(n) < 0.5), rng.integers(1, 150, n), -1)
    nodes = pd.DataFrame({"nodeid": np.arange(n), "isFraud": es_fraude,
                          "init_balance": rng.uniform(1000, 5000, n).round(2), "fraudStep": paso})
    return nodes, tx


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    for i, (esc, (nf, nc)) in enumerate(ESCENARIOS.items()):
        carpeta = RAIZ / "data" / "origen_sintetico" / esc
        carpeta.mkdir(parents=True, exist_ok=True)
        nodes, tx = generar(n, nf, nc, semilla=100 + i)
        nodes.to_csv(carpeta / "nodes.csv", index=False)
        tx.to_csv(carpeta / "transactions.csv", index=False)
        print(f"{esc}: {len(nodes):,} cuentas ({nodes.isFraud.mean():.1%} fraude), {len(tx):,} transacciones")
    (RAIZ / "data" / "origen_sintetico" / "SINTETICO.txt").write_text(
        "Datos SINTÉTICOS generados por tests/datos_sinteticos.py con el formato crudo de AMLSim. No son del repositorio de IBM.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
