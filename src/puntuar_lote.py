"""Puntuación por lote (por ejemplo, un proceso nocturno sobre la ventana móvil de transacciones).

    python src/puntuar_lote.py --cuentas cuentas.csv --transacciones transacciones.csv --salida salida/

Genera en la carpeta de salida:
    alertas_<fecha>.csv   cuentas ordenadas por puntaje, con nivel y razones (lo que revisa cumplimiento)
    informe_<fecha>.json  trazabilidad: versión del modelo, conteos, rechazos y estado de deriva (auditoría)
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from motor_riesgo import MotorRiesgo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuentas", required=True)
    ap.add_argument("--transacciones", required=True)
    ap.add_argument("--salida", default="salida")
    ap.add_argument("--inicio-ventana", help="AAAA-MM-DD; por defecto, la fecha mínima de las transacciones")
    a = ap.parse_args()

    motor = MotorRiesgo()
    alertas, informe = motor.puntuar(pd.read_csv(a.cuentas), pd.read_csv(a.transacciones), a.inicio_ventana)
    sello = datetime.now().strftime("%Y%m%d_%H%M%S")
    carpeta = Path(a.salida); carpeta.mkdir(parents=True, exist_ok=True)
    alertas.to_csv(carpeta / f"alertas_{sello}.csv", index=False)
    informe["generado"] = datetime.now().isoformat(timespec="seconds")
    (carpeta / f"informe_{sello}.json").write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in informe.items() if k != "deriva"}, indent=2, ensure_ascii=False))
    print("Deriva:", informe["deriva"]["estado"], "| PSI puntaje:", informe["deriva"]["psi_puntaje"])
    print(f"Archivos en {carpeta}/")


if __name__ == "__main__":
    main()
