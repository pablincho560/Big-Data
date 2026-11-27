"""Configuración compartida del pipeline AMLSim (Bronce -> Plata -> Oro -> Modelo)."""
from datetime import date
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RUTA_BRONCE = RAIZ / "data" / "bronce"      # <escenario>/nodes.csv y transactions.csv
RUTA_PLATA = RAIZ / "data" / "plata"
RUTA_ORO = RAIZ / "data" / "oro"
RUTA_MODELOS = RAIZ / "modelos"
RUTA_REPORTES = RAIZ / "reportes"

ESCENARIOS = ["20K_fanin200cycle200", "20K_fanin200", "20K_cycle200"]
ESCENARIO_ENTRENAMIENTO = "20K_fanin200cycle200"   # los otros dos se usan solo como prueba

FECHA_BASE = date(2017, 1, 1)                      # convención base_date de AMLSim (1 paso = 1 día)
FECHA_BASE_TS = pd.Timestamp(FECHA_BASE)

UMBRAL_MONTO_PEQUENO = 100.0                       # hallazgo de fuga: monto < 100 solo entre fraudulentas
SEMILLA = 42

# Variables que delatan artefactos del simulador (en la muestra oficial: todo monto < 100 y el 100 % de
# los duplicados exactos ocurren entre cuentas fraudulentas). El modelo se evalúa CON y SIN ellas
# para medir cuánto del desempeño es artefacto y cuánto es patrón real.
FEATURES_FUGA = ["n_montos_pequenos", "prop_montos_pequenos", "min_envio", "min_recepcion",
                 "n_duplicados_colapsados"]

# Columnas de la tabla Oro que NUNCA entran como variable de entrada.
# paso_fraude / fecha_fraude / paso_fraude_registrado no se llevan a Oro porque delatan la etiqueta.
COLUMNAS_NO_FEATURE = ["escenario", "cuenta_id", "es_fraude"]
