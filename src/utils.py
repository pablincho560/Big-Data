"""Utilidades compartidas."""
from pathlib import Path

import numpy as np
import pandas as pd


def guardar_tabla(df: pd.DataFrame, ruta_base: Path) -> None:
    """Guarda Parquet (tipado, comprimido) y una copia CSV para revisión."""
    ruta_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_base.with_suffix(".csv"), index=False)
    try:
        df.to_parquet(ruta_base.with_suffix(".parquet"), index=False)
    except ImportError:
        print(f"  [aviso] pyarrow no está instalado: {ruta_base.name} se guardó solo en CSV")


def leer_tabla(ruta_base: Path) -> pd.DataFrame:
    """Lee Parquet si existe; si no, el CSV."""
    parquet = ruta_base.with_suffix(".parquet")
    if parquet.exists():
        return pd.read_parquet(parquet)
    return pd.read_csv(ruta_base.with_suffix(".csv"))


def signed_log(x):
    """log1p que conserva el signo (sirve para montos, conteos y flujos netos negativos)."""
    x = np.asarray(x, dtype="float64")
    return np.sign(x) * np.log1p(np.abs(x))


def limpiar_json(obj):
    """Convierte a tipos nativos de JSON: NaN/inf -> None, tipos de NumPy/pandas -> int/float/bool/str."""
    if isinstance(obj, dict):
        return {str(k): limpiar_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [limpiar_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return limpiar_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)
    return obj
