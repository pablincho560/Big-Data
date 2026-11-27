"""Capa PLATA: limpieza, tipado, reglas de calidad, cuarentena y validación.

Entrada : data/bronce/<escenario>/nodes.csv y transactions.csv  (crudos, nunca se editan)
Salida  : data/plata/cuentas, data/plata/transacciones, data/plata/cuarentena_*,
          data/plata/_reporte_calidad_plata.json

Reglas (mismas del informe del avance):
  C1 tipado/nulos | C2 dominio | C3 llave única | C4 centinela -1 | C5 paso de fraude incoherente
  T1 tipado/nulos | T2 dominio | T3 integridad referencial | T4 autotransferencia | T5 duplicado exacto
Ningún registro se borra en silencio: lo rechazado va a cuarentena con regla y motivo.
Si alguna validación falla, el proceso termina con error y no publica una Plata dudosa.
"""
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from config import ESCENARIOS, FECHA_BASE_TS, RUTA_BRONCE, RUTA_PLATA
from utils import guardar_tabla


def aislar(df, mascara, regla, motivo, cuarentena, conteos):
    """Manda a cuarentena las filas de `mascara`, registra el conteo y devuelve el resto."""
    mascara = mascara.fillna(False).astype(bool)
    conteos[regla] = int(mascara.sum())
    if mascara.any():
        cuarentena.append(df[mascara].assign(regla=regla, motivo=motivo))
    return df[~mascara]


def limpiar_cuentas(nodes: pd.DataFrame, escenario: str, archivo: str):
    df = nodes.rename(columns={"nodeid": "cuenta_id", "isFraud": "es_fraude",
                               "init_balance": "saldo_inicial", "fraudStep": "paso_fraude"})
    df = df[["cuenta_id", "es_fraude", "saldo_inicial", "paso_fraude"]].copy()
    df.insert(0, "escenario", escenario)
    df["fila_bronce"] = np.arange(len(df))
    df["archivo_origen"] = archivo
    for c in ["cuenta_id", "es_fraude", "saldo_inicial", "paso_fraude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    cuarentena, n = [], {"bronce": len(df)}
    df = aislar(df, df[["cuenta_id", "es_fraude", "saldo_inicial"]].isna().any(axis=1),
                "C1", "Nulo o no numérico en columna obligatoria", cuarentena, n)
    df = aislar(df, ~df["es_fraude"].isin([0, 1]) | (df["saldo_inicial"] < 0),
                "C2", "es_fraude fuera de {0,1} o saldo negativo", cuarentena, n)
    df = aislar(df, df["cuenta_id"].duplicated(keep="first"),
                "C3", "cuenta_id repetido en el escenario", cuarentena, n)

    n["C4"] = int((df["paso_fraude"] == -1).sum())                    # centinela -> nulo real
    df.loc[df["paso_fraude"] == -1, "paso_fraude"] = np.nan
    n["C5"] = int(((df["es_fraude"] == 0) & df["paso_fraude"].notna()).sum())
    df.loc[df["es_fraude"] == 0, "paso_fraude"] = np.nan              # no fraude => sin paso de fraude

    df["paso_fraude_registrado"] = df["paso_fraude"].notna()
    df["fecha_fraude"] = FECHA_BASE_TS + pd.to_timedelta(df["paso_fraude"], unit="D")
    df["saldo_inicial"] = df["saldo_inicial"].round(2)
    df = df.astype({"cuenta_id": "int32", "es_fraude": "int8", "paso_fraude": "Int16"})
    n["plata"] = len(df)
    return df.reset_index(drop=True), (pd.concat(cuarentena) if cuarentena else None), n


def limpiar_transacciones(tx: pd.DataFrame, ids_cuentas: set, escenario: str, archivo: str):
    df = tx.rename(columns={"sourceNodeId": "cuenta_origen", "targetNodeId": "cuenta_destino",
                            "value": "monto", "time": "paso"})
    df = df[["cuenta_origen", "cuenta_destino", "monto", "paso"]].copy()
    df.insert(0, "escenario", escenario)
    df["fila_bronce"] = np.arange(len(df))
    df["archivo_origen"] = archivo
    for c in ["cuenta_origen", "cuenta_destino", "monto", "paso"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    cuarentena, n = [], {"bronce": len(df)}
    df = aislar(df, df[["cuenta_origen", "cuenta_destino", "monto", "paso"]].isna().any(axis=1),
                "T1", "Nulo o no numérico", cuarentena, n)
    df = aislar(df, (df["monto"] <= 0) | (df["paso"] < 1),
                "T2", "monto <= 0 o paso < 1", cuarentena, n)
    df = aislar(df, ~df["cuenta_origen"].isin(ids_cuentas) | ~df["cuenta_destino"].isin(ids_cuentas),
                "T3", "Cuenta origen o destino inexistente", cuarentena, n)
    df = aislar(df, df["cuenta_origen"] == df["cuenta_destino"],
                "T4", "Autotransferencia (origen = destino)", cuarentena, n)

    df["monto"] = df["monto"].round(2)
    llave = ["cuenta_origen", "cuenta_destino", "paso", "monto"]
    df["n_registros_origen"] = df.groupby(llave)["fila_bronce"].transform("size")
    n["T5"] = int((df["n_registros_origen"] > 1).sum() - df.loc[df["n_registros_origen"] > 1, llave].drop_duplicates().shape[0])
    df = df.drop_duplicates(llave, keep="first")                       # T5: colapsar, conservando el conteo

    df["fecha"] = FECHA_BASE_TS + pd.to_timedelta(df["paso"], unit="D")
    df = df.astype({"cuenta_origen": "int32", "cuenta_destino": "int32", "paso": "int16",
                    "n_registros_origen": "int16"})
    n["plata"] = len(df)
    n["suma_n_registros_origen"] = int(df["n_registros_origen"].sum())
    return df.reset_index(drop=True), (pd.concat(cuarentena) if cuarentena else None), n


def validar(cuentas, tx, conc):
    """Contrato de datos: 16 validaciones sobre las tablas + 6 de conciliación."""
    d = {}
    d["V01 cuentas: llave (escenario, cuenta_id) única"] = not cuentas.duplicated(["escenario", "cuenta_id"]).any()
    obligatorias = ["escenario", "cuenta_id", "es_fraude", "saldo_inicial"]
    d["V02 cuentas: sin nulos en obligatorias"] = not cuentas[obligatorias].isna().any().any()
    d["V03 cuentas: es_fraude en {0,1}"] = bool(cuentas["es_fraude"].isin([0, 1]).all())
    d["V04 cuentas: saldo_inicial >= 0"] = bool((cuentas["saldo_inicial"] >= 0).all())
    d["V05 cuentas: no fraude sin paso de fraude"] = bool(cuentas.loc[cuentas["es_fraude"] == 0, "paso_fraude"].isna().all())
    d["V06 cuentas: sin centinela -1"] = not (cuentas["paso_fraude"] == -1).any()
    d["V07 tx: tx_id único"] = bool(tx["tx_id"].is_unique)
    d["V08 tx: sin nulos en obligatorias"] = not tx[["tx_id", "escenario", "cuenta_origen", "cuenta_destino", "monto", "paso"]].isna().any().any()
    d["V09 tx: monto > 0"] = bool((tx["monto"] > 0).all())
    cent = tx["monto"] * 100
    d["V10 tx: monto con máximo 2 decimales"] = bool(((cent - cent.round()).abs() < 1e-6).all())
    d["V11 tx: paso >= 1"] = bool((tx["paso"] >= 1).all())
    d["V12 tx: origen distinto de destino"] = bool((tx["cuenta_origen"] != tx["cuenta_destino"]).all())
    llaves = cuentas[["escenario", "cuenta_id"]]
    for lado, v in [("origen", "V13"), ("destino", "V14")]:
        m = tx.merge(llaves, left_on=["escenario", f"cuenta_{lado}"], right_on=["escenario", "cuenta_id"],
                     how="left", indicator=True)
        d[f"{v} tx: cuenta_{lado} existe en cuentas (FK)"] = bool((m["_merge"] == "both").all())
    d["V15 tx: sin duplicados exactos"] = not tx.duplicated(["escenario", "cuenta_origen", "cuenta_destino", "paso", "monto"]).any()
    d["V16 tx: fecha = FECHA_BASE + paso"] = bool((tx["fecha"] == FECHA_BASE_TS + pd.to_timedelta(tx["paso"], unit="D")).all())
    for esc, c in conc.items():
        d[f"R {esc}: cuentas Bronce = Plata + cuarentena"] = c["cuentas"]["bronce"] == c["cuentas"]["plata"] + c["cuentas"]["cuarentena"]
        d[f"R {esc}: tx Bronce = suma n_registros_origen + cuarentena"] = c["tx"]["bronce"] == c["tx"]["suma_n_registros_origen"] + c["tx"]["cuarentena"]
    return {k: bool(v) for k, v in d.items()}


def main():
    ahora = datetime.now().isoformat(timespec="seconds")
    cuentas_l, tx_l, q_cuentas, q_tx, reporte, conc = [], [], [], [], {}, {}

    for esc in ESCENARIOS:
        carpeta = RUTA_BRONCE / esc
        print(f"Procesando {esc} ...")
        nodes = pd.read_csv(carpeta / "nodes.csv", dtype=str)          # todo como texto: el tipado es de Plata
        trans = pd.read_csv(carpeta / "transactions.csv", dtype=str)

        cu, qc, nc = limpiar_cuentas(nodes, esc, str(carpeta / "nodes.csv"))
        t, qt, nt = limpiar_transacciones(trans, set(cu["cuenta_id"]), esc, str(carpeta / "transactions.csv"))
        nc["cuarentena"] = 0 if qc is None else len(qc)
        nt["cuarentena"] = 0 if qt is None else len(qt)

        activas = set(t["cuenta_origen"]) | set(t["cuenta_destino"])
        cu["tiene_transacciones"] = cu["cuenta_id"].isin(activas)

        cuentas_l.append(cu); tx_l.append(t)
        if qc is not None: q_cuentas.append(qc)
        if qt is not None: q_tx.append(qt)
        reporte[esc] = {"cuentas": nc, "transacciones": nt}
        conc[esc] = {"cuentas": nc, "tx": nt}

    cuentas = pd.concat(cuentas_l, ignore_index=True)
    tx = pd.concat(tx_l, ignore_index=True)
    tx.insert(0, "tx_id", np.arange(1, len(tx) + 1, dtype="int64"))
    for df in (cuentas, tx):
        df["fecha_proceso"] = ahora

    validaciones = validar(cuentas, tx, conc)
    fallidas = [k for k, ok in validaciones.items() if not ok]

    RUTA_PLATA.mkdir(parents=True, exist_ok=True)
    with open(RUTA_PLATA / "_reporte_calidad_plata.json", "w", encoding="utf-8") as f:
        json.dump({"fecha_proceso": ahora, "escenarios": reporte, "validaciones": validaciones,
                   "aprobadas": f"{len(validaciones) - len(fallidas)} de {len(validaciones)}"},
                  f, ensure_ascii=False, indent=2, default=str)
    if fallidas:
        print("VALIDACIONES FALLIDAS:", *fallidas, sep="\n  - ")
        sys.exit(1)                                                    # no se publica una Plata dudosa

    guardar_tabla(cuentas, RUTA_PLATA / "cuentas")
    guardar_tabla(tx, RUTA_PLATA / "transacciones")
    if q_cuentas: guardar_tabla(pd.concat(q_cuentas), RUTA_PLATA / "cuarentena_cuentas")
    if q_tx: guardar_tabla(pd.concat(q_tx), RUTA_PLATA / "cuarentena_transacciones")
    print(f"Plata OK: {len(cuentas):,} cuentas, {len(tx):,} transacciones. "
          f"Validaciones: {len(validaciones)} de {len(validaciones)} aprobadas.")


if __name__ == "__main__":
    main()
