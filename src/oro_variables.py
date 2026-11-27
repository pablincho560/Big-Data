"""Capa ORO: una fila por cuenta con las variables que consume la red neuronal densa.

Entrada : data/plata/cuentas y data/plata/transacciones
Salida  : data/oro/oro_cuentas (.parquet/.csv)

Principios de diseño:
  * La etiqueta es de cuenta, así que todo se agrega POR CUENTA y POR ESCENARIO
    (los cuenta_id se repiten entre escenarios: son simulaciones distintas).
  * Ninguna variable usa la etiqueta de otras cuentas (ni paso_fraude / fecha_fraude /
    paso_fraude_registrado): eso sería fuga de información.
  * Las variables temporales se normalizan por la actividad global del día.
  * Las variables de montos pequeños / mínimos y de duplicados quedan agrupadas en config.FEATURES_FUGA
    para poder evaluar el modelo con y sin ellas.
"""
import numpy as np
import pandas as pd
from scipy import sparse

from config import RUTA_ORO, RUTA_PLATA, UMBRAL_MONTO_PEQUENO
from utils import guardar_tabla, leer_tabla


def variables_escenario(cuentas: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    base = cuentas[["escenario", "cuenta_id", "es_fraude", "saldo_inicial"]].set_index("cuenta_id")

    # --- 1) Envíos y recepciones: volumen, monto y contrapartes distintas (fan-out / fan-in)
    env = tx.groupby("cuenta_origen").agg(
        n_envios=("monto", "size"), suma_envios=("monto", "sum"), media_envio=("monto", "mean"),
        max_envio=("monto", "max"), min_envio=("monto", "min"),
        contrapartes_destino=("cuenta_destino", "nunique"))
    rec = tx.groupby("cuenta_destino").agg(
        n_recepciones=("monto", "size"), suma_recepciones=("monto", "sum"), media_recepcion=("monto", "mean"),
        max_recepcion=("monto", "max"), min_recepcion=("monto", "min"),
        contrapartes_origen=("cuenta_origen", "nunique"))
    X = base.join(env).join(rec)

    # --- 2) Actividad en cualquier sentido (vista "larga": cada tx cuenta para sus dos cuentas)
    cols = ["cuenta", "monto", "paso", "n_reg"]
    largo = pd.concat([
        tx[["cuenta_origen", "monto", "paso", "n_registros_origen"]].set_axis(cols, axis=1),
        tx[["cuenta_destino", "monto", "paso", "n_registros_origen"]].set_axis(cols, axis=1)])
    largo["pequena"] = (largo["monto"] < UMBRAL_MONTO_PEQUENO).astype(int)
    largo["duplicados"] = largo["n_reg"].astype(int) - 1
    act = largo.groupby("cuenta").agg(
        n_tx=("monto", "size"), n_montos_pequenos=("pequena", "sum"),
        n_duplicados_colapsados=("duplicados", "sum"), dias_activos=("paso", "nunique"),
        primer_paso=("paso", "min"), ultimo_paso=("paso", "max"))

    # --- 3) Ráfagas normalizadas por la actividad del día (la actividad global no es estacionaria)
    tx_dia = tx.groupby("paso").size().rename("tx_dia")
    cd = (largo.groupby(["cuenta", "paso"]).size().rename("tx_cuenta_dia").reset_index()
          .join(tx_dia, on="paso"))
    cd["fraccion_dia"] = cd["tx_cuenta_dia"] / cd["tx_dia"]
    raf = cd.groupby("cuenta").agg(
        max_tx_en_un_dia=("tx_cuenta_dia", "max"),
        pico_relativo_dia=("fraccion_dia", "max"),
        intensidad_relativa=("fraccion_dia", "sum"))

    X = X.join(act).join(raf).fillna(0)

    # --- 4) Estructura de grafo: transferencias de ida y vuelta y ciclos cortos
    pos = pd.Series(np.arange(len(X)), index=X.index)
    o = pos.loc[tx["cuenta_origen"]].to_numpy()
    d = pos.loc[tx["cuenta_destino"]].to_numpy()
    A = sparse.csr_matrix((np.ones(len(o)), (o, d)), shape=(len(X), len(X)))
    A.data[:] = 1.0                                   # adyacencia binaria (existe / no existe arista)
    A2 = A @ A
    # diag(A^k)[i] = número de caminos cerrados de longitud k que pasan por i (ciclos de k saltos)
    X["ciclos_2"] = np.asarray(A.multiply(A.T).sum(axis=1)).ravel()    # ida y vuelta
    X["ciclos_3"] = np.asarray(A2.multiply(A.T).sum(axis=1)).ravel()
    X["ciclos_4"] = np.asarray(A2.multiply(A2.T).sum(axis=1)).ravel()

    # --- 5) Variables derivadas
    X["tiene_transacciones"] = (X["n_tx"] > 0).astype(int)
    X["prop_montos_pequenos"] = X["n_montos_pequenos"] / X["n_tx"].clip(lower=1)
    X["flujo_neto"] = X["suma_recepciones"] - X["suma_envios"]
    X["razon_recibido_enviado"] = X["suma_recepciones"] / (X["suma_envios"] + 1)
    X["razon_fan_in_out"] = X["contrapartes_origen"] / (X["contrapartes_destino"] + 1)
    X["diversidad_origen"] = X["contrapartes_origen"] / X["n_recepciones"].clip(lower=1)   # pitufeo: ~1
    X["diversidad_destino"] = X["contrapartes_destino"] / X["n_envios"].clip(lower=1)
    X["duracion_actividad"] = np.where(X["n_tx"] > 0, X["ultimo_paso"] - X["primer_paso"], 0)
    paso_max = max(int(tx["paso"].max()), 1)
    X["primer_paso"] = X["primer_paso"] / paso_max
    X["ultimo_paso"] = X["ultimo_paso"] / paso_max

    X["es_fraude"] = X["es_fraude"].astype("int8")
    return X.reset_index()


def main():
    cuentas = leer_tabla(RUTA_PLATA / "cuentas")
    tx = leer_tabla(RUTA_PLATA / "transacciones")
    partes = []
    for esc in cuentas["escenario"].unique():
        print(f"Variables de {esc} ...")
        partes.append(variables_escenario(cuentas[cuentas["escenario"] == esc],
                                          tx[tx["escenario"] == esc]))
    oro = pd.concat(partes, ignore_index=True)
    guardar_tabla(oro, RUTA_ORO / "oro_cuentas")
    print(f"Oro OK: {oro.shape[0]:,} cuentas x {oro.shape[1] - 3} variables")
    print(oro.groupby("escenario")["es_fraude"].agg(["size", "sum", "mean"]).rename(
        columns={"size": "cuentas", "sum": "fraudulentas", "mean": "proporcion"}))


if __name__ == "__main__":
    main()
