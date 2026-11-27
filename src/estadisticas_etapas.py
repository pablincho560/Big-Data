"""Estadísticas de las tres etapas de la arquitectura medallón: BRONCE -> PLATA -> ORO.

Responde, con números, a: ¿qué datos entraron?, ¿qué tan sucios venían?, ¿qué hizo Plata y cuánto costó (registros que
salen a cuarentena)?, ¿qué variables salen en Oro, cómo se distribuyen, cómo se relacionan y cuánto cambian entre
escenarios?  Todo queda en reportes/ (JSON + CSV + figuras) y se imprime estructurado en consola.

Genera:
  etapas_resumen.json                  todo lo siguiente en un solo archivo (lo lee la interfaz y la documentación)
  etapas_bronce_columnas.csv           una fila por escenario/archivo/columna: nulos, no numéricos, rango, percentiles
  etapas_plata_reglas.csv              cuántos registros aisló cada regla (C1-C5, T1-T5) y su porcentaje
  etapas_oro_descriptivas.csv          media, desviación, percentiles, asimetría, % de ceros... por variable
  etapas_oro_correlacion_spearman.csv  matriz completa (escenario de entrenamiento)
  etapas_oro_vif.csv                   factor de inflación de la varianza por variable (multicolinealidad)
  etapas_oro_psi_escenarios.csv        cuánto cambia cada variable del escenario de entrenamiento a cada escenario de prueba
  figuras/etapa_*.png                  embudo, calidad de Plata, distribuciones, prevalencia, correlación y PSI

Uso:
    python src/estadisticas_etapas.py
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import estilo_graficos as est
from config import (COLUMNAS_NO_FEATURE, ESCENARIO_ENTRENAMIENTO, ESCENARIOS, FEATURES_FUGA, RUTA_BRONCE, RUTA_ORO,
                    RUTA_PLATA, RUTA_REPORTES, UMBRAL_MONTO_PEQUENO)
from utils import leer_tabla, limpiar_json, signed_log

REGLAS_CUENTAS = {"C1": "Nulo o no numérico en columna obligatoria", "C2": "es_fraude fuera de {0,1} o saldo negativo",
                  "C3": "cuenta_id repetido en el escenario", "C4": "Centinela -1 en paso_fraude convertido a nulo",
                  "C5": "Cuenta no fraudulenta con paso de fraude: se anula el paso"}
REGLAS_TX = {"T1": "Nulo o no numérico", "T2": "monto <= 0 o paso < 1", "T3": "Cuenta origen o destino inexistente",
             "T4": "Autotransferencia (origen = destino)", "T5": "Duplicado exacto (tras redondear al centavo): se colapsa"}


# ----------------------------------------------------------------------------- utilidades
def describir(x):
    """Estadísticas descriptivas de una serie numérica (ignora NaN)."""
    x = pd.Series(x, dtype="float64").dropna()
    if x.empty:
        return {"n": 0}
    q = x.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"n": int(len(x)), "media": float(x.mean()), "desv": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()), "p1": float(q[0.01]), "p5": float(q[0.05]), "p25": float(q[0.25]),
            "mediana": float(q[0.5]), "p75": float(q[0.75]), "p95": float(q[0.95]), "p99": float(q[0.99]),
            "max": float(x.max()), "ceros": int((x == 0).sum()), "negativos": int((x < 0).sum())}


def psi(base, actual, cortes=None):
    """Índice de estabilidad poblacional con deciles de `base`. <0,10 estable | 0,10-0,25 vigilar | >0,25 deriva."""
    base, actual = np.asarray(base, float), np.asarray(actual, float)
    cortes = np.unique(np.quantile(base, np.linspace(0, 1, 11))[1:-1]) if cortes is None else cortes
    e = np.bincount(np.digitize(base, cortes), minlength=len(cortes) + 1) / max(len(base), 1)
    a = np.bincount(np.digitize(actual, cortes), minlength=len(cortes) + 1) / max(len(actual), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def tabla_consola(titulo, df, formato="{:,.3f}"):
    print(f"\n--- {titulo} ---")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 80):
        print(df.to_string(index=False, float_format=lambda v: formato.format(v)))


def guardar_fig(fig, nombre):
    carpeta = RUTA_REPORTES / "figuras"
    carpeta.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(carpeta / nombre, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- 1) BRONCE
def perfil_columnas(df_texto, escenario, archivo):
    """Una fila por columna del CSV crudo (leído como texto): nulos, no numéricos, únicos y rango."""
    filas = []
    for c in df_texto.columns:
        s = df_texto[c]
        vacio = s.isna() | (s.astype(str).str.strip() == "")
        num = pd.to_numeric(s, errors="coerce")
        no_num = (~vacio) & num.isna()
        f = {"escenario": escenario, "archivo": archivo, "columna": c, "filas": int(len(s)), "nulos": int(vacio.sum()),
             "no_numericos": int(no_num.sum()), "unicos": int(s.nunique()),
             "tipo": "numerica" if num.notna().sum() >= 0.5 * max((~vacio).sum(), 1) else "texto"}
        if f["tipo"] == "numerica":
            d = describir(num)
            f.update({k: d.get(k) for k in ("min", "p1", "p25", "mediana", "p75", "p99", "max", "media", "desv", "ceros", "negativos")})
            f["centinela_menos1"] = int((num == -1).sum())
        filas.append(f)
    return filas


def estadisticas_bronce(manifiesto):
    resumen, columnas, series = {}, [], {}
    for esc in ESCENARIOS:
        carpeta = RUTA_BRONCE / esc
        if not (carpeta / "nodes.csv").exists():
            continue
        nodes = pd.read_csv(carpeta / "nodes.csv", dtype=str)
        tx = pd.read_csv(carpeta / "transactions.csv", dtype=str)
        columnas += perfil_columnas(nodes, esc, "nodes.csv") + perfil_columnas(tx, esc, "transactions.csv")

        n_id = pd.to_numeric(nodes["nodeid"], errors="coerce")
        fraude = pd.to_numeric(nodes["isFraud"], errors="coerce")
        paso_f = pd.to_numeric(nodes["fraudStep"], errors="coerce")
        o = pd.to_numeric(tx["sourceNodeId"], errors="coerce")
        d = pd.to_numeric(tx["targetNodeId"], errors="coerce")
        m = pd.to_numeric(tx["value"], errors="coerce")
        t = pd.to_numeric(tx["time"], errors="coerce")
        ids = set(n_id.dropna().astype(int))
        ok = o.notna() & d.notna() & m.notna() & t.notna()
        clave = pd.DataFrame({"o": o, "d": d, "t": t, "m": m.round(2)})[ok]
        por_dia = t[ok].value_counts().sort_index()
        grado_sal = o.dropna().astype(int).value_counts()
        grado_ent = d.dropna().astype(int).value_counts()
        activas = set(grado_sal.index) | set(grado_ent.index)
        resumen[esc] = {
            "manifiesto": manifiesto.get("escenarios", {}).get(esc),
            "cuentas": {"filas": int(len(nodes)), "ids_duplicados": int(n_id.duplicated().sum()),
                        "fraude": int((fraude == 1).sum()), "prevalencia": float((fraude == 1).mean()),
                        "fraude_paso_centinela": int(((fraude == 1) & (paso_f == -1)).sum()),
                        "no_fraude_con_paso": int(((fraude == 0) & paso_f.notna() & (paso_f != -1)).sum()),
                        "saldo": describir(pd.to_numeric(nodes["init_balance"], errors="coerce"))},
            "transacciones": {"filas": int(len(tx)), "monto": describir(m), "dias_distintos": int(por_dia.size),
                              "paso_min": float(t.min()), "paso_max": float(t.max()),
                              "tx_por_dia": describir(por_dia), "cv_tx_por_dia": float(por_dia.std() / por_dia.mean()) if len(por_dia) > 1 else 0.0,
                              "autotransferencias": int((o == d).sum()),
                              "duplicados_exactos": int(clave.duplicated().sum()),
                              "montos_menores_umbral": int((m < UMBRAL_MONTO_PEQUENO).sum()),
                              "prop_montos_menores_umbral": float((m < UMBRAL_MONTO_PEQUENO).mean()),
                              "cuentas_inexistentes": int((~o.dropna().astype(int).isin(ids) | ~d.dropna().astype(int).isin(ids)).sum()),
                              "cuentas_sin_transacciones": int(len(ids - activas)),
                              "grado_salida": describir(grado_sal), "grado_entrada": describir(grado_ent),
                              "monto_total": float(m.sum())},
        }
        series[esc] = {"montos": m.dropna().to_numpy(), "por_dia": por_dia}
    return resumen, columnas, series


# ----------------------------------------------------------------------------- 2) PLATA
def estadisticas_plata(bronce):
    ruta = RUTA_PLATA / "_reporte_calidad_plata.json"
    reporte = json.loads(ruta.read_text(encoding="utf-8"))
    cuentas, tx = leer_tabla(RUTA_PLATA / "cuentas"), leer_tabla(RUTA_PLATA / "transacciones")
    reglas, por_esc = [], {}
    for esc, r in reporte["escenarios"].items():
        c, t = r["cuentas"], r["transacciones"]
        for cod, desc in REGLAS_CUENTAS.items():
            reglas.append({"escenario": esc, "tabla": "cuentas", "regla": cod, "descripcion": desc,
                           "registros": c.get(cod, 0), "pct_de_bronce": c.get(cod, 0) / max(c["bronce"], 1)})
        for cod, desc in REGLAS_TX.items():
            reglas.append({"escenario": esc, "tabla": "transacciones", "regla": cod, "descripcion": desc,
                           "registros": t.get(cod, 0), "pct_de_bronce": t.get(cod, 0) / max(t["bronce"], 1)})
        gt = tx[tx["escenario"] == esc]
        gc = cuentas[cuentas["escenario"] == esc]
        bt = bronce.get(esc, {}).get("transacciones", {})
        por_esc[esc] = {
            "cuentas": c, "transacciones": t,
            "cuentas_bronce": c["bronce"], "cuentas_plata": c["plata"], "cuentas_cuarentena": c.get("cuarentena", 0),
            "tx_bronce": t["bronce"], "tx_plata": t["plata"], "tx_cuarentena": t.get("cuarentena", 0),
            "tx_colapsadas": t["bronce"] - t.get("cuarentena", 0) - t["plata"],
            "tasa_perdida_tx": (t["bronce"] - t["plata"]) / max(t["bronce"], 1),
            "cuentas_con_transacciones": int(gc["tiene_transacciones"].sum()), "cuentas_sin_transacciones": int((~gc["tiene_transacciones"].astype(bool)).sum()),
            "prevalencia": float(gc["es_fraude"].mean()),
            "monto_plata": describir(gt["monto"]),
            "monto_total_plata_ponderado": float((gt["monto"] * gt["n_registros_origen"]).sum()),
            "monto_total_bronce": bt.get("monto_total"),
            "n_registros_origen": {"max": int(gt["n_registros_origen"].max()), "filas_con_duplicados": int((gt["n_registros_origen"] > 1).sum())},
            "fraude_con_paso_registrado": int(gc.loc[gc["es_fraude"] == 1, "paso_fraude_registrado"].sum()),
        }
    return {"reglas": reglas, "escenarios": por_esc, "validaciones": reporte["validaciones"],
            "aprobadas": reporte["aprobadas"], "fecha_proceso": reporte["fecha_proceso"]}


# ----------------------------------------------------------------------------- 3) ORO
def estadisticas_oro(oro):
    cols = [c for c in oro.columns if c not in COLUMNAS_NO_FEATURE]
    ent = oro[oro["escenario"] == ESCENARIO_ENTRENAMIENTO]
    filas = []
    for c in cols:
        x = oro[c].astype(float)
        d = describir(x)
        f, n = ent.loc[ent["es_fraude"] == 1, c], ent.loc[ent["es_fraude"] == 0, c]
        filas.append({"variable": c, "es_variable_de_fuga": c in FEATURES_FUGA, **{k: d[k] for k in ("n", "media", "desv", "min", "p5", "p25", "mediana", "p75", "p95", "p99", "max", "ceros")},
                      "pct_ceros": d["ceros"] / d["n"], "asimetria": float(stats.skew(x)) if x.std() > 0 else 0.0,
                      "curtosis": float(stats.kurtosis(x)) if x.std() > 0 else 0.0,
                      "unicos": int(x.nunique()), "media_fraude": float(f.mean()), "media_no_fraude": float(n.mean()),
                      "mediana_fraude": float(f.median()), "mediana_no_fraude": float(n.median())})
    desc = pd.DataFrame(filas)

    constantes = [c for c in cols if ent[c].nunique() <= 1]
    utiles = [c for c in cols if c not in constantes]
    rho = ent[utiles].corr(method="spearman")
    # La correlación con la etiqueta: Spearman de cada variable con es_fraude
    con_y = ent[utiles].apply(lambda s: stats.spearmanr(s, ent["es_fraude"])[0]).rename("rho_con_es_fraude")

    # VIF sobre lo que realmente recibe la red (log con signo); inv(R) con un pequeño anillo para matrices casi singulares
    Z = signed_log(ent[utiles].to_numpy(dtype=float))
    R = np.corrcoef(Z, rowvar=False)
    R = np.nan_to_num(R) + 1e-9 * np.eye(len(utiles))
    vif = np.clip(np.diag(np.linalg.inv(R)), 1, 1e6)
    autovalores = np.linalg.eigvalsh(R)
    vif_df = pd.DataFrame({"variable": utiles, "vif": vif, "es_variable_de_fuga": [c in FEATURES_FUGA for c in utiles]}).sort_values("vif", ascending=False)

    # PSI entre escenarios (deciles del escenario de entrenamiento, sobre la escala log con signo)
    psi_filas = []
    for esc, g in oro.groupby("escenario"):
        if esc == ESCENARIO_ENTRENAMIENTO:
            continue
        for c in utiles:
            base = signed_log(ent[c].to_numpy(dtype=float))
            psi_filas.append({"escenario": esc, "variable": c, "psi": psi(base, signed_log(g[c].to_numpy(dtype=float)))})
    psi_df = pd.DataFrame(psi_filas)

    prev = oro.groupby("escenario")["es_fraude"].agg(cuentas="size", fraudulentas="sum", prevalencia="mean").reset_index()
    pares = [(a, b, float(rho.loc[a, b])) for i, a in enumerate(utiles) for b in utiles[i + 1:] if abs(rho.loc[a, b]) >= 0.9]
    resumen = {
        "n_cuentas": int(len(oro)), "n_variables": len(cols), "constantes": constantes, "nulos": int(oro[cols].isna().sum().sum()),
        "infinitos": int(np.isinf(oro[cols].to_numpy(dtype=float)).sum()),
        "prevalencia_por_escenario": prev.to_dict("records"),
        "pares_correlacion_alta": [{"a": a, "b": b, "rho": r} for a, b, r in sorted(pares, key=lambda p: -abs(p[2]))],
        "vif_max": float(vif.max()), "vif_mayor_10": int((vif > 10).sum()), "numero_de_condicion": float(autovalores.max() / max(autovalores.min(), 1e-12)),
        "rho_con_etiqueta": con_y.sort_values(key=np.abs, ascending=False).round(4).to_dict(),
        "psi_max_por_escenario": {e: {"variable": g.loc[g["psi"].idxmax(), "variable"], "psi": float(g["psi"].max()),
                                      "n_mayor_025": int((g["psi"] > 0.25).sum()), "n_010_025": int(((g["psi"] > 0.10) & (g["psi"] <= 0.25)).sum())}
                                  for e, g in psi_df.groupby("escenario")},
    }
    return resumen, desc, rho, vif_df, psi_df, utiles


# ----------------------------------------------------------------------------- figuras
def figura_embudo(plata):
    esc = list(plata["escenarios"])
    x = np.arange(len(esc))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, (clave, nombre) in enumerate([("cuentas_bronce", "Bronce"), ("cuentas_plata", "Plata")]):
        ax[0].bar(x + (i - 0.5) * 0.36, [plata["escenarios"][e][clave] for e in esc], 0.34, label=nombre, color=est.CATEGORICA[i])
    ax[0].set(title="Cuentas por etapa", xticks=x, xticklabels=esc, ylabel="cuentas"); ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.15); ax[0].legend(loc="upper center", ncol=2)
    for i, (clave, nombre) in enumerate([("tx_bronce", "Bronce"), ("tx_plata", "Plata (tras colapsar duplicados)")]):
        ax[1].bar(x + (i - 0.5) * 0.36, [plata["escenarios"][e][clave] for e in esc], 0.34, label=nombre, color=est.CATEGORICA[i])
    ax[1].set(title="Transacciones por etapa", xticks=x, xticklabels=esc, ylabel="transacciones"); ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.15); ax[1].legend(loc="upper center", ncol=2)
    for a in ax:
        a.tick_params(axis="x", labelsize=8)
    guardar_fig(fig, "etapa_embudo.png")


def figura_reglas(plata):
    df = pd.DataFrame(plata["reglas"])
    piv = df.pivot_table(index=["tabla", "regla"], columns="escenario", values="registros", aggfunc="sum").reset_index()
    etiquetas = [f"{r} · {REGLAS_CUENTAS.get(r, REGLAS_TX.get(r, ''))[:34]}" for r in piv["regla"]]
    y = np.arange(len(piv))
    escs = [c for c in piv.columns if c not in ("tabla", "regla")]
    alto = 0.8 / max(len(escs), 1)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, e in enumerate(escs):
        ax.barh(y + (i - (len(escs) - 1) / 2) * alto, piv[e], alto * 0.92, label=e, color=est.CATEGORICA[i])
    ax.set(yticks=y, yticklabels=etiquetas, xlabel="registros afectados (escala log simétrica)", title="Qué aisló o corrigió cada regla de Plata")
    ax.set_xscale("symlog", linthresh=1)
    ax.invert_yaxis(); ax.legend(loc="lower right")
    guardar_fig(fig, "etapa_plata_reglas.png")


def figura_bronce(series):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, (e, s) in enumerate(series.items()):
        m = s["montos"][s["montos"] > 0]
        ax[0].hist(np.log10(m), bins=60, histtype="step", linewidth=2, label=e, color=est.CATEGORICA[i], density=True)
        ax[1].plot(s["por_dia"].index, s["por_dia"].to_numpy(), label=e, color=est.CATEGORICA[i], linewidth=1.6)
    ax[0].axvline(np.log10(UMBRAL_MONTO_PEQUENO), color=est.TINTA_SUAVE, ls="--", lw=1)
    ax[0].text(np.log10(UMBRAL_MONTO_PEQUENO), ax[0].get_ylim()[1] * 0.92, f" monto = {UMBRAL_MONTO_PEQUENO:g}", color=est.TINTA_SUAVE, fontsize=8)
    ax[0].set(title="Bronce: distribución del monto (log10)", xlabel="log10(monto)", ylabel="densidad"); ax[0].legend()
    ax[1].set(title="Bronce: transacciones por día", xlabel="día (paso)", ylabel="transacciones"); ax[1].legend()
    guardar_fig(fig, "etapa_bronce_distribuciones.png")


def figura_prevalencia(prev):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    b = ax.bar(prev["escenario"], prev["prevalencia"] * 100, color=est.AZUL, width=0.55)
    for rect, (_, r) in zip(b, prev.iterrows()):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), f"{r['prevalencia'] * 100:.1f} %\n({int(r['fraudulentas']):,} de {int(r['cuentas']):,})",
                ha="center", va="bottom", fontsize=8.5)
    ax.set(title="Oro: tasa base de fraude por escenario", ylabel="% de cuentas fraudulentas", ylim=(0, max(prev["prevalencia"]) * 100 * 1.3))
    ax.tick_params(axis="x", labelsize=8.5)
    guardar_fig(fig, "etapa_oro_prevalencia.png")


def figura_distribuciones(oro, univ):
    ent = oro[oro["escenario"] == ESCENARIO_ENTRENAMIENTO]
    top = univ.head(8)["variable"].tolist()
    fig, ejes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, c in zip(ejes.ravel(), top):
        x0, x1 = signed_log(ent.loc[ent["es_fraude"] == 0, c].to_numpy(float)), signed_log(ent.loc[ent["es_fraude"] == 1, c].to_numpy(float))
        lo, hi = np.percentile(np.r_[x0, x1], [0.5, 99.5])
        if hi <= lo:
            hi = lo + 1
        bins = np.linspace(lo, hi, 36)
        ax.hist(x0, bins=bins, density=True, alpha=0.65, color=est.COLOR_NO_FRAUDE, label="no fraude")
        ax.hist(x1, bins=bins, density=True, alpha=0.65, color=est.COLOR_FRAUDE, label="fraude")
        ax.set_title(c + (" (fuga)" if c in FEATURES_FUGA else ""), fontsize=9.5)
        ax.tick_params(labelsize=8)
    ejes[0, 0].legend()
    fig.suptitle("Oro: las 8 variables más discriminantes (escala log con signo, escenario de entrenamiento)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    guardar_fig(fig, "etapa_oro_distribuciones.png")


def figura_correlacion(rho):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", est.DIVERGENTE)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(rho.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set(xticks=range(len(rho)), yticks=range(len(rho)), title="Oro: correlación de Spearman entre variables (escenario de entrenamiento)")
    ax.set_xticklabels(rho.columns, rotation=90, fontsize=7.5); ax.set_yticklabels(rho.index, fontsize=7.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7)
    guardar_fig(fig, "etapa_oro_correlacion.png")


def figura_psi(psi_df):
    escs = list(psi_df["escenario"].unique())
    fig, ejes = plt.subplots(1, len(escs), figsize=(6.2 * len(escs), 5), squeeze=False)
    for ax, e in zip(ejes[0], escs):
        g = psi_df[psi_df["escenario"] == e].sort_values("psi", ascending=False).head(12).iloc[::-1]
        ax.barh(g["variable"], g["psi"], color=est.AZUL)
        ax.axvline(0.10, color=est.AMARILLO, lw=1.5); ax.axvline(0.25, color=est.ROJO, lw=1.5)
        ax.set(title=f"PSI vs. entrenamiento: {e}", xlabel="PSI (amarillo = 0,10 · rojo = 0,25)")
        ax.tick_params(axis="y", labelsize=8)
    guardar_fig(fig, "etapa_oro_psi.png")


# ----------------------------------------------------------------------------- principal
def main():
    RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
    ruta_m = RUTA_BRONCE / "_manifiesto_bronce.json"
    manifiesto = json.loads(ruta_m.read_text(encoding="utf-8")) if ruta_m.exists() else {}
    oro = leer_tabla(RUTA_ORO / "oro_cuentas")

    print("=" * 78 + "\nBRONCE: datos crudos tal como llegaron\n" + "=" * 78)
    bronce, columnas, series = estadisticas_bronce(manifiesto)
    if not bronce:
        raise SystemExit("No hay datos en data/bronce/. Corra primero el pipeline.")
    col_df = pd.DataFrame(columnas)
    col_df.to_csv(RUTA_REPORTES / "etapas_bronce_columnas.csv", index=False)
    resumen_b = pd.DataFrame([{"escenario": e, "cuentas": b["cuentas"]["filas"], "fraude": b["cuentas"]["fraude"],
                               "prevalencia": b["cuentas"]["prevalencia"], "transacciones": b["transacciones"]["filas"],
                               "dias": b["transacciones"]["dias_distintos"], "monto_mediano": b["transacciones"]["monto"]["mediana"],
                               "monto_p99": b["transacciones"]["monto"]["p99"], "autotransferencias": b["transacciones"]["autotransferencias"],
                               "duplicados_exactos": b["transacciones"]["duplicados_exactos"],
                               "montos<umbral": b["transacciones"]["montos_menores_umbral"],
                               "centinela_-1": b["cuentas"]["fraude_paso_centinela"]} for e, b in bronce.items()])
    tabla_consola("Bronce por escenario", resumen_b)
    nul = col_df[(col_df["nulos"] > 0) | (col_df["no_numericos"] > 0)]
    print(f"\nColumnas con nulos o valores no numéricos: {len(nul)} de {len(col_df)}" + ("" if nul.empty else "\n" + nul[["escenario", "archivo", "columna", "nulos", "no_numericos"]].to_string(index=False)))

    print("\n" + "=" * 78 + "\nPLATA: qué hicieron las reglas de calidad\n" + "=" * 78)
    plata = estadisticas_plata(bronce)
    reglas_df = pd.DataFrame(plata["reglas"])
    reglas_df.to_csv(RUTA_REPORTES / "etapas_plata_reglas.csv", index=False)
    tabla_consola("Registros afectados por regla", reglas_df.assign(pct_de_bronce=reglas_df["pct_de_bronce"] * 100).rename(columns={"pct_de_bronce": "% de Bronce"}), "{:,.4f}")
    embudo = pd.DataFrame([{"escenario": e, "cuentas_bronce": p["cuentas_bronce"], "cuarentena": p["cuentas_cuarentena"], "cuentas_plata": p["cuentas_plata"],
                            "tx_bronce": p["tx_bronce"], "tx_cuarentena": p["tx_cuarentena"], "tx_colapsadas": p["tx_colapsadas"], "tx_plata": p["tx_plata"],
                            "pérdida_tx_%": 100 * p["tasa_perdida_tx"]} for e, p in plata["escenarios"].items()])
    tabla_consola("Embudo Bronce -> Plata (conciliado: Bronce = Plata + cuarentena + colapsados)", embudo, "{:,.2f}")
    print(f"\nValidaciones del contrato de datos: {plata['aprobadas']} aprobadas")

    print("\n" + "=" * 78 + "\nORO: variables por cuenta que consume la red\n" + "=" * 78)
    resumen_o, desc, rho, vif_df, psi_df, utiles = estadisticas_oro(oro)
    desc.to_csv(RUTA_REPORTES / "etapas_oro_descriptivas.csv", index=False)
    rho.to_csv(RUTA_REPORTES / "etapas_oro_correlacion_spearman.csv")
    vif_df.to_csv(RUTA_REPORTES / "etapas_oro_vif.csv", index=False)
    psi_df.to_csv(RUTA_REPORTES / "etapas_oro_psi_escenarios.csv", index=False)
    tabla_consola("Tasa base de fraude", pd.DataFrame(resumen_o["prevalencia_por_escenario"]), "{:,.4f}")
    tabla_consola("Descriptivas de las variables de Oro (todas las cuentas)", desc[["variable", "media", "desv", "mediana", "p95", "max", "pct_ceros", "asimetria", "media_fraude", "media_no_fraude"]], "{:,.3f}")
    print(f"\nNulos en Oro: {resumen_o['nulos']} · infinitos: {resumen_o['infinitos']} · variables constantes: {resumen_o['constantes'] or 'ninguna'}")
    print(f"Pares con |rho de Spearman| >= 0,90: {len(resumen_o['pares_correlacion_alta'])}")
    for p in resumen_o["pares_correlacion_alta"][:8]:
        print(f"   {p['a']} ~ {p['b']}: {p['rho']:+.3f}")
    print(f"VIF máximo = {resumen_o['vif_max']:.1f}; variables con VIF > 10: {resumen_o['vif_mayor_10']}; número de condición de la correlación = {resumen_o['numero_de_condicion']:.3g}")
    for e, v in resumen_o["psi_max_por_escenario"].items():
        print(f"PSI {e}: máximo {v['psi']:.3f} ({v['variable']}); {v['n_mayor_025']} variables > 0,25 y {v['n_010_025']} entre 0,10 y 0,25")

    # figuras
    from pruebas_estadisticas import analisis_univariado
    univ = analisis_univariado(oro, ESCENARIO_ENTRENAMIENTO)
    figura_embudo(plata); figura_reglas(plata); figura_bronce(series)
    figura_prevalencia(pd.DataFrame(resumen_o["prevalencia_por_escenario"]))
    figura_distribuciones(oro, univ); figura_correlacion(rho); figura_psi(psi_df)

    resumen = {"bronce": bronce, "plata": plata, "oro": {**resumen_o, "descriptivas": desc.to_dict("records"),
                                                         "vif": vif_df.to_dict("records")},
               "datos_reales": bool(ruta_m.exists() and not manifiesto.get("sintetico", False)), "manifiesto_bronce": ruta_m.exists(), "escenario_entrenamiento": ESCENARIO_ENTRENAMIENTO,
               "umbral_monto_pequeno": UMBRAL_MONTO_PEQUENO, "variables_fuga": FEATURES_FUGA}
    (RUTA_REPORTES / "etapas_resumen.json").write_text(json.dumps(limpiar_json(resumen), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nListo: {RUTA_REPORTES / 'etapas_resumen.json'} y 7 figuras etapa_*.png")


if __name__ == "__main__":
    main()
