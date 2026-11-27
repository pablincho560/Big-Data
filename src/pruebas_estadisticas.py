"""Pruebas estadísticas del modelo y de los datos (Oro).

Genera en reportes/:
  estadistica_univariada.csv   fraude vs no fraude por variable (Mann-Whitney, Cliff's delta, KS, p ajustado BH)
  correlacion_variables.csv    pares de variables con |rho de Spearman| alto (redundancia)
  multisemilla.csv             métricas por semilla, experimento, modelo y escenario de prueba
  resumen_multisemilla.csv     media, desviación, IC 95 % (t de Student) y Wilcoxon red vs logística
  bootstrap_ic.csv             IC 95 % bootstrap (por cuentas) de PR-AUC y recall@top5 %, y de su diferencia red - logística
  mcnemar.csv                  prueba exacta de McNemar entre red y logística en el umbral elegido
  calibracion.csv              Brier, ECE y tabla de confiabilidad por modelo y escenario
  pruebas_estadisticas.json    todo lo anterior en un solo archivo
  informe_resultados.md        resumen legible con los números de ESTA ejecución

Uso:
    python src/pruebas_estadisticas.py --backend numpy --semillas 10
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss

from config import (COLUMNAS_NO_FEATURE, ESCENARIO_ENTRENAMIENTO, FEATURES_FUGA, RUTA_ORO,
                    RUTA_REPORTES, SEMILLA)
from modelo_red_densa import correr_experimento
from utils import leer_tabla

EXPERIMENTOS = ("con_variables_de_fuga", "sin_variables_de_fuga")


# ----------------------------------------------------------------------------- 1) univariado
def cliffs_delta(u, n1, n2):
    """delta = P(X>Y) - P(X<Y) = 2U/(n1*n2) - 1; en [-1, 1]. |delta|<0.147 insignificante, <0.33 pequeño, <0.474 mediano, resto grande."""
    return 2.0 * u / (n1 * n2) - 1.0


def ajuste_bh(p):
    """Corrección de Benjamini-Hochberg (control de la tasa de falsos descubrimientos)."""
    p = np.asarray(p, dtype=float)
    orden = np.argsort(p)
    ajustado = np.empty_like(p)
    cummin = 1.0
    for rango, i in zip(range(len(p), 0, -1), orden[::-1]):
        cummin = min(cummin, p[i] * len(p) / rango)
        ajustado[i] = cummin
    return ajustado


def analisis_univariado(oro, escenario):
    df = oro[oro["escenario"] == escenario]
    cols = [c for c in df.columns if c not in COLUMNAS_NO_FEATURE]
    f, n = df[df["es_fraude"] == 1], df[df["es_fraude"] == 0]
    filas = []
    for c in cols:
        a, b = f[c].to_numpy(), n[c].to_numpy()
        if np.ptp(df[c].to_numpy()) == 0:
            continue                                                    # variable constante: no hay nada que probar
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        ks = stats.ks_2samp(a, b)
        filas.append({"variable": c, "mediana_fraude": float(np.median(a)), "mediana_no_fraude": float(np.median(b)),
                      "media_fraude": float(a.mean()), "media_no_fraude": float(b.mean()),
                      "U": float(u), "p_mann_whitney": float(p), "cliffs_delta": float(cliffs_delta(u, len(a), len(b))),
                      "KS_D": float(ks.statistic), "p_KS": float(ks.pvalue), "es_variable_de_fuga": c in FEATURES_FUGA})
    out = pd.DataFrame(filas)
    out["p_ajustado_BH"] = ajuste_bh(out["p_mann_whitney"])
    out["magnitud"] = pd.cut(out["cliffs_delta"].abs(), [-1, 0.147, 0.33, 0.474, 1.01],
                             labels=["insignificante", "pequeña", "mediana", "grande"])
    return out.sort_values("cliffs_delta", key=np.abs, ascending=False).reset_index(drop=True)


def correlaciones_altas(oro, escenario, umbral=0.9):
    df = oro[oro["escenario"] == escenario]
    cols = [c for c in df.columns if c not in COLUMNAS_NO_FEATURE and df[c].nunique() > 1]
    rho = df[cols].corr(method="spearman")
    filas = [{"variable_a": a, "variable_b": b, "rho_spearman": float(rho.loc[a, b])}
             for i, a in enumerate(cols) for b in cols[i + 1:] if abs(rho.loc[a, b]) >= umbral]
    return pd.DataFrame(filas, columns=["variable_a", "variable_b", "rho_spearman"]).sort_values(
        "rho_spearman", key=np.abs, ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- 2) multi-semilla
def multisemilla(oro, columnas_por_exp, backend, epocas, semillas):
    filas, referencia = [], {}
    for s in semillas:
        for nombre, cols in columnas_por_exp.items():
            exp = correr_experimento(nombre, cols, oro, backend, epocas, semilla=s, verbose=False)
            if s == semillas[0]:
                referencia[nombre] = exp          # la primera semilla se usa para bootstrap, McNemar y calibración
            for modelo, por_conjunto in exp["resultados"].items():
                for conjunto, m in por_conjunto.items():
                    if conjunto.startswith("prueba_"):
                        filas.append({"semilla": s, "experimento": nombre, "modelo": modelo,
                                      "conjunto": conjunto.replace("prueba_", ""),
                                      "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                                      "recall_top5": m["recall_top5pct"], "precision_top5": m["precision_top5pct"]})
        print(f"  semilla {s} lista")
    return pd.DataFrame(filas), referencia


def ic_t(x, nivel=0.95):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf((1 + nivel) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def resumen_multisemilla(df):
    filas = []
    for (exp, conj), g in df.groupby(["experimento", "conjunto"]):
        red = g[g["modelo"] == "red_densa"].sort_values("semilla")
        log = g[g["modelo"] == "logistica"].sort_values("semilla")
        for metrica in ("pr_auc", "roc_auc", "recall_top5"):
            a, b = red[metrica].to_numpy(), log[metrica].to_numpy()
            d = a - b
            try:
                w = stats.wilcoxon(a, b, alternative="two-sided")
                p_w = float(w.pvalue)
            except ValueError:                                           # diferencias todas cero
                p_w = float("nan")
            lo, hi = ic_t(d)
            filas.append({"experimento": exp, "conjunto": conj, "metrica": metrica,
                          "red_media": a.mean(), "red_sd": a.std(ddof=1), "log_media": b.mean(), "log_sd": b.std(ddof=1),
                          "dif_media_red_menos_log": d.mean(), "dif_IC95_inf": lo, "dif_IC95_sup": hi,
                          "p_wilcoxon": p_w, "n_semillas": len(a),
                          "semillas_donde_red_gana": int((d > 0).sum())})
    return pd.DataFrame(filas)


def brecha_por_fuga(df):
    """¿Cuánto del desempeño se pierde al quitar las variables de fuga? (Wilcoxon pareado por semilla)."""
    filas = []
    for (modelo, conj), g in df.groupby(["modelo", "conjunto"]):
        con = g[g["experimento"] == EXPERIMENTOS[0]].sort_values("semilla")["pr_auc"].to_numpy()
        sin = g[g["experimento"] == EXPERIMENTOS[1]].sort_values("semilla")["pr_auc"].to_numpy()
        try:
            p = float(stats.wilcoxon(con, sin).pvalue)
        except ValueError:
            p = float("nan")
        filas.append({"modelo": modelo, "conjunto": conj, "pr_auc_con_fuga": con.mean(), "pr_auc_sin_fuga": sin.mean(),
                      "caida": con.mean() - sin.mean(), "p_wilcoxon": p})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- 3) bootstrap, McNemar, calibración
def recall_topk(y, p, frac=0.05):
    k = max(1, int(round(frac * len(y))))
    return y[np.argsort(-p)[:k]].sum() / max(y.sum(), 1)


def bootstrap(exp, nombre_exp, B=1000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla)
    filas = []
    for conjunto, (X, y) in exp["conjuntos"].items():
        if not conjunto.startswith("prueba_"):
            continue
        p = {nom: m.predict_proba(X) for nom, m in exp["modelos"].items()}
        res = {k: [] for k in ("pr_red", "pr_log", "rc_red", "rc_log")}
        for _ in range(B):
            idx = rng.integers(0, len(y), len(y))
            yb = y[idx]
            if yb.sum() == 0:
                continue
            res["pr_red"].append(average_precision_score(yb, p["red_densa"][idx]))
            res["pr_log"].append(average_precision_score(yb, p["logistica"][idx]))
            res["rc_red"].append(recall_topk(yb, p["red_densa"][idx]))
            res["rc_log"].append(recall_topk(yb, p["logistica"][idx]))
        res = {k: np.array(v) for k, v in res.items()}
        for etiqueta, serie in (("PR-AUC red", res["pr_red"]), ("PR-AUC logística", res["pr_log"]),
                                ("PR-AUC diferencia (red - log)", res["pr_red"] - res["pr_log"]),
                                ("Recall@top5% red", res["rc_red"]), ("Recall@top5% logística", res["rc_log"]),
                                ("Recall@top5% diferencia (red - log)", res["rc_red"] - res["rc_log"])):
            filas.append({"experimento": nombre_exp, "conjunto": conjunto.replace("prueba_", ""), "cantidad": etiqueta,
                          "estimado": float(serie.mean()), "IC95_inf": float(np.percentile(serie, 2.5)),
                          "IC95_sup": float(np.percentile(serie, 97.5)),
                          "IC_excluye_cero": bool("diferencia" in etiqueta and
                                                  (np.percentile(serie, 2.5) > 0 or np.percentile(serie, 97.5) < 0))})
    return filas


def mcnemar(exp, nombre_exp):
    filas = []
    for conjunto, (X, y) in exp["conjuntos"].items():
        if not conjunto.startswith("prueba_"):
            continue
        ok = {}
        for nom, m in exp["modelos"].items():
            u = exp["resultados"][nom][conjunto]["umbral"]
            ok[nom] = ((m.predict_proba(X) >= u).astype(int) == y)
        b = int((ok["red_densa"] & ~ok["logistica"]).sum())              # la red acierta y la logística falla
        c = int((~ok["red_densa"] & ok["logistica"]).sum())              # la logística acierta y la red falla
        p = float(stats.binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else float("nan")
        filas.append({"experimento": nombre_exp, "conjunto": conjunto.replace("prueba_", ""),
                      "red_acierta_log_falla": b, "log_acierta_red_falla": c, "p_mcnemar_exacto": p})
    return filas


def calibracion(exp, nombre_exp, bins=10):
    resumen, tabla = [], []
    for conjunto, (X, y) in exp["conjuntos"].items():
        if not conjunto.startswith("prueba_"):
            continue
        for nom, m in exp["modelos"].items():
            p = m.predict_proba(X)
            cortes = np.minimum((p * bins).astype(int), bins - 1)
            ece = 0.0
            for k in range(bins):
                sel = cortes == k
                if sel.any():
                    ece += sel.mean() * abs(y[sel].mean() - p[sel].mean())
                    tabla.append({"experimento": nombre_exp, "conjunto": conjunto.replace("prueba_", ""), "modelo": nom,
                                  "bin": k, "n": int(sel.sum()), "prob_media": float(p[sel].mean()),
                                  "frecuencia_fraude": float(y[sel].mean())})
            resumen.append({"experimento": nombre_exp, "conjunto": conjunto.replace("prueba_", ""), "modelo": nom,
                            "brier": float(brier_score_loss(y, p)), "ECE": float(ece),
                            "prevalencia": float(y.mean()), "prob_media_predicha": float(p.mean())})
    return resumen, tabla


# ----------------------------------------------------------------------------- informe
def md_tabla(df, formato="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "nan" if pd.isna(v) else (f"{v:.2e}" if (abs(v) < 1e-3 and v != 0) else formato.format(v)))
    enc = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return enc + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.to_numpy()) + "\n"


def escribir_informe(ruta, univ, resumen, brecha, boot, mc, calib, imp, n_semillas, backend):
    txt = [f"# Resultados de esta ejecución (backend: {backend}, {n_semillas} semillas)\n",
           f"Entrenamiento: `{ESCENARIO_ENTRENAMIENTO}`. Prueba: los demás escenarios.\n",
           "## 1. Variables más discriminantes (Cliff's delta, escenario de entrenamiento)\n",
           md_tabla(univ[["variable", "mediana_fraude", "mediana_no_fraude", "cliffs_delta", "magnitud", "p_ajustado_BH", "es_variable_de_fuga"]].head(15)),
           "## 2. Red densa vs. regresión logística (media de las semillas)\n",
           md_tabla(resumen[resumen["metrica"] == "pr_auc"][["experimento", "conjunto", "red_media", "red_sd", "log_media", "log_sd", "dif_media_red_menos_log", "dif_IC95_inf", "dif_IC95_sup", "p_wilcoxon", "semillas_donde_red_gana"]]),
           "## 3. Caída de PR-AUC al quitar las variables de fuga\n", md_tabla(brecha),
           "## 4. Intervalos bootstrap (95 %)\n", md_tabla(boot),
           "## 5. McNemar\n", md_tabla(mc),
           "## 6. Calibración\n", md_tabla(calib)]
    if imp is not None:
        txt += ["## 7. Importancia por permutación (red densa, sin variables de fuga)\n", md_tabla(imp.head(15))]
    ruta.write_text("\n".join(txt), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["keras", "numpy", "sklearn"], default="keras")
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--semillas", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
    oro = leer_tabla(RUTA_ORO / "oro_cuentas")
    todas = [c for c in oro.columns if c not in COLUMNAS_NO_FEATURE]
    cols = {EXPERIMENTOS[0]: todas, EXPERIMENTOS[1]: [c for c in todas if c not in FEATURES_FUGA]}

    print("1) Pruebas univariadas ...")
    univ = analisis_univariado(oro, ESCENARIO_ENTRENAMIENTO)
    univ.to_csv(RUTA_REPORTES / "estadistica_univariada.csv", index=False)
    corr = correlaciones_altas(oro, ESCENARIO_ENTRENAMIENTO)
    corr.to_csv(RUTA_REPORTES / "correlacion_variables.csv", index=False)

    print(f"2) Repetición con {args.semillas} semillas ...")
    semillas = [SEMILLA + i for i in range(args.semillas)]
    df, referencia = multisemilla(oro, cols, args.backend, args.epocas, semillas)
    df.to_csv(RUTA_REPORTES / "multisemilla.csv", index=False)
    resumen = resumen_multisemilla(df)
    resumen.to_csv(RUTA_REPORTES / "resumen_multisemilla.csv", index=False)
    brecha = brecha_por_fuga(df)

    print("3) Bootstrap, McNemar y calibración (primera semilla) ...")
    boot, mc, calib_res, calib_tab = [], [], [], []
    for nombre, exp in referencia.items():
        boot += bootstrap(exp, nombre, B=args.bootstrap)
        mc += mcnemar(exp, nombre)
        r, t = calibracion(exp, nombre)
        calib_res += r; calib_tab += t
    boot, mc, calib_res = pd.DataFrame(boot), pd.DataFrame(mc), pd.DataFrame(calib_res)
    boot.to_csv(RUTA_REPORTES / "bootstrap_ic.csv", index=False)
    mc.to_csv(RUTA_REPORTES / "mcnemar.csv", index=False)
    pd.concat([calib_res, pd.DataFrame(calib_tab)]).to_csv(RUTA_REPORTES / "calibracion.csv", index=False)

    imp_path = RUTA_REPORTES / "importancia_variables.csv"
    imp = pd.read_csv(imp_path) if imp_path.exists() else None
    escribir_informe(RUTA_REPORTES / "informe_resultados.md", univ, resumen, brecha, boot, mc, calib_res, imp,
                     args.semillas, args.backend)
    with open(RUTA_REPORTES / "pruebas_estadisticas.json", "w", encoding="utf-8") as f:
        json.dump({"univariado": univ.drop(columns="magnitud").to_dict("records"),
                   "resumen_multisemilla": resumen.to_dict("records"), "brecha_fuga": brecha.to_dict("records"),
                   "bootstrap": boot.to_dict("records"), "mcnemar": mc.to_dict("records"),
                   "calibracion": calib_res.to_dict("records")}, f, indent=2, default=float)
    print(f"Listo. Ver {RUTA_REPORTES / 'informe_resultados.md'}")


if __name__ == "__main__":
    main()
