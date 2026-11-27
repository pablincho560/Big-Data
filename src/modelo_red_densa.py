"""Red neuronal densa para asignar un puntaje de riesgo por cuenta (AMLSim / SARLAFT).

Entrada : data/oro/oro_cuentas
Salida  : modelos/, reportes/metricas_modelo.json, reportes/puntajes_*.csv, reportes/figuras/

Diseño de la evaluación (ver hallazgos del informe de Plata):
  * Partición honesta: se entrena en el escenario principal (fan-in + ciclos) y se prueba en los
    otros dos escenarios, que son simulaciones distintas. Dentro del escenario de entrenamiento,
    un 20 % estratificado sirve solo para parar el entrenamiento y elegir el umbral.
  * Desbalance: pesos de clase y métricas PR-AUC / recall en el top-k (no exactitud).
  * Fuga: cada modelo se evalúa CON y SIN las variables de fuga (config.FEATURES_FUGA).
  * Línea base: regresión logística, para saber cuánto aporta realmente la red.
  * Explicabilidad: importancia por permutación (no requiere librerías extra).

Uso:
    python src/modelo_red_densa.py                    # red densa en Keras / TensorFlow
    python src/modelo_red_densa.py --backend numpy    # retropropagación escrita a mano (sin TensorFlow)
    python src/modelo_red_densa.py --backend sklearn  # alternativa sin TensorFlow (MLPClassifier)
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from config import (COLUMNAS_NO_FEATURE, ESCENARIO_ENTRENAMIENTO, FEATURES_FUGA, RUTA_MODELOS,
                    RUTA_ORO, RUTA_PLATA, RUTA_REPORTES, SEMILLA)
import estilo_graficos as est
from red_densa_numpy import RedDensaNumpy
from utils import leer_tabla, signed_log


# ----------------------------------------------------------------------------- modelos
class RedKeras:
    """Red densa: 64-32-16 con BatchNorm, Dropout y L2; salida sigmoide (probabilidad de riesgo)."""

    def __init__(self, n_entradas, epocas=200, semilla=SEMILLA):
        from tensorflow import keras                       # import local: solo si se usa este backend
        from tensorflow.keras import layers, regularizers
        keras.utils.set_random_seed(semilla)
        l2 = regularizers.l2(1e-4)
        self.keras, self.epocas = keras, epocas
        self.red = keras.Sequential([
            layers.Input(shape=(n_entradas,)),
            layers.Dense(64, activation="relu", kernel_regularizer=l2),
            layers.BatchNormalization(), layers.Dropout(0.3),
            layers.Dense(32, activation="relu", kernel_regularizer=l2),
            layers.BatchNormalization(), layers.Dropout(0.3),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ])
        self.red.compile(
            optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
            metrics=[keras.metrics.AUC(name="pr_auc", curve="PR"),
                     keras.metrics.AUC(name="roc_auc"),
                     keras.metrics.Precision(name="precision"),
                     keras.metrics.Recall(name="recall")])

    def fit(self, Xtr, ytr, Xva, yva):
        pesos = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
        parada = self.keras.callbacks.EarlyStopping(
            monitor="val_pr_auc", mode="max", patience=15, restore_best_weights=True)
        self.historia = self.red.fit(
            Xtr, ytr, validation_data=(Xva, yva), epochs=self.epocas, batch_size=256,
            class_weight={0: pesos[0], 1: pesos[1]}, callbacks=[parada], verbose=0)
        return self

    def predict_proba(self, X):
        return self.red.predict(X, verbose=0).ravel()

    def guardar(self, ruta_base):
        self.red.save(str(ruta_base) + ".keras")


class RedSklearn:
    """Misma arquitectura con MLPClassifier. No admite pesos de clase: se sobremuestrea la clase fraude."""

    def __init__(self, n_entradas, epocas=200, semilla=SEMILLA):
        from sklearn.neural_network import MLPClassifier
        self.semilla = semilla
        self.red = MLPClassifier(hidden_layer_sizes=(64, 32, 16), alpha=1e-4, batch_size=256,
                                 max_iter=epocas, early_stopping=True, n_iter_no_change=15,
                                 random_state=semilla)

    def fit(self, Xtr, ytr, Xva, yva):
        rng = np.random.default_rng(self.semilla)
        pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
        extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
        idx = rng.permutation(np.concatenate([neg, pos, extra]))
        self.red.fit(Xtr[idx], ytr[idx])
        return self

    def predict_proba(self, X):
        return self.red.predict_proba(X)[:, 1]

    def guardar(self, ruta_base):
        joblib.dump(self.red, str(ruta_base) + ".joblib")


class Logistica:
    def fit(self, Xtr, ytr, Xva, yva):
        self.m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]

    def guardar(self, ruta_base):
        joblib.dump(self.m, str(ruta_base) + ".joblib")


# ----------------------------------------------------------------------------- métricas
def umbral_f1(y, p):
    prec, rec, umb = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(umb[np.argmax(f1)])


def metricas(y, p, umbral):
    orden = np.argsort(-p)
    out = {"n_cuentas": int(len(y)), "n_fraude": int(y.sum()), "prevalencia": float(y.mean()),
           "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}
    for frac in (0.05, 0.10):                              # lo que revisaría el área de cumplimiento
        k = max(1, int(round(frac * len(y))))
        aciertos = int(y[orden[:k]].sum())
        out[f"recall_top{int(frac * 100)}pct"] = aciertos / y.sum()
        out[f"precision_top{int(frac * 100)}pct"] = aciertos / k
    tn, fp, fn, tp = confusion_matrix(y, (p >= umbral).astype(int), labels=[0, 1]).ravel()
    out.update({"umbral": umbral, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)})
    return out


def importancia_permutacion(modelo, X, y, columnas, repeticiones=5, semilla=SEMILLA):
    """Caída de PR-AUC al barajar cada variable: cuánto depende el puntaje de ella."""
    rng = np.random.default_rng(semilla)
    base = average_precision_score(y, modelo.predict_proba(X))
    filas = []
    for j, col in enumerate(columnas):
        caidas = []
        for _ in range(repeticiones):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            caidas.append(base - average_precision_score(y, modelo.predict_proba(Xp)))
        filas.append((col, float(np.mean(caidas)), float(np.std(caidas))))
    return (pd.DataFrame(filas, columns=["variable", "caida_pr_auc", "desv"])
            .sort_values("caida_pr_auc", ascending=False).reset_index(drop=True))


# ----------------------------------------------------------------------------- experimento
def correr_experimento(nombre, columnas, oro, backend, epocas, semilla=SEMILLA, verbose=True, log_epocas=0):
    if verbose:
        print(f"\n=== Experimento: {nombre} ({len(columnas)} variables) ===")
    entrenamiento = oro[oro["escenario"] == ESCENARIO_ENTRENAMIENTO]
    pruebas = {e: g for e, g in oro.groupby("escenario") if e != ESCENARIO_ENTRENAMIENTO}

    tr, va = train_test_split(entrenamiento, test_size=0.2, stratify=entrenamiento["es_fraude"],
                              random_state=semilla)
    prep = Pipeline([("log", FunctionTransformer(signed_log)), ("escala", StandardScaler())])
    Xtr = prep.fit_transform(tr[columnas])                 # el escalador se ajusta SOLO con entrenamiento
    ytr = tr["es_fraude"].to_numpy()
    Xva, yva = prep.transform(va[columnas]), va["es_fraude"].to_numpy()
    conjuntos = {"validacion_interna": (Xva, yva)}
    for e, g in pruebas.items():
        conjuntos[f"prueba_{e}"] = (prep.transform(g[columnas]), g["es_fraude"].to_numpy())

    Red = {"keras": RedKeras, "numpy": RedDensaNumpy, "sklearn": RedSklearn}[backend]
    modelos = {"logistica": Logistica(),
               "red_densa": Red(Xtr.shape[1], epocas=epocas, semilla=semilla)}
    if backend == "numpy":
        modelos["red_densa"].verbose = log_epocas          # registro por época en consola (0 = silencio)
    resultados, entrenados = {}, {}
    for nom, modelo in modelos.items():
        if verbose and nom == "red_densa" and backend == "numpy" and log_epocas:
            print("  registro de entrenamiento (J = pérdida; ‖dW‖ = norma del gradiente por capa; * = mejor PR-AUC hasta ahora):")
        modelo.fit(Xtr, ytr, Xva, yva)
        umbral = umbral_f1(yva, modelo.predict_proba(Xva))
        resultados[nom] = {c: metricas(y, modelo.predict_proba(X), umbral) for c, (X, y) in conjuntos.items()}
        entrenados[nom] = modelo
    return {"resultados": resultados, "modelos": entrenados, "prep": prep,
            "conjuntos": conjuntos, "pruebas": pruebas, "columnas": columnas,
            "Xtr": Xtr, "ytr": ytr, "prevalencia_entrenamiento": float(ytr.mean()), "n_entrenamiento": int(len(ytr)),
            "n_fraude_entrenamiento": int(ytr.sum())}


def tabla_resumen(experimentos):
    filas = []
    for exp, datos in experimentos.items():
        for modelo, por_conjunto in datos["resultados"].items():
            for conjunto, m in por_conjunto.items():
                filas.append({"experimento": exp, "modelo": modelo, "conjunto": conjunto,
                              "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                              "recall_top5%": m["recall_top5pct"], "precision_top5%": m["precision_top5pct"],
                              "recall_top10%": m["recall_top10pct"], "prevalencia": m["prevalencia"]})
    return pd.DataFrame(filas)


def graficar(exp, carpeta):
    fig, ejes = plt.subplots(1, len(exp["pruebas"]), figsize=(6 * len(exp["pruebas"]), 4.5), squeeze=False)
    for ax, esc in zip(ejes[0], exp["pruebas"]):
        X, y = exp["conjuntos"][f"prueba_{esc}"]
        for nom, modelo in exp["modelos"].items():
            p, r, _ = precision_recall_curve(y, modelo.predict_proba(X))
            ax.plot(r, p, label=f"{nom} (PR-AUC={average_precision_score(y, modelo.predict_proba(X)):.2f})")
        ax.axhline(y.mean(), ls="--", c="gray", label="azar (prevalencia)")
        ax.set(title=f"Prueba: {esc}", xlabel="Recall", ylabel="Precisión", ylim=(0, 1.02))
        ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(carpeta / "curvas_precision_recall.png", dpi=150); plt.close(fig)


def ventana_entrenamiento(por_defecto=149):
    """Días de la ventana de observación del escenario de entrenamiento (máximo `paso` en Plata)."""
    try:
        tx = leer_tabla(RUTA_PLATA / "transacciones")
        return int(tx.loc[tx["escenario"] == ESCENARIO_ENTRENAMIENTO, "paso"].max())
    except Exception:
        return por_defecto


def guardar_metadatos(exp, backend, carpeta):
    """Ficha del modelo para producción: umbral, columnas, métricas y distribución de referencia (para monitoreo)."""
    ext = {"keras": ".keras", "numpy": ".npz", "sklearn": ".joblib"}[backend]
    archivo = carpeta / f"red_densa{ext}"
    Xva, _ = exp["conjuntos"]["validacion_interna"]
    p_ref = exp["modelos"]["red_densa"].predict_proba(Xva)
    def cortes(v):                                         # deciles internos + proporción de referencia por intervalo
        c = np.unique(np.quantile(v, np.linspace(0, 1, 11))[1:-1])
        prop = np.bincount(np.digitize(v, c), minlength=len(c) + 1) / len(v)
        return {"cortes": c.tolist(), "prop": prop.tolist()}
    meta = {
        "version": datetime.now(timezone.utc).strftime("%Y.%m.%d-%H%M"),
        "entrenado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": backend, "archivo_modelo": archivo.name,
        "sha256_modelo": hashlib.sha256(archivo.read_bytes()).hexdigest(),
        "columnas": exp["columnas"],
        "umbral_alto": exp["resultados"]["red_densa"]["validacion_interna"]["umbral"],
        # MEDIO = puntaje dentro del 20 % superior de la validación (calibrar con la capacidad de revisión de cumplimiento)
        "umbral_medio": float(np.quantile(p_ref, 0.80)),
        "ventana_dias_entrenamiento": ventana_entrenamiento(),
        # Con pesos de clase «balanced» el modelo ve la clase fraude como si fuera el 50 %: sus puntajes están
        # inflados respecto a la frecuencia real. Con odds_real = odds_modelo * prev/(1-prev) se obtiene una
        # probabilidad ajustada por prevalencia (corrección de prior; ver docs, sección de calibración).
        "prevalencia_entrenamiento": exp["prevalencia_entrenamiento"],
        "factor_prior": exp["prevalencia_entrenamiento"] / (1.0 - exp["prevalencia_entrenamiento"]),
        "n_entrenamiento": exp["n_entrenamiento"], "n_fraude_entrenamiento": exp["n_fraude_entrenamiento"],
        "metricas_prueba": {k: {m: v[m] for m in ("pr_auc", "recall_top5pct", "precision_top5pct")}
                            for k, v in exp["resultados"]["red_densa"].items()},
        "referencia": {"cortes_variables": {c: cortes(Xva[:, j]) for j, c in enumerate(exp["columnas"])},
                       "cortes_puntaje": cortes(p_ref)},
    }
    with open(carpeta / "metadatos.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadatos del modelo guardados (versión {meta['version']}, umbral {meta['umbral_alto']:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["keras", "numpy", "sklearn"], default="keras")
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--log-epocas", type=int, default=10, help="imprimir el registro del entrenamiento cada N épocas (solo numpy; 0 = no)")
    args = ap.parse_args()

    oro = leer_tabla(RUTA_ORO / "oro_cuentas")
    todas = [c for c in oro.columns if c not in COLUMNAS_NO_FEATURE]
    sin_fuga = [c for c in todas if c not in FEATURES_FUGA]
    carpeta_fig = RUTA_REPORTES / "figuras"
    carpeta_fig.mkdir(parents=True, exist_ok=True)
    RUTA_MODELOS.mkdir(parents=True, exist_ok=True)

    experimentos = {
        "con_variables_de_fuga": correr_experimento("con variables de fuga", todas, oro, args.backend, args.epocas,
                                                    log_epocas=args.log_epocas),
        "sin_variables_de_fuga": correr_experimento("sin variables de fuga", sin_fuga, oro, args.backend, args.epocas,
                                                    log_epocas=args.log_epocas),
    }

    resumen = tabla_resumen(experimentos)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print("\n" + resumen.round(3).to_string(index=False))
    resumen.to_csv(RUTA_REPORTES / "resumen_metricas.csv", index=False)
    with open(RUTA_REPORTES / "metricas_modelo.json", "w", encoding="utf-8") as f:
        json.dump({k: v["resultados"] for k, v in experimentos.items()}, f, indent=2)

    # Modelo "honesto" (sin variables de fuga): se guarda, se grafica y se explica.
    exp = experimentos["sin_variables_de_fuga"]
    exp["modelos"]["red_densa"].guardar(RUTA_MODELOS / "red_densa")
    exp["modelos"]["logistica"].guardar(RUTA_MODELOS / "logistica")
    joblib.dump({"prep": exp["prep"], "columnas": exp["columnas"]}, RUTA_MODELOS / "preprocesador.joblib")
    guardar_metadatos(exp, args.backend, RUTA_MODELOS)
    graficar(exp, carpeta_fig)

    for esc, g in exp["pruebas"].items():                  # puntaje de riesgo por cuenta (para cumplimiento)
        X, _ = exp["conjuntos"][f"prueba_{esc}"]
        sal = g[["escenario", "cuenta_id", "es_fraude"]].copy()
        sal["puntaje_riesgo"] = exp["modelos"]["red_densa"].predict_proba(X)
        sal.sort_values("puntaje_riesgo", ascending=False).to_csv(RUTA_REPORTES / f"puntajes_{esc}.csv", index=False)

    esc_ref = next(iter(exp["pruebas"]))
    X, y = exp["conjuntos"][f"prueba_{esc_ref}"]
    imp = importancia_permutacion(exp["modelos"]["red_densa"], X, y, exp["columnas"])
    imp.to_csv(RUTA_REPORTES / "importancia_variables.csv", index=False)
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["variable"], top["caida_pr_auc"], xerr=top["desv"])
    ax.set(title=f"Importancia por permutación (prueba: {esc_ref})", xlabel="Caída de PR-AUC")
    fig.tight_layout(); fig.savefig(carpeta_fig / "importancia_variables.png", dpi=150); plt.close(fig)
    print("\nVariables más influyentes (red densa, sin variables de fuga):")
    print(imp.head(10).round(4).to_string(index=False))
    print(f"\nArchivos en {RUTA_MODELOS} y {RUTA_REPORTES}")


if __name__ == "__main__":
    main()
