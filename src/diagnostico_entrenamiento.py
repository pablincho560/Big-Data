"""Diagnóstico del ENTRENAMIENTO de la red densa: la evidencia que se pide en una sustentación.

Reentrena el modelo «honesto» (sin variables de fuga) con la MISMA semilla y partición que modelo_red_densa.py, de modo que
debe obtener exactamente los mismos pesos; lo comprueba contra modelos/red_densa.npz y luego documenta:

  * normalización: media ≈ 0 y desviación ≈ 1 en entrenamiento (el escalador se ajusta solo ahí)
  * historia por época: pérdidas, exactitud, PR-AUC, norma del gradiente por capa, tamaño del paso, ReLU muertas
  * gradient checking sobre la red ya entrenada (derivada analítica vs. numérica, con datos reales)
  * pesos, sesgos y gradientes de un lote real (para inspeccionar W, b, dW, db)
  * desempeño por umbral, matrices de confusión, curvas ROC y precisión-recall, histogramas de puntaje
  * calibración: puntaje crudo vs. probabilidad ajustada por prevalencia
  * ejemplo numérico a mano (2 -> 2 -> 1) verificado contra RedDensaNumpy

Genera en reportes/:
  diagnostico_entrenamiento.json   todo lo anterior (lo lee la interfaz y la documentación)
  log_entrenamiento.csv            una fila por época
  pesos_y_gradientes.json          W, b, dW, db del modelo final y de un lote real de 256 cuentas
  ejemplo_didactico.json           la mini-traza para explicar en el tablero
  figuras/curvas_aprendizaje.png, gradientes_por_capa.png, matrices_confusion.png, distribucion_puntajes.png,
          roc_pr_prueba.png, curvas_umbral.png, calibracion.png

Solo aplica al backend numpy (el único con retropropagación visible); con otro backend termina sin error y lo avisa.

Uso:
    python src/diagnostico_entrenamiento.py --epocas 200
"""
import argparse
import json

import numpy as np
import pandas as pd

import estilo_graficos as est
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

from config import COLUMNAS_NO_FEATURE, ESCENARIO_ENTRENAMIENTO, FEATURES_FUGA, RUTA_MODELOS, RUTA_ORO, RUTA_REPORTES, SEMILLA
from modelo_red_densa import correr_experimento
from red_densa_numpy import RedDensaNumpy, sigmoide
from utils import leer_tabla, limpiar_json


# ----------------------------------------------------------------------------- ejemplo didáctico
def ejemplo_didactico():
    """Red 2 -> 2 (ReLU) -> 1 (sigmoide), una sola muestra, sin dropout ni L2. Todo con números pequeños."""
    x = np.array([1.0, 0.5])
    y = 1.0
    W1 = np.array([[0.4, -0.2], [0.3, 0.8]]); b1 = np.array([0.1, -0.1])
    W2 = np.array([[0.5], [-0.6]]); b2 = np.array([0.05])
    lr = 0.1

    # forward
    z1 = x @ W1 + b1
    a1 = np.maximum(z1, 0)
    z2 = a1 @ W2 + b2
    p = float(sigmoide(z2)[0])
    perdida = -(y * np.log(p) + (1 - y) * np.log(1 - p))

    # backward (regla de la cadena)
    dz2 = np.array([p - y])                       # dJ/dz2: sigmoide + entropía cruzada se simplifican
    dW2 = np.outer(a1, dz2); db2 = dz2
    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)                          # derivada de ReLU: 1 si z>0, 0 si no
    dW1 = np.outer(x, dz1); db1 = dz1

    # actualización por descenso de gradiente simple
    W1n, b1n, W2n, b2n = W1 - lr * dW1, b1 - lr * db1, W2 - lr * dW2, b2 - lr * db2
    z1n = x @ W1n + b1n
    pn = float(sigmoide(np.maximum(z1n, 0) @ W2n + b2n)[0])
    perdida_n = -np.log(pn)

    # verificación contra la clase real y contra derivadas numéricas
    red = RedDensaNumpy(2, capas=(2,), l2=0.0, dropout=0.0)
    red.W, red.b = [W1.copy(), W2.copy()], [b1.copy(), b2.copy()]
    gW, gb = red.gradientes(x[None, :], np.array([y]), np.array([1.0]), entrenando=False)
    coincide = all(np.allclose(a, b) for a, b in zip(gW + gb, [dW1, dW2, db1, db2]))
    eps, numericas = 1e-6, []
    for (i, j) in [(0, 0), (1, 1)]:
        mas = red.W[0].copy(); mas[i, j] += eps
        menos = red.W[0].copy(); menos[i, j] -= eps
        red.W[0] = mas; jm = red.perdida(x[None, :], np.array([y]), np.array([1.0]))
        red.W[0] = menos; jn = red.perdida(x[None, :], np.array([y]), np.array([1.0]))
        red.W[0] = W1.copy()
        numericas.append({"parametro": f"W1[{i},{j}]", "analitico": float(dW1[i, j]), "numerico": float((jm - jn) / (2 * eps))})
    f = lambda a: np.round(np.asarray(a, dtype=float), 6).tolist()
    return {"x": f(x), "y": y, "lr": lr, "W1": f(W1), "b1": f(b1), "W2": f(W2), "b2": f(b2),
            "z1": f(z1), "a1": f(a1), "z2": f(z2), "p": round(p, 6), "perdida": round(float(perdida), 6),
            "dz2": f(dz2), "dW2": f(dW2), "db2": f(db2), "da1": f(da1), "dz1": f(dz1), "dW1": f(dW1), "db1": f(db1),
            "W1_nuevo": f(W1n), "b1_nuevo": f(b1n), "W2_nuevo": f(W2n), "b2_nuevo": f(b2n),
            "p_nuevo": round(pn, 6), "perdida_nueva": round(float(perdida_n), 6),
            "coincide_con_RedDensaNumpy": bool(coincide), "verificacion_numerica": numericas}


# ----------------------------------------------------------------------------- verificaciones
def gradient_check_real(red, X, y, n_pesos=15, n_sesgos=5, semilla=SEMILLA, eps=1e-6):
    """Compara gradiente analítico vs. derivada numérica (diferencias centrales) en parámetros al azar de la red entrenada."""
    rng = np.random.default_rng(semilla)
    idx = rng.choice(len(y), size=min(256, len(y)), replace=False)
    Xb, yb = X[idx], np.asarray(y[idx], dtype=float)
    pesos = np.where(yb == 1, red.pesos_clase["1"], red.pesos_clase["0"])
    dW, db = red.gradientes(Xb, yb, pesos, entrenando=False)
    filas = []
    objetivos = [("W", int(rng.integers(len(red.W)))) for _ in range(n_pesos)] + [("b", int(rng.integers(len(red.b) - 1))) for _ in range(n_sesgos)]
    for tipo, l in objetivos:
        arr, grad = (red.W[l], dW[l]) if tipo == "W" else (red.b[l], db[l])
        i = tuple(int(rng.integers(s)) for s in arr.shape)
        w0 = arr[i]
        arr[i] = w0 + eps; jm = red.perdida(Xb, yb, pesos)
        arr[i] = w0 - eps; jn = red.perdida(Xb, yb, pesos)
        arr[i] = w0
        num, ana = (jm - jn) / (2 * eps), float(grad[i])
        filas.append({"parametro": f"{tipo}{l + 1}[{','.join(map(str, i))}]", "analitico": ana, "numerico": float(num),
                      "error_relativo": float(abs(ana - num) / max(abs(ana) + abs(num), 1e-12))})
    return filas


def verificar_normalizacion(exp):
    """El escalador se ajusta SOLO con entrenamiento: ahí la media es 0 y la desviación 1; en validación/prueba no."""
    cols = exp["columnas"]
    constantes = [c for c, s in zip(cols, exp["Xtr"].std(axis=0)) if s < 1e-12]     # sin variación en entrenamiento: z = 0
    util = [j for j, c in enumerate(cols) if c not in constantes]

    def resumen(X):
        return {"media_abs_max": float(np.abs(X.mean(axis=0)).max()), "desv_min": float(X[:, util].std(axis=0).min()),
                "desv_max": float(X[:, util].std(axis=0).max()), "min": float(X.min()), "max": float(X.max())}
    out = {"entrenamiento": resumen(exp["Xtr"]), "variables_constantes": constantes}
    for nombre, (X, _) in exp["conjuntos"].items():
        out[nombre] = resumen(X)
    out["por_variable_entrenamiento"] = [{"variable": c, "media": float(m), "desv": float(s)}
                                         for c, m, s in zip(cols, exp["Xtr"].mean(axis=0), exp["Xtr"].std(axis=0))]
    return out


def reproducibilidad(red):
    ruta = RUTA_MODELOS / "red_densa.npz"
    if not ruta.exists():
        return {"comparado": False, "motivo": "no existe modelos/red_densa.npz (corra modelo_red_densa.py con --backend numpy)"}
    guardada = RedDensaNumpy.cargar(ruta)
    if [w.shape for w in guardada.W] != [w.shape for w in red.W]:
        return {"comparado": True, "coincide": False, "motivo": "la arquitectura guardada es distinta (¿otras variables u otras épocas?)"}
    dif = max(max(float(np.abs(a - b).max()) for a, b in zip(guardada.W, red.W)),
              max(float(np.abs(a - b).max()) for a, b in zip(guardada.b, red.b)))
    return {"comparado": True, "coincide": bool(dif < 1e-9), "diferencia_maxima": dif}


# ----------------------------------------------------------------------------- métricas por umbral
def metricas_en_umbral(y, p, u):
    pred = p >= u
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    esp = tn / max(tn + fp, 1)
    return {"umbral": float(u), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "especificidad": esp, "f1": 2 * prec * rec / max(prec + rec, 1e-12), "accuracy": (tp + tn) / len(y),
            "exactitud_balanceada": (rec + esp) / 2, "alertas": tp + fp, "tasa_alertas": (tp + fp) / len(y)}


def barrido_umbral(y, p, n=101):
    return [metricas_en_umbral(y, p, u) for u in np.linspace(0, 1, n)]


def muestreo(arr_x, arr_y, n=200):
    i = np.unique(np.linspace(0, len(arr_x) - 1, min(n, len(arr_x))).astype(int))
    return np.round(np.asarray(arr_x)[i], 5).tolist(), np.round(np.asarray(arr_y)[i], 5).tolist()


def curvas(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    rx, ry = muestreo(fpr, tpr)
    px, py = muestreo(rec, prec)
    return {"roc": {"fpr": rx, "tpr": ry}, "pr": {"recall": px, "precision": py},
            "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "prevalencia": float(y.mean())}


def histograma(y, p, bins=40):
    b = np.linspace(0, 1, bins + 1)
    return {"bordes": b.round(4).tolist(), "no_fraude": np.histogram(p[y == 0], b)[0].tolist(), "fraude": np.histogram(p[y == 1], b)[0].tolist()}


def calibracion(y, p, factor, bins=10):
    """Brier y ECE (error esperado de calibración, bins de igual ancho) del puntaje crudo y del ajustado por prevalencia."""
    odds = np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)) * factor
    ajustado = odds / (1 + odds)
    out = {"prevalencia": float(y.mean())}
    for nombre, q in (("crudo", p), ("ajustado", ajustado)):
        corte = np.minimum((q * bins).astype(int), bins - 1)
        ece, tabla = 0.0, []
        for k in range(bins):
            sel = corte == k
            if sel.any():
                ece += sel.mean() * abs(y[sel].mean() - q[sel].mean())
                tabla.append({"bin": k, "n": int(sel.sum()), "prob_media": float(q[sel].mean()), "frecuencia_fraude": float(y[sel].mean())})
        out[nombre] = {"brier": float(brier_score_loss(y, q)), "ece": float(ece), "prob_media": float(q.mean()), "tabla": tabla}
    return out


# ----------------------------------------------------------------------------- figuras
def fig_aprendizaje(h, mejor, carpeta):
    ep = np.arange(1, len(h["perdida_entrenamiento"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    ax[0].plot(ep, h["perdida_entrenamiento"], label="entrenamiento", color=est.AZUL)
    ax[0].plot(ep, h["perdida_validacion"], label="validación", color=est.NARANJA)
    ax[0].axvline(mejor, ls="--", c=est.TINTA_SUAVE, lw=1.2); ax[0].text(mejor, ax[0].get_ylim()[1] * 0.97, f" mejor época = {mejor}", fontsize=8.5, color=est.TINTA_SUAVE, va="top")
    ax[0].set(title="Pérdida J (entropía cruzada ponderada + L2)", xlabel="época", ylabel="J"); ax[0].legend()
    ax[1].plot(ep, h["accuracy_entrenamiento"], label="exactitud, entrenamiento", color=est.AZUL)
    ax[1].plot(ep, h["accuracy_validacion"], label="exactitud, validación", color=est.NARANJA)
    ax[1].plot(ep, h["exactitud_balanceada_validacion"], label="exactitud balanceada, validación", color=est.AGUA)
    ax[1].plot(ep, h["pr_auc_validacion"], label="PR-AUC, validación", color=est.VIOLETA)
    ax[1].axvline(mejor, ls="--", c=est.TINTA_SUAVE, lw=1.2)
    ax[1].set(title="Exactitud (corte 0,5) y PR-AUC", xlabel="época", ylim=(0, 1.02)); ax[1].legend(loc="lower right", fontsize=8)
    razon = np.array(h["razon_actualizacion"])
    for l in range(razon.shape[1]):
        ax[2].plot(ep, razon[:, l], label=f"capa {l + 1}", color=est.CATEGORICA[l])
    ax[2].set(title="Tamaño del paso: ‖ΔW‖ / ‖W‖", xlabel="época", yscale="log"); ax[2].legend()
    fig.tight_layout(); fig.savefig(carpeta / "curvas_aprendizaje.png", dpi=150); plt.close(fig)


def fig_gradientes(h, carpeta):
    g, glob, ep = np.array(h["norma_gradiente"]), np.array(h["norma_gradiente_global"]), np.arange(1, len(h["norma_gradiente"]) + 1)
    muertas = np.array(h["fraccion_relu_muertas"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for l in range(g.shape[1]):
        ax[0].plot(ep, g[:, l], label=f"capa {l + 1}", color=est.CATEGORICA[l])
    ax[0].plot(ep, glob, label="global", color=est.TINTA, ls="--", lw=1.4)
    ax[0].set(title="Norma del gradiente ‖dJ/dW‖ por capa", xlabel="época", yscale="log"); ax[0].legend()
    for l in range(muertas.shape[1]):
        ax[1].plot(ep, muertas[:, l] * 100, label=f"capa oculta {l + 1}", color=est.CATEGORICA[l])
    ax[1].set(title="Neuronas ReLU «muertas» (nunca se activan)", xlabel="época", ylabel="% de la capa"); ax[1].legend()
    fig.tight_layout(); fig.savefig(carpeta / "gradientes_por_capa.png", dpi=150); plt.close(fig)


def fig_confusion(matrices, carpeta):
    fig, ejes = plt.subplots(1, len(matrices), figsize=(4.8 * len(matrices), 4.2), squeeze=False)
    for ax, (nombre, m) in zip(ejes[0], matrices.items()):
        c = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(c, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("s", est.SECUENCIAL[:5]), aspect="equal")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{c[i, j]:,}", ha="center", va="center", color="white" if c[i, j] > c.max() / 2 else est.TINTA, fontsize=13)
        ax.set(title=nombre, xticks=[0, 1], yticks=[0, 1], xticklabels=["pred. normal", "pred. riesgo"], yticklabels=["real normal", "real fraude"])
        ax.grid(False)
    fig.tight_layout(); fig.savefig(carpeta / "matrices_confusion.png", dpi=150); plt.close(fig)


def fig_puntajes(hist, umbral, carpeta):
    fig, ejes = plt.subplots(1, len(hist), figsize=(5.6 * len(hist), 4), squeeze=False)
    for ax, (nombre, h) in zip(ejes[0], hist.items()):
        b = np.array(h["bordes"]); c = (b[:-1] + b[1:]) / 2; w = b[1] - b[0]
        ax.bar(c, h["no_fraude"], w * 0.95, alpha=0.75, color=est.COLOR_NO_FRAUDE, label="no fraude")
        ax.bar(c, h["fraude"], w * 0.95, alpha=0.75, color=est.COLOR_FRAUDE, label="fraude")
        ax.axvline(umbral, c=est.TINTA, ls="--", lw=1.2, label=f"umbral ALTO = {umbral:.2f}")
        ax.set(title=nombre, xlabel="puntaje de riesgo", ylabel="cuentas (escala log)", yscale="log"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(carpeta / "distribucion_puntajes.png", dpi=150); plt.close(fig)


def fig_roc_pr(cur, carpeta):
    pruebas = [k for k in cur if k.startswith("prueba")]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for i, nombre in enumerate(pruebas):
        c = cur[nombre]["red_densa"]
        ax[0].plot(c["roc"]["fpr"], c["roc"]["tpr"], color=est.CATEGORICA[i], label=f"{nombre.replace('prueba ', '')} (AUC={c['roc_auc']:.2f})")
        ax[1].plot(c["pr"]["recall"], c["pr"]["precision"], color=est.CATEGORICA[i], label=f"{nombre.replace('prueba ', '')} (PR-AUC={c['pr_auc']:.2f}; azar={c['prevalencia']:.2f})")
    ax[0].plot([0, 1], [0, 1], "--", c=est.EJE); ax[0].set(title="Curva ROC (red densa, escenarios de prueba)", xlabel="Tasa de falsos positivos", ylabel="Sensibilidad"); ax[0].legend(fontsize=8, loc="lower right")
    ax[1].set(title="Curva precisión-recall (red densa)", xlabel="Recall", ylabel="Precisión", ylim=(0, 1.02)); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(carpeta / "roc_pr_prueba.png", dpi=150); plt.close(fig)


def fig_umbral(barridos, u_alto, carpeta):
    pruebas = [k for k in barridos if k.startswith("prueba")]
    fig, ejes = plt.subplots(1, len(pruebas), figsize=(6 * len(pruebas), 4.2), squeeze=False)
    for ax, nombre in zip(ejes[0], pruebas):
        b = pd.DataFrame(barridos[nombre])
        for col, color, lab in (("precision", est.AZUL, "precisión"), ("recall", est.NARANJA, "recall"), ("f1", est.AGUA, "F1"), ("especificidad", est.VIOLETA, "especificidad")):
            ax.plot(b["umbral"], b[col], color=color, label=lab)
        ax.axvline(u_alto, c=est.TINTA, ls="--", lw=1.2); ax.text(u_alto, 0.03, f" umbral ALTO {u_alto:.2f}", fontsize=8.5)
        ax.set(title=nombre.replace("prueba ", "Prueba: "), xlabel="umbral de decisión", ylim=(0, 1.02)); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(carpeta / "curvas_umbral.png", dpi=150); plt.close(fig)


def fig_calibracion(cal, carpeta):
    pruebas = [k for k in cal if k.startswith("prueba")]
    fig, ejes = plt.subplots(1, len(pruebas), figsize=(5.6 * len(pruebas), 4.6), squeeze=False)
    for ax, nombre in zip(ejes[0], pruebas):
        ax.plot([0, 1], [0, 1], "--", c=est.EJE, label="calibración perfecta")
        for clave, color, lab in (("crudo", est.NARANJA, "puntaje crudo"), ("ajustado", est.AZUL, "ajustado por prevalencia")):
            t = pd.DataFrame(cal[nombre][clave]["tabla"])
            ax.plot(t["prob_media"], t["frecuencia_fraude"], "o-", color=color, ms=6, label=f"{lab} (ECE={cal[nombre][clave]['ece']:.3f})")
        ax.set(title=nombre.replace("prueba ", "Prueba: "), xlabel="probabilidad predicha (media por intervalo)", ylabel="frecuencia observada de fraude", xlim=(0, 1), ylim=(0, 1)); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(carpeta / "calibracion.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--log-epocas", type=int, default=10)
    ap.add_argument("--backend", default="numpy")
    a = ap.parse_args()
    if a.backend != "numpy":
        print("El diagnóstico detallado solo existe para el backend numpy (retropropagación visible). Se omite.")
        return

    oro = leer_tabla(RUTA_ORO / "oro_cuentas")
    cols = [c for c in oro.columns if c not in COLUMNAS_NO_FEATURE and c not in FEATURES_FUGA]   # modelo «honesto»
    print(f"Reentrenando el modelo sin variables de fuga ({len(cols)} variables) con la semilla {SEMILLA} y registro por época:\n")
    exp = correr_experimento("sin variables de fuga", cols, oro, "numpy", a.epocas, semilla=SEMILLA, verbose=True, log_epocas=a.log_epocas)
    red = exp["modelos"]["red_densa"]
    h = red.historia
    mejor = int(red.mejor_epoca)
    umbral = exp["resultados"]["red_densa"]["validacion_interna"]["umbral"]
    prev = exp["prevalencia_entrenamiento"]
    factor = prev / (1 - prev)

    carpeta = RUTA_REPORTES / "figuras"
    carpeta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"epoca": np.arange(1, len(h["perdida_entrenamiento"]) + 1), **{k: v for k, v in h.items() if k in (
        "perdida_entrenamiento", "perdida_validacion", "accuracy_entrenamiento", "accuracy_validacion",
        "exactitud_balanceada_validacion", "pr_auc_validacion", "norma_gradiente_global", "segundos")},
        **{f"norma_gradiente_capa{l + 1}": np.array(h["norma_gradiente"])[:, l] for l in range(len(red.W))},
        **{f"razon_actualizacion_capa{l + 1}": np.array(h["razon_actualizacion"])[:, l] for l in range(len(red.W))},
        **{f"relu_muertas_capa{l + 1}": np.array(h["fraccion_relu_muertas"])[:, l] for l in range(len(red.W) - 1)}}
    ).to_csv(RUTA_REPORTES / "log_entrenamiento.csv", index=False)

    print("\n--- Verificaciones ---")
    norm = verificar_normalizacion(exp)
    e = norm["entrenamiento"]
    print(f"Normalización (entrenamiento): |media| máx = {e['media_abs_max']:.2e}; desviación entre {e['desv_min']:.4f} y {e['desv_max']:.4f}"
          + (f" (sin contar las constantes {norm['variables_constantes']}, que quedan en 0)" if norm["variables_constantes"] else ""))
    for nombre in exp["conjuntos"]:
        n = norm[nombre]
        print(f"   {nombre}: |media| máx = {n['media_abs_max']:.3f}; desviación entre {n['desv_min']:.3f} y {n['desv_max']:.3f}")
    repro = reproducibilidad(red)
    print("Reproducibilidad frente a modelos/red_densa.npz:", "no comparado (" + repro["motivo"] + ")" if not repro["comparado"] else
          f"{'IDÉNTICO' if repro['coincide'] else 'DIFERENTE'}" + (f" (diferencia máxima {repro['diferencia_maxima']:.1e})" if "diferencia_maxima" in repro else f" ({repro['motivo']})"))
    Xva, yva = exp["conjuntos"]["validacion_interna"]
    gc = gradient_check_real(red, Xva, yva)
    gc_max = max(f["error_relativo"] for f in gc)
    print(f"Gradient checking con datos reales: {len(gc)} parámetros, error relativo máximo = {gc_max:.2e}, mediana = {np.median([f['error_relativo'] for f in gc]):.2e}")

    # métricas por conjunto
    conjuntos = {"validación interna": exp["conjuntos"]["validacion_interna"]}
    conjuntos.update({f"prueba {e}": exp["conjuntos"][f"prueba_{e}"] for e in exp["pruebas"]})
    matrices, en_umbral, barridos, cur, hist, cal = {}, {}, {}, {}, {}, {}
    print(f"\n--- Desempeño en el umbral ALTO = {umbral:.3f} (máximo F1 en validación) ---")
    for nombre, (X, y) in conjuntos.items():
        p = red.predict_proba(X)
        m = metricas_en_umbral(y, p, umbral)
        en_umbral[nombre] = m
        matrices[nombre] = {k: m[k] for k in ("tn", "fp", "fn", "tp")}
        barridos[nombre] = barrido_umbral(y, p)
        cur[nombre] = {"red_densa": curvas(y, p), "logistica": curvas(y, exp["modelos"]["logistica"].predict_proba(X))}
        hist[nombre] = histograma(y, p)
        cal[nombre] = calibracion(y, p, factor)
        print(f"{nombre:34s} TP={m['tp']:>4} FP={m['fp']:>4} FN={m['fn']:>4} TN={m['tn']:>5} | precisión {m['precision']:.3f} recall {m['recall']:.3f} "
              f"especificidad {m['especificidad']:.3f} F1 {m['f1']:.3f} | PR-AUC {cur[nombre]['red_densa']['pr_auc']:.3f} ROC-AUC {cur[nombre]['red_densa']['roc_auc']:.3f}")
    print("\n--- Calibración (Brier / ECE): puntaje crudo vs. ajustado por prevalencia ---")
    for nombre, c in cal.items():
        print(f"{nombre:34s} prevalencia {c['prevalencia']:.3f} | crudo: media {c['crudo']['prob_media']:.3f} Brier {c['crudo']['brier']:.3f} ECE {c['crudo']['ece']:.3f} | "
              f"ajustado: media {c['ajustado']['prob_media']:.3f} Brier {c['ajustado']['brier']:.3f} ECE {c['ajustado']['ece']:.3f}")

    # pesos y gradientes de un lote real
    rng = np.random.default_rng(SEMILLA)
    idx = rng.choice(len(exp["ytr"]), size=256, replace=False)
    Xb, yb = exp["Xtr"][idx], exp["ytr"][idx].astype(float)
    pesos_b = np.where(yb == 1, red.pesos_clase["1"], red.pesos_clase["0"])
    dW, db = red.gradientes(Xb, yb, pesos_b, entrenando=False)
    par = red.parametros()
    resumen_capas = []
    for l in range(len(red.W)):
        resumen_capas.append({"capa": l + 1, "forma": list(red.W[l].shape), "parametros": int(red.W[l].size + red.b[l].size),
                              "W_media": float(red.W[l].mean()), "W_desv": float(red.W[l].std()), "W_min": float(red.W[l].min()), "W_max": float(red.W[l].max()),
                              "W_norma": float(np.linalg.norm(red.W[l])), "b_media": float(red.b[l].mean()), "b_norma": float(np.linalg.norm(red.b[l])),
                              "dW_norma_lote": float(np.linalg.norm(dW[l])), "db_norma_lote": float(np.linalg.norm(db[l])),
                              "dW_max_abs_lote": float(np.abs(dW[l]).max()),
                              "pesos_casi_cero_pct": float(np.mean(np.abs(red.W[l]) < 1e-3) * 100)})
    pg = {"variables": cols, "arquitectura": red.tamanos, "W": par["W"], "b": par["b"],
          "dW_lote": [np.round(g, 8).tolist() for g in dW], "db_lote": [np.round(g, 8).tolist() for g in db],
          "lote": {"n": 256, "fraude": int(yb.sum()), "perdida": red.perdida(Xb, yb, pesos_b)}, "resumen_capas": resumen_capas}
    (RUTA_REPORTES / "pesos_y_gradientes.json").write_text(json.dumps(limpiar_json(pg)), encoding="utf-8")

    fig_aprendizaje(h, mejor, carpeta); fig_gradientes(h, carpeta); fig_confusion(matrices, carpeta)
    fig_puntajes(hist, umbral, carpeta); fig_roc_pr(cur, carpeta); fig_umbral(barridos, umbral, carpeta); fig_calibracion(cal, carpeta)

    g0, g1 = np.array(h["norma_gradiente"][0]), np.array(h["norma_gradiente"][-1])
    ep_max = len(h["perdida_entrenamiento"])
    out = {
        "variables_entrada": cols, "n_variables": len(cols), "n_entrenamiento": exp["n_entrenamiento"], "n_validacion": int(len(yva)),
        "fraude_entrenamiento": exp["n_fraude_entrenamiento"], "prevalencia_entrenamiento": prev, "factor_prior": factor,
        "pesos_clase": red.pesos_clase, "arquitectura": red.tamanos, "n_parametros": red.n_parametros(),
        "parametros_por_capa": [int(w.size + b.size) for w, b in zip(red.W, red.b)],
        "hiperparametros": {"lr": red.lr, "l2": red.l2, "dropout": red.dropout, "batch": red.batch, "paciencia": red.paciencia,
                            "beta1": red.b1, "beta2": red.b2, "epsilon": red.eps, "epocas_max": red.epocas, "semilla": SEMILLA},
        "epocas_entrenadas": int(red.epocas_entrenadas), "mejor_epoca": mejor, "segundos": float(h["segundos"][-1]),
        "pr_auc_validacion_mejor": float(max(h["pr_auc_validacion"])), "umbral_alto": float(umbral),
        "resumen": {"J_ent_inicial": h["perdida_entrenamiento"][0], "J_ent_final": h["perdida_entrenamiento"][-1],
                    "J_val_inicial": h["perdida_validacion"][0], "J_val_en_mejor": h["perdida_validacion"][mejor - 1],
                    "J_val_final": h["perdida_validacion"][-1], "acc_val_en_mejor": h["accuracy_validacion"][mejor - 1],
                    "acc_bal_val_en_mejor": h["exactitud_balanceada_validacion"][mejor - 1],
                    "norma_gradiente_primera": g0.tolist(), "norma_gradiente_ultima": g1.tolist(),
                    "cociente_gradiente_ultima_primera": (g1 / np.maximum(g0, 1e-12)).tolist(),
                    "cociente_capa1_capa_salida_final": float(g1[0] / max(g1[-1], 1e-12)),
                    "relu_muertas_final": h["fraccion_relu_muertas"][-1], "razon_actualizacion_final": h["razon_actualizacion"][-1]},
        "historia": h, "normalizacion": norm, "reproducibilidad": repro,
        "gradient_check_real": gc, "gradient_check_error_max": gc_max, "resumen_capas": resumen_capas,
        "matrices_confusion": matrices, "metricas_en_umbral": en_umbral, "curva_umbral": barridos,
        "curvas": cur, "histograma_puntajes": hist, "calibracion": cal,
    }
    (RUTA_REPORTES / "diagnostico_entrenamiento.json").write_text(json.dumps(limpiar_json(out)), encoding="utf-8")
    ej = ejemplo_didactico()
    (RUTA_REPORTES / "ejemplo_didactico.json").write_text(json.dumps(ej, indent=2), encoding="utf-8")
    print(f"\nDiagnóstico listo: {ep_max} épocas (mejor: {mejor}), {red.n_parametros():,} parámetros, {h['segundos'][-1]:.1f} s; "
          f"gradient check = {gc_max:.2e}; ejemplo didáctico coincide con la clase: {ej['coincide_con_RedDensaNumpy']}")


if __name__ == "__main__":
    main()
