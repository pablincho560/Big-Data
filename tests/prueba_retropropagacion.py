"""Pruebas de la retropropagación de src/red_densa_numpy.py.

1) Gradient checking: para cada parámetro theta se compara el gradiente analítico (retropropagación)
   con la derivada numérica por diferencias centrales:
        (J(theta + h) - J(theta - h)) / (2h)
   El error relativo  |g_analitico - g_numerico| / max(|g_analitico| + |g_numerico|, 1e-12)
   debe ser < 1e-5 (referencia habitual con float64).
2) Sanidad: la pérdida baja al entrenar y la red aprende un problema separable (XOR con ruido).
3) Propiedades: probabilidades en (0, 1) y determinismo con la misma semilla.

    python tests/prueba_retropropagacion.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from red_densa_numpy import RedDensaNumpy  # noqa: E402


def gradient_check(semilla=0, h=1e-5):
    rng = np.random.default_rng(semilla)
    X = rng.normal(size=(40, 6))
    y = (rng.random(40) < 0.3).astype(float)
    pesos = np.where(y == 1, 3.0, 0.7)                       # pesos de clase, como en el entrenamiento real
    red = RedDensaNumpy(6, capas=(5, 4), dropout=0.0, l2=1e-3, semilla=semilla)   # dropout=0: J determinista
    # Sesgos pequeños y no nulos: con b=0, una muestra con todas las activaciones previas en 0 deja z EXACTAMENTE
    # en 0, el punto donde ReLU no es derivable y la derivada numérica deja de ser válida (falso negativo del test).
    red.b = [rng.normal(0, 0.1, b.shape) for b in red.b]
    _, z, _ = red._forward(X)
    margen = min(float(np.min(np.abs(zz))) for zz in z[:-1])
    assert margen > 10 * h, f"hay preactivaciones a {margen:.1e} del pico de ReLU; cambie la semilla"

    dW, db = red.gradientes(X, y, pesos, entrenando=False)
    peor, total = 0.0, 0
    for l in range(len(red.W)):
        for params, grad in ((red.W[l], dW[l]), (red.b[l], db[l])):
            it = np.nditer(params, flags=["multi_index"], op_flags=["readwrite"])
            for _ in it:
                i = it.multi_index
                original = params[i]
                params[i] = original + h; j_mas = red.perdida(X, y, pesos)
                params[i] = original - h; j_menos = red.perdida(X, y, pesos)
                params[i] = original
                numerico = (j_mas - j_menos) / (2 * h)
                error = abs(grad[i] - numerico) / max(abs(grad[i]) + abs(numerico), 1e-12)
                peor = max(peor, error); total += 1
    return peor, total


def aprende_xor(semilla=1):
    rng = np.random.default_rng(semilla)
    X = rng.uniform(-1, 1, size=(3000, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)         # XOR: no separable linealmente
    X = X + rng.normal(0, 0.05, X.shape)
    tr, va = slice(0, 2400), slice(2400, None)
    red = RedDensaNumpy(2, capas=(16, 8), dropout=0.0, l2=0.0, lr=0.01, epocas=150, semilla=semilla)
    red.fit(X[tr], y[tr], X[va], y[va])
    exactitud = float(((red.predict_proba(X[va]) >= 0.5) == y[va]).mean())
    h = red.historia["perdida_entrenamiento"]
    return exactitud, h[0], h[-1]


def main():
    ok = True
    peor, total = gradient_check()
    paso = peor < 1e-5
    ok &= paso
    print(f"[{'OK' if paso else 'FALLA'}] Gradient check: {total} parámetros, error relativo máximo = {peor:.2e} (umbral 1e-5)")

    exactitud, j0, jf = aprende_xor()
    paso = exactitud > 0.95 and jf < j0
    ok &= paso
    print(f"[{'OK' if paso else 'FALLA'}] XOR con ruido: exactitud de validación = {exactitud:.3f} (> 0.95); "
          f"pérdida {j0:.3f} -> {jf:.3f}")

    r1 = RedDensaNumpy(4, semilla=7); r2 = RedDensaNumpy(4, semilla=7)
    X = np.random.default_rng(3).normal(size=(10, 4))
    p = r1.predict_proba(X)
    paso = bool(np.all((p > 0) & (p < 1)) and np.allclose(p, r2.predict_proba(X)))
    ok &= paso
    print(f"[{'OK' if paso else 'FALLA'}] Probabilidades en (0,1) y determinismo con la misma semilla")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
