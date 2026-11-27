"""Red neuronal densa con RETROPROPAGACIÓN escrita a mano en NumPy.

Para qué sirve:
  * Muestra, línea por línea, el algoritmo que Keras ejecuta por debajo (forward, pérdida, backward, Adam).
  * Se puede verificar con "gradient checking" (tests/prueba_retropropagacion.py): compara cada gradiente
    analítico contra una derivada numérica. Si coinciden, la retropropagación está bien implementada.
  * Registra, época por época, todo lo que hace falta para AUDITAR el entrenamiento: pérdidas, exactitud,
    normas del gradiente por capa, razón |ΔW|/|W| y neuronas ReLU «muertas» (ver `fit` y `historia`).
  * Expone una traza capa por capa de UNA cuenta (`traza`) para explicar el cálculo en vivo.
  * Funciona sin TensorFlow, así que es un respaldo reproducible del modelo.

Arquitectura (igual a la de Keras en modelo_red_densa.py, salvo BatchNorm que aquí se omite):
    entrada(d) -> Dense(64, ReLU) -> Dropout -> Dense(32, ReLU) -> Dropout -> Dense(16, ReLU) -> Dense(1, sigmoide)

Notación (m = tamaño del lote):
    a[0] = X                                   entrada, forma (m, d)
    z[l] = a[l-1] @ W[l] + b[l]                preactivación de la capa l
    a[l] = ReLU(z[l])  (capas ocultas)         a[L] = sigmoide(z[L]) = p  (salida)
    pérdida  J = (1/m) * sum_i w_i * BCE(y_i, p_i)  +  lambda * sum_l ||W[l]||^2
    BCE(y, p) = -[ y*log(p) + (1-y)*log(1-p) ]
    w_i = peso de clase (más alto para la clase fraude, que es la minoritaria)

Retropropagación (regla de la cadena):
    dz[L]   = (w_i / m) * (p - y)                       <- la sigmoide y la BCE se simplifican
    dW[l]   = a[l-1]^T @ dz[l] + 2*lambda*W[l]
    db[l]   = suma por filas de dz[l]
    da[l-1] = dz[l] @ W[l]^T            (se multiplica por la máscara de dropout si la hubo)
    dz[l-1] = da[l-1] * 1[z[l-1] > 0]   (derivada de ReLU)
"""
import time

import numpy as np
from sklearn.metrics import average_precision_score


def sigmoide(z):
    # Versión estable: evita overflow en exp() para valores muy negativos/positivos.
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _norma(a):
    return float(np.linalg.norm(a))


class RedDensaNumpy:
    def __init__(self, n_entradas, capas=(64, 32, 16), lr=1e-3, l2=1e-4, dropout=0.3,
                 epocas=200, batch=256, paciencia=15, semilla=42, beta1=0.9, beta2=0.999, eps=1e-8, verbose=0):
        self.tamanos = [n_entradas, *capas, 1]
        self.lr, self.l2, self.dropout = lr, l2, dropout
        self.epocas, self.batch, self.paciencia = epocas, batch, paciencia
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.verbose = verbose                       # imprime una línea de registro cada `verbose` épocas (0 = silencio)
        self.rng = np.random.default_rng(semilla)
        self._inicializar()

    # ------------------------------------------------------------------ parámetros
    def _inicializar(self):
        """Inicialización He (apropiada para ReLU): W ~ N(0, 2/fan_in); b = 0."""
        self.W, self.b = [], []
        for fan_in, fan_out in zip(self.tamanos[:-1], self.tamanos[1:]):
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    # ------------------------------------------------------------------ paso hacia adelante
    def _forward(self, X, entrenando=False):
        a, z, mascaras = [X], [], []
        n_capas = len(self.W)
        for l in range(n_capas):
            zl = a[-1] @ self.W[l] + self.b[l]
            z.append(zl)
            if l < n_capas - 1:                                   # capa oculta: ReLU (+ dropout al entrenar)
                al = np.maximum(zl, 0.0)
                if entrenando and self.dropout > 0:
                    m = (self.rng.random(al.shape) >= self.dropout) / (1.0 - self.dropout)   # dropout invertido
                    al = al * m
                    mascaras.append(m)
                else:
                    mascaras.append(None)
            else:                                                  # salida: sigmoide
                al = sigmoide(zl)
            a.append(al)
        return a, z, mascaras

    # ------------------------------------------------------------------ pérdida
    def _perdida_desde_p(self, p, y, pesos):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        reg = self.l2 * sum(np.sum(w ** 2) for w in self.W)
        return float(np.mean(pesos * bce) + reg)

    def perdida(self, X, y, pesos, entrenando=False):
        a, _, _ = self._forward(X, entrenando)
        return self._perdida_desde_p(a[-1].ravel(), y, pesos)

    # ------------------------------------------------------------------ retropropagación
    def gradientes(self, X, y, pesos, entrenando=True):
        """Devuelve (dW, db) analíticos de J respecto a todos los parámetros."""
        m = X.shape[0]
        a, z, mascaras = self._forward(X, entrenando)
        L = len(self.W)
        dW, db = [None] * L, [None] * L

        dz = ((a[-1].ravel() - y) * pesos / m).reshape(-1, 1)      # dJ/dz[L]
        for l in range(L - 1, -1, -1):
            dW[l] = a[l].T @ dz + 2.0 * self.l2 * self.W[l]
            db[l] = dz.sum(axis=0)
            if l > 0:
                da = dz @ self.W[l].T                                # propaga hacia la capa anterior
                if mascaras[l - 1] is not None:
                    da = da * mascaras[l - 1]                        # el dropout también "filtra" el gradiente
                dz = da * (z[l - 1] > 0)                             # derivada de ReLU
        return dW, db

    # ------------------------------------------------------------------ optimizador Adam
    def _adam(self, dW, db):
        self.t += 1
        for l in range(len(self.W)):
            for p, g, m, v in ((self.W, dW, self.mW, self.vW), (self.b, db, self.mb, self.vb)):
                m[l] = self.b1 * m[l] + (1 - self.b1) * g[l]
                v[l] = self.b2 * v[l] + (1 - self.b2) * g[l] ** 2
                m_hat = m[l] / (1 - self.b1 ** self.t)               # corrección de sesgo
                v_hat = v[l] / (1 - self.b2 ** self.t)
                p[l] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    # ------------------------------------------------------------------ interfaz común (fit / predict_proba)
    def fit(self, Xtr, ytr, Xva, yva, detalle=True):
        """Entrena con mini-lotes + Adam y parada temprana sobre PR-AUC de validación.

        Con detalle=True (por defecto) llena `self.historia` con UNA entrada por época:
          perdida_entrenamiento / perdida_validacion   J (BCE ponderada + L2), con dropout apagado
          accuracy_entrenamiento / accuracy_validacion  exactitud con corte 0.5
          exactitud_balanceada_validacion               promedio de sensibilidad y especificidad con corte 0.5
          pr_auc_validacion                             criterio de parada temprana
          norma_gradiente                               ||dJ/dW[l]|| de cada capa, promedio sobre los mini-lotes
          norma_gradiente_global                        raíz de la suma de cuadrados de todas las capas
          razon_actualizacion                           ||W_después - W_antes|| / ||W_antes|| por capa (tamaño del paso)
          fraccion_relu_muertas                         neuronas ocultas que no se activan con NINGÚN ejemplo de validación
          segundos                                      tiempo acumulado
        El detalle solo MIRA: no consume números aleatorios, así que la trayectoria es idéntica con o sin él.
        """
        ytr = np.asarray(ytr, dtype=float)
        yva = np.asarray(yva, dtype=float)
        n, n1 = len(ytr), ytr.sum()
        w_clase = {0: n / (2 * (n - n1)), 1: n / (2 * n1)}          # pesos "balanced"
        pesos = np.where(ytr == 1, w_clase[1], w_clase[0])
        pesos_va = np.where(yva == 1, w_clase[1], w_clase[0])
        self.pesos_clase = {"0": float(w_clase[0]), "1": float(w_clase[1])}

        mejor, mejor_pesos, sin_mejora, self.mejor_epoca = -np.inf, None, 0, 0
        claves = ["perdida_entrenamiento", "pr_auc_validacion"]
        if detalle:
            claves += ["perdida_validacion", "accuracy_entrenamiento", "accuracy_validacion",
                       "exactitud_balanceada_validacion", "norma_gradiente", "norma_gradiente_global",
                       "razon_actualizacion", "fraccion_relu_muertas", "segundos"]
        self.historia = {k: [] for k in claves}
        t0 = time.perf_counter()
        for epoca in range(self.epocas):
            orden = self.rng.permutation(n)
            normas, razones = [], []
            for i in range(0, n, self.batch):
                idx = orden[i:i + self.batch]
                dW, db = self.gradientes(Xtr[idx], ytr[idx], pesos[idx], entrenando=True)
                if detalle:
                    antes = [w.copy() for w in self.W]
                    normas.append([_norma(g) for g in dW])
                self._adam(dW, db)
                if detalle:
                    razones.append([_norma(w - a) / (_norma(a) + 1e-12) for w, a in zip(self.W, antes)])

            a_va, z_va, _ = self._forward(Xva, entrenando=False)
            p_va = a_va[-1].ravel()
            pr = average_precision_score(yva, p_va)
            a_tr, _, _ = self._forward(Xtr, entrenando=False)
            p_tr = a_tr[-1].ravel()
            h = self.historia
            h["pr_auc_validacion"].append(float(pr))
            h["perdida_entrenamiento"].append(self._perdida_desde_p(p_tr, ytr, pesos))
            if detalle:
                h["perdida_validacion"].append(self._perdida_desde_p(p_va, yva, pesos_va))
                h["accuracy_entrenamiento"].append(float(np.mean((p_tr >= 0.5) == (ytr == 1))))
                h["accuracy_validacion"].append(float(np.mean((p_va >= 0.5) == (yva == 1))))
                pred = p_va >= 0.5
                sens = float(np.mean(pred[yva == 1])) if (yva == 1).any() else 0.0
                espe = float(np.mean(~pred[yva == 0])) if (yva == 0).any() else 0.0
                h["exactitud_balanceada_validacion"].append((sens + espe) / 2)
                g = np.mean(normas, axis=0)
                h["norma_gradiente"].append(g.tolist())
                h["norma_gradiente_global"].append(float(np.sqrt(np.sum(g ** 2))))
                h["razon_actualizacion"].append(np.mean(razones, axis=0).tolist())
                # neurona "muerta" = nunca se activa (z <= 0) para ningún ejemplo de validación
                h["fraccion_relu_muertas"].append([float(np.mean((zl > 0).sum(axis=0) == 0)) for zl in z_va[:-1]])
                h["segundos"].append(time.perf_counter() - t0)

            es_mejor = pr > mejor + 1e-6
            if es_mejor:
                mejor, sin_mejora, self.mejor_epoca = pr, 0, epoca + 1
                mejor_pesos = ([w.copy() for w in self.W], [b.copy() for b in self.b])
            else:
                sin_mejora += 1
            if self.verbose and detalle and (epoca == 0 or (epoca + 1) % self.verbose == 0 or es_mejor and epoca < 3):
                self._imprimir_epoca(epoca + 1, es_mejor)
            if not es_mejor and sin_mejora >= self.paciencia:
                if self.verbose:
                    print(f"  parada temprana: {self.paciencia} épocas sin mejorar PR-AUC de validación (época {epoca + 1})")
                break                                                # parada temprana
        if mejor_pesos is not None:                                  # restaurar los mejores pesos
            self.W, self.b = mejor_pesos
        self.epocas_entrenadas = len(self.historia["pr_auc_validacion"])
        if self.verbose:
            print(f"  mejor época: {self.mejor_epoca} (PR-AUC de validación = {mejor:.4f}); pesos restaurados a esa época")
        return self

    def _imprimir_epoca(self, e, es_mejor):
        h = self.historia
        g = " ".join(f"{v:.3f}" for v in h["norma_gradiente"][-1])
        r = " ".join(f"{v:.1e}" for v in h["razon_actualizacion"][-1])
        m = " ".join(f"{100 * v:.0f}%" for v in h["fraccion_relu_muertas"][-1])
        print(f"  época {e:>3} | J_ent {h['perdida_entrenamiento'][-1]:.4f} | J_val {h['perdida_validacion'][-1]:.4f} | "
              f"acc_val {h['accuracy_validacion'][-1]:.3f} | PR-AUC_val {h['pr_auc_validacion'][-1]:.4f}{' *' if es_mejor else '  '} | "
              f"‖dW‖ capas [{g}] | |ΔW|/|W| [{r}] | ReLU muertas [{m}] | {h['segundos'][-1]:.1f}s")

    def predict_proba(self, X):
        a, _, _ = self._forward(X, entrenando=False)
        return a[-1].ravel()

    # ------------------------------------------------------------------ inspección (para auditoría y exposición)
    def traza(self, x):
        """Cálculo capa por capa para UNA fila (ya normalizada). Devuelve z y a de cada capa, sin dropout."""
        a, z, _ = self._forward(np.asarray(x, dtype=float).reshape(1, -1), entrenando=False)
        L = len(self.W)
        capas = []
        for l in range(L):
            capas.append({"capa": l + 1, "tipo": "sigmoide" if l == L - 1 else "ReLU",
                          "neuronas": int(self.W[l].shape[1]), "z": z[l][0].tolist(), "a": a[l + 1][0].tolist()})
        return {"entrada": a[0][0].tolist(), "capas": capas, "p": float(a[-1][0, 0])}

    def parametros(self, decimales=6):
        """Pesos y sesgos como listas (para exportar a JSON)."""
        return {"W": [np.round(w, decimales).tolist() for w in self.W], "b": [np.round(b, decimales).tolist() for b in self.b]}

    def n_parametros(self):
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    def guardar(self, ruta_base):
        datos = {f"W{l}": w for l, w in enumerate(self.W)} | {f"b{l}": b for l, b in enumerate(self.b)}
        np.savez(str(ruta_base) + ".npz", **datos)

    @classmethod
    def cargar(cls, ruta_npz):
        """Reconstruye una red guardada con guardar(): solo pesos (sin dropout ni Adam), lista para predecir."""
        d = np.load(ruta_npz)
        n = len([k for k in d.files if k.startswith("W")])
        W, b = [d[f"W{l}"] for l in range(n)], [d[f"b{l}"] for l in range(n)]
        red = cls(W[0].shape[0], capas=tuple(w.shape[1] for w in W[:-1]), dropout=0.0)
        red.W, red.b = W, b
        return red
