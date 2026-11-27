"""Motor de puntuación de riesgo: la pieza que se integra con el sistema de la entidad.

Recibe cuentas y transacciones NUEVAS (sin etiqueta) y devuelve un puntaje de riesgo por cuenta,
con nivel de alerta, ranking y las variables que más empujan el puntaje (razones para el analista).

    from motor_riesgo import MotorRiesgo
    motor = MotorRiesgo()                              # carga modelos/ y verifica su integridad (SHA-256)
    alertas, informe = motor.puntuar(cuentas, transacciones)

Entradas (pandas DataFrame):
    cuentas        : cuenta_id, saldo_inicial
    transacciones  : cuenta_origen, cuenta_destino, monto, fecha   (o `paso` = día de la ventana, desde 1)

Mismas reglas de calidad que la capa Plata (T1-T5): lo inválido NO se puntúa y queda reportado en `informe`.
Sin etiquetas: en producción no se conoce es_fraude; el modelo solo usa comportamiento transaccional.

Además de puntuar, el motor puede AUDITAR una cuenta (`auditar`): devuelve el valor crudo de cada variable, su versión
transformada (log con signo), la estandarizada con la media y desviación del entrenamiento, las preactivaciones z y
activaciones a de cada capa, el cálculo final de la neurona sigmoide y la explicación local por oclusión.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import RUTA_MODELOS
from oro_variables import variables_escenario
from red_densa_numpy import RedDensaNumpy

import joblib

DESCRIPCIONES = {
    "saldo_inicial": "saldo inicial de la cuenta", "n_envios": "cantidad de envíos", "suma_envios": "monto total enviado",
    "media_envio": "monto promedio de sus envíos", "max_envio": "monto máximo enviado",
    "contrapartes_destino": "envía a muchas cuentas distintas (fan-out)",
    "n_recepciones": "cantidad de recepciones", "suma_recepciones": "monto total recibido",
    "media_recepcion": "monto promedio recibido", "max_recepcion": "monto máximo recibido",
    "contrapartes_origen": "recibe de muchas cuentas distintas (fan-in)",
    "n_tx": "número total de transacciones", "dias_activos": "días con actividad",
    "primer_paso": "momento de su primera transacción", "ultimo_paso": "momento de su última transacción",
    "max_tx_en_un_dia": "máximo de transacciones en un solo día",
    "pico_relativo_dia": "pico de actividad en un día frente al total del día",
    "intensidad_relativa": "actividad concentrada en pocos días (relativa al total)",
    "ciclos_2": "transferencias de ida y vuelta", "ciclos_3": "participa en ciclos de 3 cuentas",
    "ciclos_4": "participa en ciclos de 4 cuentas", "tiene_transacciones": "tiene o no transacciones",
    "flujo_neto": "flujo neto (recibido − enviado)", "razon_recibido_enviado": "relación entre lo recibido y lo enviado",
    "razon_fan_in_out": "más cuentas que le envían que cuentas a las que envía",
    "diversidad_origen": "cada recepción viene de una cuenta distinta (patrón de pitufeo)",
    "diversidad_destino": "cada envío va a una cuenta distinta",
    "duracion_actividad": "duración de su actividad en la ventana",
}


class MotorRiesgo:
    def __init__(self, carpeta=RUTA_MODELOS, verificar_integridad=True):
        carpeta = Path(carpeta)
        self.meta = json.loads((carpeta / "metadatos.json").read_text(encoding="utf-8"))
        ruta = carpeta / self.meta["archivo_modelo"]
        if verificar_integridad:
            huella = hashlib.sha256(ruta.read_bytes()).hexdigest()
            if huella != self.meta["sha256_modelo"]:
                raise RuntimeError(f"El archivo {ruta.name} no coincide con su huella SHA-256: "
                                   "fue modificado o no corresponde a esta versión. No se carga.")
        pre = joblib.load(carpeta / "preprocesador.joblib")
        self.prep, self.columnas = pre["prep"], pre["columnas"]
        self.modelo = self._cargar_modelo(ruta)
        self.version = self.meta["version"]
        self.umbral = self.meta["umbral_alto"]
        self.umbral_medio = min(self.meta["umbral_medio"], self.umbral)
        # Corrección de prior: el entrenamiento con pesos «balanced» infla los puntajes (ver metadatos.json)
        self.factor_prior = float(self.meta.get("factor_prior", 1.0))

    @staticmethod
    def _cargar_modelo(ruta: Path):
        if ruta.suffix == ".npz":
            return RedDensaNumpy.cargar(ruta)
        if ruta.suffix == ".keras":
            from tensorflow import keras                   # import local: solo si el modelo es Keras

            class _K:
                red = keras.models.load_model(ruta)

                def predict_proba(self, X):
                    return self.red.predict(X, verbose=0).ravel()
            return _K()
        if ruta.suffix == ".joblib":
            m = joblib.load(ruta)

            class _S:
                def predict_proba(self, X):
                    return m.predict_proba(X)[:, 1]
            return _S()
        raise ValueError(f"Formato de modelo no soportado: {ruta.suffix}")

    # ------------------------------------------------------------------ calidad de entrada (reglas Plata)
    def _validar(self, cuentas, tx, inicio_ventana):
        inf = {"cuentas_recibidas": len(cuentas), "transacciones_recibidas": len(tx)}
        c = cuentas.copy()
        c["cuenta_id"] = pd.to_numeric(c["cuenta_id"], errors="coerce")
        c["saldo_inicial"] = pd.to_numeric(c["saldo_inicial"], errors="coerce")
        malas = c[["cuenta_id", "saldo_inicial"]].isna().any(axis=1) | (c["saldo_inicial"] < 0) \
            | c["cuenta_id"].duplicated(keep="first")
        inf["cuentas_rechazadas"] = int(malas.sum())
        c = c[~malas].astype({"cuenta_id": "int64"})

        t = tx.copy()
        if "paso" not in t.columns:
            f = pd.to_datetime(t["fecha"], errors="coerce")
            ini = pd.Timestamp(inicio_ventana) if inicio_ventana is not None else f.min()
            t["paso"] = (f - ini).dt.days + 1
        for col in ("cuenta_origen", "cuenta_destino", "monto", "paso"):
            t[col] = pd.to_numeric(t[col], errors="coerce")
        n0 = len(t)
        t = t.dropna(subset=["cuenta_origen", "cuenta_destino", "monto", "paso"])                       # T1
        t = t[(t["monto"] > 0) & (t["paso"] >= 1)]                                                       # T2
        t = t[t["cuenta_origen"].isin(c["cuenta_id"]) & t["cuenta_destino"].isin(c["cuenta_id"])]        # T3
        t = t[t["cuenta_origen"] != t["cuenta_destino"]]                                                 # T4
        inf["transacciones_rechazadas"] = n0 - len(t)
        t = t.astype({"cuenta_origen": "int64", "cuenta_destino": "int64", "paso": "int64"})
        t["monto"] = t["monto"].round(2)
        t = (t.groupby(["cuenta_origen", "cuenta_destino", "paso", "monto"], as_index=False)             # T5
             .size().rename(columns={"size": "n_registros_origen"}))
        inf["duplicados_colapsados"] = int(n0 - inf["transacciones_rechazadas"] - len(t))
        inf["ventana_dias"] = int(t["paso"].max()) if len(t) else 0
        return c, t, inf

    # ------------------------------------------------------------------ puntuación
    def probabilidad_ajustada(self, p):
        """Probabilidad de fraude ajustada por prevalencia (no por calibración empírica).

        El modelo se entrenó con pesos de clase «balanced», que equivalen a ver la clase fraude con prevalencia 50 %.
        Si odds_modelo = p/(1-p), las odds con la prevalencia de entrenamiento son odds_modelo * prev/(1-prev).
        """
        p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
        odds = p / (1 - p) * self.factor_prior
        return odds / (1 + odds)

    def _calcular(self, cuentas, transacciones, inicio_ventana):
        """Calidad de entrada -> variables Oro -> normalización -> red. Devuelve todo lo intermedio."""
        c, t, informe = self._validar(cuentas, transacciones, inicio_ventana)
        if c.empty:
            raise ValueError("Ninguna cuenta válida para puntuar.")
        base = c.assign(escenario="produccion", es_fraude=0)        # es_fraude es solo un marcador de formato
        oro = variables_escenario(base, t)
        X = self.prep.transform(oro[self.columnas])
        p = self.modelo.predict_proba(X)
        return c, t, informe, oro, X, p

    def _nivel(self, p):
        return np.select([p >= self.umbral, p >= self.umbral_medio], ["ALTO", "MEDIO"], "BAJO")

    def puntuar(self, cuentas, transacciones, inicio_ventana=None, k_razones=3):
        c, t, informe, oro, X, p = self._calcular(cuentas, transacciones, inicio_ventana)

        out = pd.DataFrame({"cuenta_id": oro["cuenta_id"].to_numpy(), "puntaje_riesgo": p.round(4)})
        out["probabilidad_estimada"] = self.probabilidad_ajustada(p).round(4)
        out["nivel"] = self._nivel(p)
        out["sin_transacciones"] = (oro["n_tx"].to_numpy() == 0)
        for j, (col, desc) in enumerate(self._razones(X, p, k_razones), start=1):
            out[f"razon_{j}"] = [DESCRIPCIONES.get(self.columnas[i], self.columnas[i]) if i >= 0 else ""
                                 for i in col]
        out = out.sort_values("puntaje_riesgo", ascending=False).reset_index(drop=True)
        out.insert(1, "ranking", np.arange(1, len(out) + 1))

        informe.update({"version_modelo": self.version, "umbral_alto": self.umbral,
                        "cuentas_puntuadas": len(out), **{f"cuentas_{n.lower()}": int((out["nivel"] == n).sum())
                                                          for n in ("ALTO", "MEDIO", "BAJO")}})
        if informe["ventana_dias"] and abs(informe["ventana_dias"] - self.meta["ventana_dias_entrenamiento"]) > 60:
            informe["advertencia_ventana"] = (f"La ventana de {informe['ventana_dias']} días difiere mucho de la de "
                                              f"entrenamiento ({self.meta['ventana_dias_entrenamiento']}): "
                                              "las variables de actividad pueden no ser comparables.")
        informe["deriva"] = self._deriva(X, p)
        return out, informe

    # ------------------------------------------------------------------ auditoría de UNA cuenta
    def auditar(self, cuentas, transacciones, cuenta_id, inicio_ventana=None):
        """Traza completa del cálculo de una cuenta: de las variables crudas al puntaje final.

        Requiere el modelo NumPy (única implementación con `traza`); con Keras/sklearn lanza NotImplementedError.
        """
        if not hasattr(self.modelo, "traza"):
            raise NotImplementedError("La auditoría capa por capa solo está disponible con el modelo NumPy "
                                      "(entrene con --backend numpy).")
        c, t, informe, oro, X, p = self._calcular(cuentas, transacciones, inicio_ventana)
        pos = np.flatnonzero(oro["cuenta_id"].to_numpy() == cuenta_id)
        if not len(pos):
            raise ValueError(f"La cuenta {cuenta_id} no existe o fue rechazada por las reglas de calidad de entrada.")
        i = int(pos[0])
        escala = self.prep.named_steps["escala"]
        crudo = oro[self.columnas].iloc[[i]]
        logs = self.prep.named_steps["log"].transform(crudo)[0]
        variables = [{"nombre": col, "descripcion": DESCRIPCIONES.get(col, col), "crudo": float(crudo.iloc[0, j]),
                      "log": float(logs[j]), "media_entrenamiento": float(escala.mean_[j]),
                      "desv_entrenamiento": float(escala.scale_[j]), "z": float(X[i, j])}
                     for j, col in enumerate(self.columnas)]
        traza = self.modelo.traza(X[i])
        cap = traza["capas"]
        for l in cap:
            a = np.asarray(l["a"])
            l["activas"] = int((a > 0).sum()) if l["tipo"] == "ReLU" else None
        a_prev = np.asarray(cap[-2]["a"])                                  # activaciones de la última capa oculta
        w_sal, b_sal = self.modelo.W[-1][:, 0], float(self.modelo.b[-1][0])
        contrib = [{"neurona": int(k + 1), "a": float(a_prev[k]), "w": float(w_sal[k]), "producto": float(a_prev[k] * w_sal[k])}
                   for k in range(len(a_prev))]
        z_sal = float(cap[-1]["z"][0])
        caidas = self._caidas(X[i:i + 1], p[i:i + 1])[0]
        orden = np.argsort(-caidas)
        razones = [{"variable": self.columnas[j], "descripcion": DESCRIPCIONES.get(self.columnas[j], self.columnas[j]),
                    "caida_logit": float(caidas[j])} for j in orden]
        puntaje = float(p[i])
        return {
            "cuenta_id": int(cuenta_id), "puntaje": puntaje, "probabilidad_estimada": float(self.probabilidad_ajustada(puntaje)),
            "nivel": str(self._nivel(np.array([puntaje]))[0]), "ranking": int((p > puntaje).sum() + 1), "de": int(len(p)),
            "percentil": float((p < puntaje).mean()), "umbral_alto": self.umbral, "umbral_medio": self.umbral_medio,
            "factor_prior": self.factor_prior, "variables": variables, "capas": cap,
            "salida": {"z": z_sal, "sesgo": b_sal, "suma_productos": float(sum(c["producto"] for c in contrib)),
                       "p": float(cap[-1]["a"][0]), "contribuciones": contrib},
            "razones": razones, "calidad": {k: v for k, v in informe.items()},
            "arquitectura": [int(x) for x in self.modelo.tamanos],
        }

    @staticmethod
    def _psi(valores, ref):
        """Índice de estabilidad poblacional frente a la distribución de entrenamiento.
        < 0,10 estable | 0,10–0,25 vigilar | > 0,25 deriva importante."""
        act = np.bincount(np.digitize(valores, ref["cortes"]), minlength=len(ref["prop"])) / max(len(valores), 1)
        e, a = np.clip(ref["prop"], 1e-4, None), np.clip(act, 1e-4, None)
        return float(np.sum((a - e) * np.log(a / e)))

    def _deriva(self, X, p):
        ref = self.meta["referencia"]
        psi_vars = {c: self._psi(X[:, j], ref["cortes_variables"][c]) for j, c in enumerate(self.columnas)}
        psi_p = self._psi(p, ref["cortes_puntaje"])
        peor = sorted(psi_vars.items(), key=lambda kv: -kv[1])[:5]
        n_graves = sum(v > 0.25 for v in psi_vars.values())
        if psi_p > 0.25 or n_graves >= 3:
            estado = "ALERTA"          # el puntaje o varias variables cambiaron: revisar/reentrenar
        elif psi_p > 0.10 or n_graves >= 1:
            estado = "VIGILAR"
        else:
            estado = "ESTABLE"
        return {"estado": estado, "psi_puntaje": round(psi_p, 4), "variables_mayor_psi": {k: round(v, 4) for k, v in peor}}

    def _caidas(self, X, p):
        """Oclusión: cuánto baja el logit del puntaje si cada variable se lleva al promedio de entrenamiento
        (0 en el espacio estandarizado). Matriz (cuentas x variables). Explicación local aproximada, no SHAP."""
        logit = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
        caidas, base = np.empty_like(X), logit(p)          # en logit, las cuentas con puntaje ~1 también discriminan
        for j in range(X.shape[1]):
            Xo = X.copy()
            Xo[:, j] = 0.0
            caidas[:, j] = base - logit(self.modelo.predict_proba(Xo))
        return caidas

    def _razones(self, X, p, k):
        """Las k variables con mayor caída por cuenta (solo las que bajan el logit más de 0,05)."""
        caidas = self._caidas(X, p)
        top = np.argsort(-caidas, axis=1)[:, :k]
        res = []
        for r in range(k):
            idx = top[:, r]
            valido = caidas[np.arange(len(p)), idx] > 0.05
            res.append((np.where(valido, idx, -1), None))
        return res
