"""Simulador de una cuenta: convierte parámetros de COMPORTAMIENTO en cuentas y transacciones y las puntúa con el
motor real (reglas de calidad T1-T5 -> variables Oro -> normalización -> red densa).

Por qué así y no con un formulario de 28 casillas: la red no ve transacciones sueltas sino el comportamiento de una
cuenta en una ventana de tiempo (cuántas contrapartes distintas le envían, cuánto, en cuántos días, si participa en un
ciclo...). El simulador construye ese comportamiento con transacciones explícitas, lo inyecta en un fondo realista
(un escenario de AMLSim sin etiquetas) y deja que el motor haga TODO el cálculo, igual que en producción.

    parametros = presets_desde_oro(oro)["sospechoso"]
    cuentas, tx, objetivo, parametros = construir_caso(parametros, fondo_cuentas, fondo_tx)
    detalle = motor.auditar(cuentas, tx, objetivo)
"""
import numpy as np
import pandas as pd

from config import ESCENARIOS, ESCENARIO_ENTRENAMIENTO, RUTA_BRONCE

ID_OBJETIVO = 900_000_000            # id de la cuenta simulada (lejos de los ids de AMLSim, 0..19999)
ID_CONTRAPARTES = 900_000_001        # las contrapartes creadas reciben ids consecutivos desde aquí

# (nombre, etiqueta, grupo, mínimo, máximo, paso, ayuda)
PARAMETROS = [
    ("saldo_inicial", "Saldo inicial", "Cuenta", 0, 1000000, 100, "Saldo de la cuenta al inicio de la ventana."),
    ("n_remitentes", "Cuentas distintas que le envían", "Recepciones", 0, 60, 1, "Contrapartes de origen (fan-in)."),
    ("tx_por_remitente", "Transferencias por remitente", "Recepciones", 1, 6, 1, "Cuántas veces envía cada remitente."),
    ("monto_recibido", "Monto promedio recibido", "Recepciones", 1, 100000, 1, "Monto medio de cada transferencia recibida."),
    ("n_destinatarios", "Cuentas distintas a las que envía", "Envíos", 0, 60, 1, "Contrapartes de destino (fan-out)."),
    ("tx_por_destinatario", "Transferencias por destinatario", "Envíos", 1, 6, 1, "Cuántas veces envía a cada destinatario."),
    ("monto_enviado", "Monto promedio enviado", "Envíos", 1, 100000, 1, "Monto medio de cada transferencia enviada."),
    ("dia_inicio", "Día de inicio de la actividad", "Tiempo", 1, 200, 1, "Día de la ventana en que empieza (1 = primer día)."),
    ("dias_actividad", "Días en que se concentra", "Tiempo", 1, 200, 1, "Todas las transferencias caen en este número de días."),
    ("largo_ciclo", "Largo del ciclo (0 = ninguno)", "Estructura", 0, 6, 1, "A→B→C→…→A. 2 = ida y vuelta, 3 = triangulación."),
    ("monto_ciclo", "Monto que circula en el ciclo", "Estructura", 1, 100000, 1, "Monto de cada salto del ciclo."),
]
LIMITES = {n: (lo, hi) for n, _, _, lo, hi, _, _ in PARAMETROS}
ENTEROS = {"n_remitentes", "tx_por_remitente", "n_destinatarios", "tx_por_destinatario", "dia_inicio",
           "dias_actividad", "largo_ciclo"}


def cargar_fondo(escenario):
    """Cuentas y transacciones SIN etiqueta de un escenario de Bronce, más la etiqueta real aparte."""
    if escenario not in ESCENARIOS:
        raise ValueError(f"Escenario desconocido: {escenario}")
    carpeta = RUTA_BRONCE / escenario
    if not (carpeta / "nodes.csv").exists():
        raise FileNotFoundError("No hay datos en data/bronce/. Corra primero el pipeline (o tests/datos_sinteticos.py).")
    nodes = pd.read_csv(carpeta / "nodes.csv")
    tx = pd.read_csv(carpeta / "transactions.csv")
    cuentas = nodes[["nodeid", "init_balance"]].set_axis(["cuenta_id", "saldo_inicial"], axis=1)
    trans = tx[["sourceNodeId", "targetNodeId", "value", "time"]].set_axis(
        ["cuenta_origen", "cuenta_destino", "monto", "paso"], axis=1)
    return cuentas, trans, nodes.set_index("nodeid")["isFraud"]


def validar_parametros(p, ventana):
    """Recorta cada parámetro a su rango y fija valores por defecto; devuelve un diccionario limpio."""
    base = {n: lo for n, _, _, lo, _, _, _ in PARAMETROS}
    base.update({"n_remitentes": 3, "tx_por_remitente": 1, "monto_recibido": 200, "n_destinatarios": 3,
                 "tx_por_destinatario": 1, "monto_enviado": 200, "dia_inicio": 1, "dias_actividad": ventana,
                 "saldo_inicial": 2000, "monto_ciclo": 200, "semilla": 7})
    base.update({k: v for k, v in (p or {}).items() if k in base})
    out = {}
    for n, v in base.items():
        if n == "semilla":
            out[n] = int(v)
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"El parámetro «{n}» debe ser numérico.")
        if not np.isfinite(v):
            raise ValueError(f"El parámetro «{n}» no es un número válido.")
        lo, hi = LIMITES[n]
        if n in ("dia_inicio", "dias_actividad"):
            hi = max(hi, ventana)
        v = min(max(v, lo), hi)
        out[n] = int(round(v)) if n in ENTEROS else float(v)
    out["dia_inicio"] = min(out["dia_inicio"], ventana)
    out["dias_actividad"] = max(1, min(out["dias_actividad"], ventana - out["dia_inicio"] + 1))
    return out


def construir_caso(p, fondo_cuentas, fondo_tx):
    """Devuelve (cuentas, transacciones, id_objetivo, parametros): el fondo + la cuenta simulada y sus contrapartes.

    Las transferencias son explícitas, así que se pueden contar a mano:
      recepciones = n_remitentes * tx_por_remitente      envíos = n_destinatarios * tx_por_destinatario
      ciclo de largo k = k transferencias (objetivo -> c1 -> ... -> c(k-1) -> objetivo)
    """
    ventana = int(fondo_tx["paso"].max())
    p = validar_parametros(p, ventana)
    rng = np.random.default_rng(p["semilla"])
    d0, nd = p["dia_inicio"], p["dias_actividad"]
    dia = lambda k=None: (rng.integers(d0, d0 + nd, size=k) if k else int(rng.integers(d0, d0 + nd)))
    saldo_tipico = float(fondo_cuentas["saldo_inicial"].median())
    siguiente = [ID_CONTRAPARTES]
    nuevas = [ID_OBJETIVO]
    filas = []

    def contraparte():
        i = siguiente[0]; siguiente[0] += 1; nuevas.append(i); return i

    def monto(media):
        return round(max(0.01, float(media) * rng.uniform(0.8, 1.2)), 2)

    for _ in range(p["n_remitentes"]):                       # recepciones (fan-in)
        r = contraparte()
        for _ in range(p["tx_por_remitente"]):
            filas.append((r, ID_OBJETIVO, monto(p["monto_recibido"]), dia()))
    for _ in range(p["n_destinatarios"]):                    # envíos (fan-out)
        d = contraparte()
        for _ in range(p["tx_por_destinatario"]):
            filas.append((ID_OBJETIVO, d, monto(p["monto_enviado"]), dia()))
    k = p["largo_ciclo"]
    if k >= 2:                                               # ciclo: objetivo -> c1 -> ... -> c(k-1) -> objetivo
        nodos = [ID_OBJETIVO] + [contraparte() for _ in range(k - 1)]
        for j in range(k):
            filas.append((nodos[j], nodos[(j + 1) % k], monto(p["monto_ciclo"]), min(d0 + j, ventana)))

    cuentas_nuevas = pd.DataFrame({"cuenta_id": nuevas, "saldo_inicial": [p["saldo_inicial"]] + [saldo_tipico] * (len(nuevas) - 1)})
    tx_nuevas = pd.DataFrame(filas, columns=["cuenta_origen", "cuenta_destino", "monto", "paso"])
    return (pd.concat([fondo_cuentas, cuentas_nuevas], ignore_index=True),
            pd.concat([fondo_tx, tx_nuevas], ignore_index=True), ID_OBJETIVO, p)


def parametros_desde_fila(r, ventana, saldo=None):
    """Traduce una fila de la tabla Oro (una cuenta real) a los parámetros del simulador."""
    n_rem, n_des = int(round(r["contrapartes_origen"])), int(round(r["contrapartes_destino"]))
    ciclo = 3 if r["ciclos_3"] > 0 else (4 if r["ciclos_4"] > 0 else (2 if r["ciclos_2"] > 0 else 0))
    media_env = round(float(r["media_envio"]), 2) or 100.0
    return validar_parametros({
        "saldo_inicial": float(r["saldo_inicial"]) if saldo is None else saldo, "n_remitentes": n_rem,
        "tx_por_remitente": max(1, int(round(r["n_recepciones"] / max(r["contrapartes_origen"], 1)))) if n_rem else 1,
        "monto_recibido": round(float(r["media_recepcion"]), 2) or 100.0, "n_destinatarios": n_des,
        "tx_por_destinatario": max(1, int(round(r["n_envios"] / max(r["contrapartes_destino"], 1)))) if n_des else 1,
        "monto_enviado": media_env, "dia_inicio": max(1, int(round(float(r["primer_paso"]) * ventana))),
        "dias_actividad": int(round(float(r["duracion_actividad"]))) + 1, "largo_ciclo": ciclo, "monto_ciclo": media_env,
        "semilla": 7}, ventana)


def puntaje_caso(motor, parametros, fondo_cuentas, fondo_tx):
    """Puntaje de la cuenta simulada (sin calcular explicaciones): sirve para verificar presets."""
    c, t, id_obj, _ = construir_caso(parametros, fondo_cuentas, fondo_tx)
    _, _, _, oro, _, p = motor._calcular(c, t, None)
    return float(p[np.flatnonzero(oro["cuenta_id"].to_numpy() == id_obj)[0]])


def _mas_cercana_a_la_mediana(grupo, motor, n):
    z = motor.prep.transform(grupo[motor.columnas])
    dist = np.abs(z - np.median(z, axis=0)).sum(axis=1)
    return grupo.iloc[np.argsort(dist)[:n]]


def _elegir(grupo, motor, fondo, ventana, nivel, intentos=40):
    """Entre las cuentas reales más cercanas a la mediana del grupo, la primera cuya versión SIMULADA cae en `nivel`.
    Si ninguna lo logra, la de mayor (nivel ALTO) o menor (nivel BAJO) puntaje de las probadas."""
    mejor = None
    for _, r in _mas_cercana_a_la_mediana(grupo, motor, intentos).iterrows():
        par = parametros_desde_fila(r, ventana)
        pt = puntaje_caso(motor, par, *fondo)
        alcanzado = pt >= motor.umbral if nivel == "ALTO" else pt < motor.umbral_medio
        if alcanzado:
            return par
        if mejor is None or (pt > mejor[0] if nivel == "ALTO" else pt < mejor[0]):
            mejor = (pt, par)
    return mejor[1] if mejor else None


def _estructuracion_hasta_alto(fraude, motor, fondo, ventana, monto):
    """Caso sospechoso: estructuración intensa (muchos remitentes distintos, 2 transferencias cada uno, todo en 3 días,
    reenvío de lo recibido y un ciclo de 3 cuentas). Parte de un tamaño típico de las cuentas fraudulentas (percentil 75 de
    sus contrapartes de origen) y lo AUMENTA de 2 en 2 hasta que el motor real lo puntúa en nivel ALTO."""
    n0 = max(4, int(np.percentile(fraude["contrapartes_origen"], 75))) if len(fraude) else 8
    ultimo = None
    for n in range(n0, 61, 2):
        par = validar_parametros({"saldo_inicial": 2000, "n_remitentes": n, "tx_por_remitente": 2, "monto_recibido": monto,
                                  "n_destinatarios": 1, "tx_por_destinatario": 1, "monto_enviado": round(monto * n * 2, 2),
                                  "dia_inicio": max(1, ventana // 3), "dias_actividad": 3, "largo_ciclo": 3,
                                  "monto_ciclo": monto, "semilla": 7}, ventana)
        ultimo = par
        if puntaje_caso(motor, par, *fondo) >= motor.umbral:
            return par
    return ultimo


def presets_desde_oro(oro, ventana, escenario=ESCENARIO_ENTRENAMIENTO, motor=None, fondo=None):
    """Casos de demostración calculados con los datos (no escritos a mano), para que funcionen con cualquier dataset.

    normal        : cuenta NO fraudulenta, típica entre las de puntaje bajo, cuya versión simulada cae en nivel BAJO
    sospechoso    : estructuración intensa con ciclo, escalada hasta que el motor la puntúa en nivel ALTO
    pitufeo       : tipología fan-in de libro de texto (muchos remitentes distintos en pocos días)
    triangulacion : tipología de ciclo de 3 cuentas
    Con `motor` y `fondo` (cuentas, transacciones) los dos primeros se VERIFICAN con el motor real; sin ellos se usan
    las medianas de cada clase (la cuenta fraudulenta «mediana» suele quedar por debajo del umbral: el recall del modelo
    en el top 5 % es parcial, y un caso «promedio» no es un caso detectado).
    """
    d = oro[oro["escenario"] == escenario]
    if d.empty or d["es_fraude"].nunique() < 2:
        d = oro
    noFraude, fraude = d[d["es_fraude"] == 0], d[d["es_fraude"] == 1]
    monto_norm = round(float(noFraude["media_recepcion"].median()), 2) if len(noFraude) else 200.0
    presets = {}
    if motor is not None and fondo is not None and len(fraude) and len(noFraude):
        pf = motor.modelo.predict_proba(motor.prep.transform(fraude[motor.columnas]))
        pn = motor.modelo.predict_proba(motor.prep.transform(noFraude[motor.columnas]))
        detectadas = fraude[pf >= motor.umbral]
        grupo_f = detectadas if len(detectadas) >= 5 else fraude.iloc[np.argsort(-pf)[:max(5, len(fraude) // 4)]]
        tranquilas = noFraude[pn < motor.umbral_medio]
        grupo_n = tranquilas if len(tranquilas) >= 5 else noFraude
        presets["normal"] = _elegir(grupo_n, motor, fondo, ventana, "BAJO")
        presets["sospechoso"] = _estructuracion_hasta_alto(grupo_f, motor, fondo, ventana,
                                                           round(float(grupo_f["media_recepcion"].median()), 2) or 200.0)
    if "normal" not in presets or presets["normal"] is None:
        mediana = lambda g: parametros_desde_fila(g.median(numeric_only=True), ventana)
        presets["normal"] = mediana(noFraude if len(noFraude) else d)
        presets["sospechoso"] = mediana(fraude if len(fraude) else d)
    presets["pitufeo"] = {"saldo_inicial": 2000, "n_remitentes": 12, "tx_por_remitente": 1, "monto_recibido": monto_norm,
                          "n_destinatarios": 1, "tx_por_destinatario": 1, "monto_enviado": round(monto_norm * 12, 2),
                          "dia_inicio": 20, "dias_actividad": 4, "largo_ciclo": 0, "monto_ciclo": monto_norm, "semilla": 7}
    presets["triangulacion"] = {"saldo_inicial": 2000, "n_remitentes": 1, "tx_por_remitente": 1, "monto_recibido": monto_norm,
                                "n_destinatarios": 1, "tx_por_destinatario": 1, "monto_enviado": monto_norm,
                                "dia_inicio": 30, "dias_actividad": 5, "largo_ciclo": 3, "monto_ciclo": monto_norm, "semilla": 7}
    return {k: validar_parametros(v, ventana) for k, v in presets.items()}
