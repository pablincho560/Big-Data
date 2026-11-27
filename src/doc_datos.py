"""Carga reportes/ y modelos/ y prepara TODOS los números y tablas que usan los documentos (registro «V»).

Ninguna cifra de los documentos se escribe a mano: sale de aquí, que a su vez lee los archivos que dejó el pipeline.
Si el pipeline se vuelve a correr (con datos oficiales, otra semilla...), los documentos se regeneran con las cifras nuevas.
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from config import ESCENARIO_ENTRENAMIENTO, ESCENARIOS, FEATURES_FUGA, RAIZ, RUTA_BRONCE, RUTA_MODELOS, RUTA_REPORTES
from doc_comun import ErrorDocumentacion, cient, f, miles, pct, tabla, tabla_df
from red_densa_numpy import sigmoide

NOMBRE_METRICA = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "recall_top5": "Recall@top 5 %"}


# ----------------------------------------------------------------------------- catálogo de las 33 variables de Oro
# (grupo, descripción y fórmula). Se contrasta con reportes/etapas_oro_descriptivas.csv: si Oro cambia, esta lista falla.
CATALOGO = {
    "saldo_inicial": ("Cuenta", "Saldo al inicio de la ventana (`init_balance` de AMLSim)."),
    "n_envios": ("Envíos", "Número de transferencias enviadas (tras colapsar duplicados exactos)."),
    "suma_envios": ("Envíos", "Monto total enviado."),
    "media_envio": ("Envíos", "Monto promedio de las transferencias enviadas."),
    "max_envio": ("Envíos", "Monto máximo enviado."),
    "min_envio": ("Envíos", "Monto mínimo enviado (VARIABLE DE FUGA: en estos datos los montos < 100 delatan al fraude)."),
    "contrapartes_destino": ("Envíos", "Cuentas distintas a las que envía (fan-out)."),
    "n_recepciones": ("Recepciones", "Número de transferencias recibidas."),
    "suma_recepciones": ("Recepciones", "Monto total recibido."),
    "media_recepcion": ("Recepciones", "Monto promedio recibido."),
    "max_recepcion": ("Recepciones", "Monto máximo recibido."),
    "min_recepcion": ("Recepciones", "Monto mínimo recibido (VARIABLE DE FUGA)."),
    "contrapartes_origen": ("Recepciones", "Cuentas distintas que le envían (fan-in)."),
    "n_tx": ("Actividad", "Transacciones totales de la cuenta (envíos + recepciones)."),
    "n_montos_pequenos": ("Actividad", "Transacciones con monto < 100 (VARIABLE DE FUGA)."),
    "n_duplicados_colapsados": ("Actividad", "Registros idénticos que Plata colapsó en una sola fila (VARIABLE DE FUGA)."),
    "dias_activos": ("Actividad", "Días distintos con al menos una transacción."),
    "primer_paso": ("Actividad", "Día de la primera transacción, dividido por el último día de la ventana (0–1)."),
    "ultimo_paso": ("Actividad", "Día de la última transacción, dividido por el último día de la ventana (0–1)."),
    "max_tx_en_un_dia": ("Ráfagas", "Máximo de transacciones de la cuenta en un solo día."),
    "pico_relativo_dia": ("Ráfagas", "Mayor fracción que la cuenta representa del total de transacciones de un día."),
    "intensidad_relativa": ("Ráfagas", "Suma sobre los días de esa fracción: actividad concentrada, relativa al día."),
    "ciclos_2": ("Grafo", "Transferencias de ida y vuelta: diag(A∘Aᵀ)."),
    "ciclos_3": ("Grafo", "Ciclos de 3 cuentas que pasan por la cuenta: diag(A²∘Aᵀ)."),
    "ciclos_4": ("Grafo", "Ciclos de 4 cuentas que pasan por la cuenta: diag(A²∘(A²)ᵀ)."),
    "tiene_transacciones": ("Derivadas", "1 si n_tx > 0. Es constante (todas 1) cuando todas las cuentas del escenario transan."),
    "prop_montos_pequenos": ("Derivadas", "n_montos_pequenos / n_tx (VARIABLE DE FUGA)."),
    "flujo_neto": ("Derivadas", "suma_recepciones − suma_envios."),
    "razon_recibido_enviado": ("Derivadas", "suma_recepciones / (suma_envios + 1)."),
    "razon_fan_in_out": ("Derivadas", "contrapartes_origen / (contrapartes_destino + 1)."),
    "diversidad_origen": ("Derivadas", "contrapartes_origen / n_recepciones: ≈ 1 si cada recepción viene de una cuenta distinta (pitufeo)."),
    "diversidad_destino": ("Derivadas", "contrapartes_destino / n_envios."),
    "duracion_actividad": ("Derivadas", "ultimo_paso − primer_paso, en días."),
}


def leer_json(ruta):
    ruta = RAIZ / ruta if not str(ruta).startswith("/") else ruta
    if not ruta.exists():
        raise ErrorDocumentacion(f"Falta {ruta.relative_to(RAIZ)}: corra primero el pipeline (python src/pipeline.py).")
    return json.loads(ruta.read_text(encoding="utf-8"))


def leer_csv(nombre):
    ruta = RUTA_REPORTES / nombre
    if not ruta.exists():
        raise ErrorDocumentacion(f"Falta reportes/{nombre}: corra primero el pipeline (python src/pipeline.py).")
    return pd.read_csv(ruta)


class Datos:
    """Todo lo que los documentos necesitan, leído de los archivos que produjo el pipeline."""

    def __init__(self):
        self.meta = leer_json(RUTA_MODELOS / "metadatos.json")
        self.etapas = leer_json(RUTA_REPORTES / "etapas_resumen.json")
        self.diag = leer_json(RUTA_REPORTES / "diagnostico_entrenamiento.json")
        self.ejemplo = leer_json(RUTA_REPORTES / "ejemplo_didactico.json")
        self.pesos = leer_json(RUTA_REPORTES / "pesos_y_gradientes.json")
        self.univ = leer_csv("estadistica_univariada.csv")
        self.metr = leer_csv("resumen_metricas.csv")
        self.multi = leer_csv("resumen_multisemilla.csv")
        self.boot = leer_csv("bootstrap_ic.csv")
        self.mcn = leer_csv("mcnemar.csv")
        self.cal = leer_csv("calibracion.csv")
        self.imp = leer_csv("importancia_variables.csv")
        self.log = leer_csv("log_entrenamiento.csv")
        self.desc = leer_csv("etapas_oro_descriptivas.csv")
        self.vif = leer_csv("etapas_oro_vif.csv")
        self.corr = leer_csv("correlacion_variables.csv")
        self.reglas = leer_csv("etapas_plata_reglas.csv")
        self.psi = leer_csv("etapas_oro_psi_escenarios.csv")
        self.reales = bool(self.etapas.get("datos_reales"))
        if set(CATALOGO) != set(self.desc["variable"]):
            raise ErrorDocumentacion("El catálogo de variables de doc_datos.py no coincide con Oro: "
                                     f"{sorted(set(CATALOGO) ^ set(self.desc['variable']))}")

    # ------------------------------------------------------------------ datos de encabezado
    def encabezado(self):
        m, d = self.meta, self.diag
        h = d["hiperparametros"]
        v = {
            "version": m["version"], "entrenado": m["entrenado_utc"], "backend": m["backend"],
            "sha256": m["sha256_modelo"], "sha256_corto": m["sha256_modelo"][:16] + "…",
            "semilla": h["semilla"], "fecha_doc": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "datos_tipo": "oficiales de AMLSim (IBM)" if self.reales else "SINTÉTICOS con el esquema de AMLSim",
            "n_cuentas_esc": miles(self.etapas["bronce"][ESCENARIO_ENTRENAMIENTO]["cuentas"]["filas"]),
            "esc_ent": ESCENARIO_ENTRENAMIENTO,
            "esc_pruebas": ", ".join(e for e in ESCENARIOS if e != ESCENARIO_ENTRENAMIENTO),
            "arq": "-".join(str(x) for x in d["arquitectura"]),
            "n_param": miles(d["n_parametros"]),
            "n_vars": d["n_variables"], "n_vars_oro": self.etapas["oro"]["n_variables"],
            "n_fuga": len(FEATURES_FUGA), "lista_fuga": ", ".join(f"`{c}`" for c in FEATURES_FUGA),
            "umbral_alto": f(m["umbral_alto"], 4), "umbral_medio": f(m["umbral_medio"], 4),
            "factor_prior": f(m["factor_prior"], 4), "prev_ent": pct(m["prevalencia_entrenamiento"], 2),
            "prev_ent_frac": f(m["prevalencia_entrenamiento"], 4), "n_ent": miles(m["n_entrenamiento"]), "n_fraude_ent": miles(m["n_fraude_entrenamiento"]),
            "n_val": miles(d["n_validacion"]), "ventana_ent": m["ventana_dias_entrenamiento"],
            "w0": f(d["pesos_clase"]["0"], 4), "w1": f(d["pesos_clase"]["1"], 4),
        }
        if not self.reales:
            v["aviso_datos"] = (
                "> **Lea esto antes de citar cualquier cifra.** Este documento se generó sobre datos **sintéticos** con el mismo "
                "esquema de AMLSim (`nodes.csv` / `transactions.csv`, 6 000 cuentas por escenario), porque el entorno donde se "
                "construyó el proyecto no pudo descargar el repositorio oficial de IBM. Las cifras de este documento describen "
                "esa corrida y **no son resultados de AMLSim oficial**. Con los datos oficiales, la documentación se "
                "regenera sola: `python src/pipeline.py --origen AMLSim-master.zip --backend numpy`. El **Anexo A** recoge los "
                "resultados de la corrida con datos oficiales que entregó el autor del proyecto.")
        else:
            v["aviso_datos"] = ("> Documento generado con los **datos oficiales de AMLSim**; el manifiesto con las huellas SHA-256 "
                                "de los archivos está en `data/bronce/_manifiesto_bronce.json`.")
        return v

    # ------------------------------------------------------------------ datos: Bronce, Plata, Oro
    def tablas_datos(self):
        e = self.etapas
        filas = []
        for esc in ESCENARIOS:
            b = e["bronce"][esc]
            c, t = b["cuentas"], b["transacciones"]
            filas.append([esc, miles(c["filas"]), miles(c["fraude"]), pct(c["prevalencia"], 2), miles(t["filas"]),
                          t["dias_distintos"], miles(t["autotransferencias"]), miles(t["duplicados_exactos"]),
                          f"{miles(t['montos_menores_umbral'])} ({pct(t['prop_montos_menores_umbral'], 2)})",
                          f(t["monto"]["mediana"], 2)])
        v = {"tabla_bronce": tabla(["Escenario", "Cuentas", "Fraudes", "Prevalencia", "Transacciones", "Días", "Autotransf.",
                                    "Duplicados exactos", "Montos < 100", "Monto mediano"], filas, "lrrrrrrrrr")}

        # perfil de calidad por columna del escenario de entrenamiento
        col = leer_csv("etapas_bronce_columnas.csv")
        col = col[col["escenario"] == ESCENARIO_ENTRENAMIENTO]
        v["tabla_bronce_columnas"] = tabla_df(
            col, ["archivo", "columna", "filas", "nulos", "no_numericos", "unicos", "min", "mediana", "max", "centinela_menos1"],
            ["Archivo", "Columna", "Filas", "Nulos", "No numéricos", "Únicos", "Mín.", "Mediana", "Máx.", "Centinela −1"],
            {"filas": miles, "nulos": miles, "no_numericos": miles, "unicos": miles, "min": lambda x: f(x, 2),
             "mediana": lambda x: f(x, 2), "max": lambda x: f(x, 2), "centinela_menos1": miles})

        # reglas de Plata (escenario de entrenamiento)
        r = self.reglas[self.reglas["escenario"] == ESCENARIO_ENTRENAMIENTO]
        v["tabla_reglas"] = tabla_df(r, ["tabla", "regla", "descripcion", "registros", "pct_de_bronce"],
                                     ["Tabla", "Regla", "Qué detecta", "Registros", "% de Bronce"],
                                     {"registros": miles, "pct_de_bronce": lambda x: pct(x, 2)}, "llllr")
        # embudo de las transacciones por escenario
        filas = []
        for esc in ESCENARIOS:
            s = e["plata"]["escenarios"][esc]["transacciones"]
            filas.append([esc, miles(s["bronce"]), miles(s["T1"] + s["T2"] + s["T3"]), miles(s["T4"]), miles(s["cuarentena"]),
                          miles(s["T5"]), miles(s["plata"]), miles(s["suma_n_registros_origen"]),
                          pct(1 - s["plata"] / s["bronce"], 2)])
        v["tabla_embudo"] = tabla(["Escenario", "Bronce", "T1–T3", "T4 (autotransf.)", "A cuarentena", "T5 (colapsadas)", "Plata",
                                   "Σ n_registros_origen", "Reducción"], filas, "lrrrrrrrr")
        filas = []
        for esc in ESCENARIOS:
            s = e["plata"]["escenarios"][esc]["cuentas"]
            filas.append([esc, miles(s["bronce"]), miles(s["C1"]), miles(s["C2"]), miles(s["C3"]), miles(s["C4"]), miles(s["C5"]),
                          miles(s["plata"]), miles(s["cuarentena"])])
        v["tabla_embudo_cuentas"] = tabla(["Escenario", "Bronce", "C1", "C2", "C3", "C4 (centinela −1)", "C5", "Plata", "Cuarentena"],
                                          filas, "lrrrrrrrr")
        val = e["plata"]["validaciones"]
        v["tabla_validaciones"] = tabla(["Validación o conciliación", "Resultado"],
                                        [[k, "Aprobada" if ok else "FALLÓ"] for k, ok in val.items()], "lc")
        v["validaciones_aprobadas"] = e["plata"]["aprobadas"]
        v["n_validaciones"] = len(val)

        # Oro
        o = e["oro"]
        cat = []
        for _, rr in self.desc.iterrows():
            g, txt = CATALOGO[rr["variable"]]
            cat.append([f"`{rr['variable']}`", g, "Sí" if rr["es_variable_de_fuga"] else "No", txt])
        v["tabla_catalogo"] = tabla(["Variable", "Grupo", "Fuga", "Qué mide"], cat, "llcl")
        filas = [[x["escenario"], miles(x["cuentas"]), miles(x["fraudulentas"]), pct(x["prevalencia"], 2)]
                 for x in o["prevalencia_por_escenario"]]
        v["tabla_prevalencia"] = tabla(["Escenario", "Cuentas", "Fraudulentas", "Prevalencia"], filas, "lrrr")
        d = self.desc.copy()
        v["tabla_descriptivas"] = tabla_df(
            d, ["variable", "media", "desv", "min", "mediana", "p95", "max", "asimetria", "pct_ceros"],
            ["Variable", "Media", "Desv.", "Mín.", "Mediana", "P95", "Máx.", "Asimetría", "% ceros"],
            {"variable": lambda s: f"`{s}`", "media": lambda x: f(x, 2), "desv": lambda x: f(x, 2), "min": lambda x: f(x, 2),
             "mediana": lambda x: f(x, 2), "p95": lambda x: f(x, 2), "max": lambda x: f(x, 2),
             "asimetria": lambda x: f(x, 2), "pct_ceros": lambda x: pct(x, 1)})
        v["n_cuentas_oro"] = miles(o["n_cuentas"])
        v["oro_nulos"] = o["nulos"]
        v["oro_inf"] = o["infinitos"]
        v["oro_constantes"] = ", ".join(f"`{c}`" for c in o["constantes"]) or "ninguna"
        pl_ent = self.etapas["plata"]["escenarios"][ESCENARIO_ENTRENAMIENTO]
        v["n_sin_tx_ent"] = miles(pl_ent["cuentas_sin_transacciones"])
        # correlación y colinealidad
        filas = [[f"`{r.variable_a}`", f"`{r.variable_b}`", f(r.rho_spearman, 3)] for r in self.corr.itertuples()]
        v["tabla_correlaciones"] = tabla(["Variable A", "Variable B", "ρ de Spearman"], filas, "llr")
        v["n_pares_corr"] = len(self.corr)
        v["vif_max"] = f(o["vif_max"], 0)
        v["vif_n10"] = o["vif_mayor_10"]
        v["n_vif"] = len(self.vif)
        v["cond"] = f"{o['numero_de_condicion']:.3g}"
        top = self.vif.head(6)
        v["tabla_vif"] = tabla(["Variable", "VIF"], [[f"`{r.variable}`", f(r.vif, 0)] for r in top.itertuples()], "lr")
        filas = []
        for esc, x in o["psi_max_por_escenario"].items():
            filas.append([esc, f"`{x['variable']}`", f(x["psi"], 3), x["n_mayor_025"], x["n_010_025"]])
        v["tabla_psi"] = tabla(["Escenario de prueba", "Variable con mayor PSI", "PSI", "Variables con PSI > 0,25",
                                "Variables con PSI 0,10–0,25"], filas, "llrrr")
        # estadística univariada (top 12 por |delta|)
        u = self.univ.assign(abs_d=lambda x: x["cliffs_delta"].abs()).sort_values("abs_d", ascending=False).head(12)
        v["tabla_univ"] = tabla_df(
            u, ["variable", "mediana_fraude", "mediana_no_fraude", "cliffs_delta", "magnitud", "p_ajustado_BH", "es_variable_de_fuga"],
            ["Variable", "Mediana fraude", "Mediana no fraude", "δ de Cliff", "Magnitud", "p ajustado (BH)", "Fuga"],
            {"variable": lambda s: f"`{s}`", "mediana_fraude": lambda x: f(x, 3), "mediana_no_fraude": lambda x: f(x, 3),
             "cliffs_delta": lambda x: f(x, 3), "p_ajustado_BH": cient, "es_variable_de_fuga": lambda b: "Sí" if b else "No"},
            "lrrrlrc")
        sin = self.univ[~self.univ["es_variable_de_fuga"]].assign(abs_d=lambda x: x["cliffs_delta"].abs()).sort_values("abs_d", ascending=False)
        v["univ_top_sin_fuga"] = ", ".join(f"`{r.variable}` (δ = {f(r.cliffs_delta, 2)})" for r in sin.head(3).itertuples())
        v["univ_top_fuga"] = ", ".join(f"`{r.variable}` (δ = {f(r.cliffs_delta, 2)})"
                                       for r in self.univ[self.univ["es_variable_de_fuga"]].assign(
                                           abs_d=lambda x: x["cliffs_delta"].abs()).sort_values("abs_d", ascending=False).head(2).itertuples())
        orden = self.univ.assign(abs_d=lambda x: x["cliffs_delta"].abs()).sort_values("abs_d", ascending=False)
        n_fuga_top2 = int(orden.head(2)["es_variable_de_fuga"].sum())
        if n_fuga_top2 == 2:
            v["lectura_univ_fuga"] = (f"Las variables de fuga encabezan el ranking ({v['univ_top_fuga']}): una separación tan limpia con "
                                      "variables tan simples es la huella de un artefacto del simulador y no de un comportamiento que un banco real vería; "
                                      "la sección 8.2 lo comprueba midiendo cuánto cae el desempeño al quitarlas.")
        else:
            v["lectura_univ_fuga"] = (f"Las variables de fuga con mayor efecto son {v['univ_top_fuga']}; en esta corrida no ocupan los dos primeros "
                                      "lugares del ranking, de modo que su peso se juzga mejor con la caída de desempeño al quitarlas (sección 8.2).")
        v["n_univ_sig"] = int((self.univ["p_ajustado_BH"] < 0.05).sum())
        v["n_univ"] = len(self.univ)
        v.update(self.verificar_fuga())
        return v

    def verificar_fuga(self):
        """Mide sobre los datos de Plata y Oro las dos afirmaciones sobre las variables de fuga (nada se afirma de memoria)."""
        from config import RUTA_ORO, RUTA_PLATA
        tx = pd.read_csv(RUTA_PLATA / "transacciones.csv", usecols=["escenario", "cuenta_origen", "n_registros_origen"])
        cu = pd.read_csv(RUTA_PLATA / "cuentas.csv", usecols=["escenario", "cuenta_id", "es_fraude"])
        oro = pd.read_csv(RUTA_ORO / "oro_cuentas.csv", usecols=["escenario", "es_fraude", "n_montos_pequenos"])
        dup = tx[tx["n_registros_origen"] > 1].merge(
            cu.rename(columns={"cuenta_id": "cuenta_origen", "es_fraude": "origen_fraude"}), on=["escenario", "cuenta_origen"], how="left")
        peq = oro[oro["n_montos_pequenos"] > 0]
        return {
            "fuga_n_dup": miles(len(dup)),
            "fuga_dup_origen_fraude": pct(float((dup["origen_fraude"] == 1).mean()) if len(dup) else 0.0, 1),
            "fuga_n_peq": miles(len(peq)),
            "fuga_peq_fraude": pct(float((peq["es_fraude"] == 1).mean()) if len(peq) else 0.0, 1),
        }

    # ------------------------------------------------------------------ entrenamiento
    def tablas_entrenamiento(self):
        d, log = self.diag, self.log
        h = d["hiperparametros"]
        v = {}
        v["tabla_hiper"] = tabla(["Hiperparámetro", "Valor", "Para qué sirve"], [
            ["Tasa de aprendizaje (lr)", f"{h['lr']:g}", "Tamaño del paso de Adam."],
            ["β₁, β₂, ε (Adam)", f"{h['beta1']}, {h['beta2']}, {h['epsilon']:g}", "Memoria del promedio del gradiente, de su cuadrado y estabilidad numérica."],
            ["L2 (λ)", f"{h['l2']:g}", "Penaliza ‖W‖² (no los sesgos)."],
            ["Dropout", f"{h['dropout']:g}", "Fracción de neuronas ocultas apagadas en cada lote (solo al entrenar)."],
            ["Tamaño de lote", h["batch"], "Cuentas por actualización de pesos."],
            ["Épocas máximas", h["epocas_max"], "Tope; en la práctica manda la parada temprana."],
            ["Paciencia", h["paciencia"], "Épocas sin mejorar PR-AUC de validación antes de parar."],
            ["Semilla", h["semilla"], "Inicialización, partición y mezcla de lotes (reproducible)."]], "lrl")
        filas = []
        W = d["resumen_capas"]
        for i, c in enumerate(W):
            filas.append([i + 1, "ReLU" if i < len(W) - 1 else "Sigmoide", f"{c['forma'][0]} → {c['forma'][1]}",
                          f"{c['forma'][0]}×{c['forma'][1]} + {c['forma'][1]}", miles(c["parametros"])])
        filas.append(["Total", "", "", "", miles(d["n_parametros"])])
        v["tabla_arquitectura"] = tabla(["Capa", "Activación", "Forma de W", "Parámetros (W + b)", "Total"], filas, "llllr")

        # instantáneas por época
        mejor, ult = d["mejor_epoca"], d["epocas_entrenadas"]
        eps = sorted({1, 2, 3, 5, 10, 20, 30, 40, 50, 60, mejor, ult} & set(range(1, ult + 1)))
        sel = log[log["epoca"].isin(eps)]
        v["tabla_epocas"] = tabla_df(
            sel, ["epoca", "perdida_entrenamiento", "perdida_validacion", "accuracy_entrenamiento", "accuracy_validacion",
                  "exactitud_balanceada_validacion", "pr_auc_validacion", "norma_gradiente_global"],
            ["Época", "J entrenamiento", "J validación", "Exactitud ent.", "Exactitud val.", "Exactitud balanc. val.",
             "PR-AUC val.", "‖∇J‖ global"],
            {"epoca": lambda x: f"{int(x)}" + (" ★" if int(x) == mejor else ""), "perdida_entrenamiento": lambda x: f(x, 4),
             "perdida_validacion": lambda x: f(x, 4), "accuracy_entrenamiento": lambda x: f(x, 4),
             "accuracy_validacion": lambda x: f(x, 4), "exactitud_balanceada_validacion": lambda x: f(x, 4),
             "pr_auc_validacion": lambda x: f(x, 4), "norma_gradiente_global": lambda x: f(x, 4)})
        r = d["resumen"]
        v.update({
            "n_epocas": ult, "mejor_epoca": mejor, "seg_entrenamiento": f(d["segundos"], 2),
            "j_ent_ini": f(r["J_ent_inicial"], 4), "j_ent_fin": f(r["J_ent_final"], 4),
            "j_val_ini": f(r["J_val_inicial"], 4), "j_val_mejor": f(r["J_val_en_mejor"], 4), "j_val_fin": f(r["J_val_final"], 4),
            "acc_val_mejor": f(r["acc_val_en_mejor"], 4), "accb_val_mejor": f(r["acc_bal_val_en_mejor"], 4),
            "prauc_val_mejor": f(d["pr_auc_validacion_mejor"], 4), "paciencia": h["paciencia"],
            "brecha_J": f(r["J_val_final"] - r["J_ent_final"], 3),
            "txt_sobreajuste": ("prácticamente no hay sobreajuste" if (r["J_val_final"] - r["J_ent_final"]) < 0.01
                                else "hay sobreajuste leve" if (r["J_val_final"] - r["J_ent_final"]) < 0.10
                                else "hay sobreajuste apreciable"),
            "gc_max": f"{d['gradient_check_error_max']:.2e}", "gc_n": len(d["gradient_check_real"]),
            "gc_mediana": f"{float(np.median([x['error_relativo'] for x in d['gradient_check_real']])):.2e}",
            "relu_muertas": ", ".join(pct(x, 1) for x in r["relu_muertas_final"]),
            "relu_muertas_max": pct(max(max(hh) for hh in self.diag["historia"]["fraccion_relu_muertas"]), 1),
            "razon_cap1_cap4": f(r["cociente_capa1_capa_salida_final"], 2),
            "repro_dif": f"{d['reproducibilidad']['diferencia_maxima']:.1e}",
            "repro_ok": "coincide exactamente" if d["reproducibilidad"]["coincide"] else "NO coincide",
        })
        # gradientes por capa: inicio y fin
        hist = d["historia"]
        g0, g1 = hist["norma_gradiente"][0], hist["norma_gradiente"][-1]
        ra = hist["razon_actualizacion"][-1]
        v["razon_ep1"] = ", ".join(f"{x:.1e}" for x in hist["razon_actualizacion"][0])
        capas = d["resumen_capas"]
        filas = [[i + 1, f"{c['forma'][0]}→{c['forma'][1]}", f(g0[i], 4), f(g1[i], 4), f(g1[i] / g0[i], 2), f"{ra[i]:.2e}"]
                 for i, c in enumerate(capas)]
        v["tabla_grad_capas"] = tabla(["Capa", "Forma", "‖dW‖ época 1", f"‖dW‖ época {ult}", "Cociente final/inicial",
                                       "‖ΔW‖/‖W‖ final"], filas, "llrrrr")
        filas = [[c["capa"], f"{c['forma'][0]}×{c['forma'][1]}", miles(c["parametros"]), f(c["W_media"], 4), f(c["W_desv"], 4),
                  f(c["W_min"], 3), f(c["W_max"], 3), f(c["W_norma"], 3), f(c["b_norma"], 3), f(c["dW_norma_lote"], 4),
                  f(c["pesos_casi_cero_pct"], 2) + " %"] for c in capas]
        v["tabla_pesos"] = tabla(["Capa", "Forma", "Parám.", "media W", "desv. W", "mín. W", "máx. W", "‖W‖", "‖b‖",
                                  "‖dW‖ (lote real)", "|W| < 0,01"], filas, "llrrrrrrrrr")
        filas = [[f"`{x['parametro']}`", f"{x['analitico']:.10f}", f"{x['numerico']:.10f}", f"{x['error_relativo']:.2e}"]
                 for x in d["gradient_check_real"]]
        v["tabla_gc"] = tabla(["Parámetro", "Gradiente analítico (retropropagación)", "Gradiente numérico (diferencias centrales)",
                               "Error relativo"], filas, "lrrr")
        v["lote_n"] = self.pesos["lote"]["n"]
        v["lote_fraude"] = self.pesos["lote"]["fraude"]
        v["lote_perdida"] = f(self.pesos["lote"]["perdida"], 4)
        # normalización
        n = d["normalizacion"]
        filas = [[k.replace("_", " "), f"{x['media_abs_max']:.2e}", f(x["desv_min"], 3), f(x["desv_max"], 3), f(x["min"], 2), f(x["max"], 2)]
                 for k, x in n.items() if isinstance(x, dict) and k != "por_variable_entrenamiento"]
        const = n.get("variables_constantes", [])
        v["nota_constantes"] = (
            f"*Las variables que son constantes en el entrenamiento ({', '.join('`' + c + '`' for c in const)}) quedan en 0 tras estandarizar y no se cuentan en la "
            "desviación mínima, porque su desviación es 0 por definición y ocultarían si el resto quedó bien normalizado.*"
            if const else "*En el entrenamiento ninguna variable es constante.*")
        v["tabla_normalizacion"] = tabla(["Conjunto", "máx. |media| por variable", "desv. mínima", "desv. máxima", "mínimo", "máximo"],
                                         filas, "lrrrrr")
        return v

    # ------------------------------------------------------------------ evaluación
    def tablas_evaluacion(self):
        d, m = self.diag, self.metr
        v = {}
        mm = m.copy()
        mm["lift"] = mm["pr_auc"] / mm["prevalencia"]
        nombres_exp = {"con_variables_de_fuga": "con fuga", "sin_variables_de_fuga": "sin fuga (desplegado)"}
        filas = []
        for _, r in mm.iterrows():
            filas.append([nombres_exp[r["experimento"]], r["modelo"].replace("red_densa", "red densa").replace("logistica", "logística"),
                          r["conjunto"].replace("validacion_interna", "validación interna").replace("prueba_", "prueba "),
                          pct(r["prevalencia"], 2), f(r["pr_auc"], 3), f"{r['lift']:.1f}×", f(r["roc_auc"], 3),
                          pct(r["recall_top5%"], 1), pct(r["precision_top5%"], 1)])
        v["tabla_metricas"] = tabla(["Variables", "Modelo", "Conjunto", "Prevalencia", "PR-AUC", "Lift (PR-AUC / prev.)", "ROC-AUC",
                                     "Recall top 5 %", "Precisión top 5 %"], filas, "lllrrrrrr")
        # brecha por fuga
        pv = m.pivot_table(index=["modelo", "conjunto"], columns="experimento", values="pr_auc").reset_index()
        pv["caida"] = pv["con_variables_de_fuga"] - pv["sin_variables_de_fuga"]
        v["tabla_fuga"] = tabla(["Modelo", "Conjunto", "PR-AUC con fuga", "PR-AUC sin fuga", "Caída"],
                                [[r.modelo, r.conjunto, f(r.con_variables_de_fuga), f(r.sin_variables_de_fuga), f(r.caida)]
                                 for r in pv.itertuples()], "llrrr")
        sf = m[(m["experimento"] == "sin_variables_de_fuga") & (m["modelo"] == "red_densa")].set_index("conjunto")
        cf = m[(m["experimento"] == "con_variables_de_fuga") & (m["modelo"] == "red_densa")].set_index("conjunto")
        for c, k in (("validacion_interna", "val"), ("prueba_20K_cycle200", "cyc"), ("prueba_20K_fanin200", "fan")):
            v[f"prauc_sf_{k}"] = f(sf.loc[c, "pr_auc"], 3)
            v[f"prauc_cf_{k}"] = f(cf.loc[c, "pr_auc"], 3)
            v[f"roc_sf_{k}"] = f(sf.loc[c, "roc_auc"], 3)
            v[f"prev_{k}"] = pct(sf.loc[c, "prevalencia"], 2)
            v[f"prev_inv_{k}"] = pct(1 - sf.loc[c, "prevalencia"], 1)
            v[f"lift_sf_{k}"] = f"{sf.loc[c, 'pr_auc'] / sf.loc[c, 'prevalencia']:.1f}"
            v[f"rec5_sf_{k}"] = pct(sf.loc[c, "recall_top5%"], 1)
            v[f"pre5_sf_{k}"] = pct(sf.loc[c, "precision_top5%"], 1)

        # umbral
        mu = d["metricas_en_umbral"]
        filas = []
        for c, x in mu.items():
            filas.append([c, f(x["umbral"], 3), miles(x["alertas"]), pct(x["tasa_alertas"], 2), x["tp"], x["fp"], x["fn"], x["tn"],
                          pct(x["precision"], 1), pct(x["recall"], 1), pct(x["especificidad"], 2), f(x["f1"], 3),
                          f(x["accuracy"], 4), f(x["exactitud_balanceada"], 3)])
        v["tabla_umbral"] = tabla(["Conjunto", "Umbral", "Alertas", "% alertas", "TP", "FP", "FN", "TN", "Precisión", "Recall",
                                   "Especificidad", "F1", "Exactitud", "Exactitud balanc."], filas, "lrrrrrrrrrrrrr")
        for c, k in (("validación interna", "val"), ("prueba 20K_cycle200", "cyc"), ("prueba 20K_fanin200", "fan")):
            x = mu[c]
            v.update({f"u_prec_{k}": pct(x["precision"], 1), f"u_rec_{k}": pct(x["recall"], 1), f"u_alertas_{k}": miles(x["alertas"]),
                      f"u_tasa_{k}": pct(x["tasa_alertas"], 2), f"u_f1_{k}": f(x["f1"], 3), f"u_acc_{k}": pct(x["accuracy"], 2),
                      f"u_accb_{k}": pct(x["exactitud_balanceada"], 1), f"u_esp_{k}": pct(x["especificidad"], 2),
                      f"u_tp_{k}": x["tp"], f"u_fp_{k}": x["fp"], f"u_fn_{k}": x["fn"], f"u_tn_{k}": x["tn"]})
        # barrido de umbral y costo (escenario fan-in de prueba)
        cur = d["curva_umbral"]["prueba 20K_fanin200"]
        pasos = [r for r in cur if round(r["umbral"] * 100) % 10 == 0 and 0.1 <= r["umbral"] <= 0.95 or abs(r["umbral"] - d["umbral_alto"]) < 0.005]
        filas = [[f(r["umbral"], 2), miles(r["tp"] + r["fp"]), r["tp"], r["fp"], r["fn"], pct(r["precision"], 1), pct(r["recall"], 1),
                  f(r["f1"], 3)] for r in pasos]
        v["tabla_barrido"] = tabla(["Umbral", "Alertas", "TP", "FP", "FN", "Precisión", "Recall", "F1"], filas, "rrrrrrrr")
        for ratio in (1, 10, 50):
            mejor = min(cur, key=lambda r: ratio * r["fn"] + r["fp"])
            v[f"costo_umbral_{ratio}"] = f(mejor["umbral"], 2)
            v[f"costo_alertas_{ratio}"] = miles(mejor["tp"] + mejor["fp"])
            v[f"costo_recall_{ratio}"] = pct(mejor["recall"], 1)
            v[f"costo_prec_{ratio}"] = pct(mejor["precision"], 1)
        v["umbral_equilibrio_10"] = pct(1 / 11, 1)
        # red vs logística
        m5 = self.multi
        filas = []
        for r in m5.itertuples():
            filas.append([r.experimento.replace("_variables_de_fuga", "").replace("con", "con fuga").replace("sin", "sin fuga"),
                          r.conjunto, NOMBRE_METRICA.get(r.metrica, r.metrica), f"{f(r.red_media, 4)} ± {f(r.red_sd, 4)}", f"{f(r.log_media, 4)} ± {f(r.log_sd, 4)}",
                          f(r.dif_media_red_menos_log, 4), f"[{f(r.dif_IC95_inf, 4)}; {f(r.dif_IC95_sup, 4)}]", cient(r.p_wilcoxon, 3),
                          f"{int(r.semillas_donde_red_gana)}/{int(r.n_semillas)}"])
        v["tabla_multisemilla"] = tabla(["Variables", "Conjunto", "Métrica", "Red (media ± sd)", "Logística (media ± sd)", "Δ red − log",
                                         "IC 95 % de Δ", "p Wilcoxon", "Semillas donde gana la red"], filas, "lllrrrrrr")
        sf5 = m5[m5["experimento"] == "sin_variables_de_fuga"]
        puntos = []
        n_gana = n_pierde = 0
        for r in sf5.itertuples():
            sig = r.p_wilcoxon < 0.05
            if sig and r.dif_media_red_menos_log > 0:
                n_gana += 1
            elif sig:
                n_pierde += 1
            puntos.append(f"- `{r.conjunto}`, {NOMBRE_METRICA.get(r.metrica, r.metrica)}: Δ = {f(r.dif_media_red_menos_log, 4)} "
                           f"(IC 95 %: {f(r.dif_IC95_inf, 4)} a {f(r.dif_IC95_sup, 4)}; p de Wilcoxon = {cient(r.p_wilcoxon, 3)}; "
                           f"la red gana en {int(r.semillas_donde_red_gana)} de {int(r.n_semillas)} semillas) → "
                           + ("**la red es mejor, con significancia**" if sig and r.dif_media_red_menos_log > 0 else
                              "**la logística es mejor, con significancia**" if sig else "sin diferencia significativa"))
        v["lista_red_vs_log"] = "\n".join(puntos)
        v["n_gana"], v["n_pierde"], v["n_comp"] = n_gana, n_pierde, len(sf5)
        if n_gana and not n_pierde:
            veredicto = (f"La red densa supera a la regresión logística en {n_gana} de las {len(sf5)} comparaciones (sin variables de fuga) "
                         "con significancia estadística, y en ninguna es peor.")
        elif n_gana:
            veredicto = (f"El resultado es mixto: la red gana con significancia en {n_gana} de las {len(sf5)} comparaciones (sin fuga) y "
                         f"pierde con significancia en {n_pierde}. No hay un ganador uniforme.")
        elif n_pierde:
            veredicto = f"La logística es mejor con significancia en {n_pierde} de las {len(sf5)} comparaciones (sin fuga) y la red en ninguna."
        else:
            veredicto = "No hay diferencias estadísticamente significativas entre la red y la logística en las comparaciones sin fuga."
        v["veredicto_red_log"] = veredicto
        difs = sf5[sf5["metrica"] == "pr_auc"]["dif_media_red_menos_log"]
        v["dif_pr_auc_rango"] = f"{f(difs.min(), 3)} a {f(difs.max(), 3)}"
        # bootstrap
        b = self.boot[self.boot["cantidad"].str.contains("diferencia")]
        v["tabla_bootstrap"] = tabla(["Variables", "Conjunto", "Cantidad", "Estimado", "IC 95 % bootstrap", "El IC excluye 0"],
                                     [[r.experimento.replace("_variables_de_fuga", "").replace("con", "con fuga").replace("sin", "sin fuga"),
                                       r.conjunto, r.cantidad, f(r.estimado, 4), f"[{f(r.IC95_inf, 4)}; {f(r.IC95_sup, 4)}]",
                                       "Sí" if r.IC_excluye_cero else "No"] for r in b.itertuples()], "lllrrc")
        v["tabla_mcnemar"] = tabla(["Variables", "Conjunto", "Red acierta, logística falla", "Logística acierta, red falla", "p (McNemar exacto)"],
                                   [[r.experimento.replace("_variables_de_fuga", "").replace("con", "con fuga").replace("sin", "sin fuga"),
                                     r.conjunto, int(r.red_acierta_log_falla), int(r.log_acierta_red_falla), cient(r.p_mcnemar_exacto, 2)]
                                    for r in self.mcn.itertuples()], "llrrr")
        # calibración
        filas = []
        for c, x in d["calibracion"].items():
            filas.append([c, pct(x["prevalencia"], 2), pct(x["crudo"]["prob_media"], 1), f(x["crudo"]["ece"], 3), f(x["crudo"]["brier"], 4),
                          pct(x["ajustado"]["prob_media"], 1), f(x["ajustado"]["ece"], 3), f(x["ajustado"]["brier"], 4)])
        v["tabla_calibracion"] = tabla(["Conjunto", "Prevalencia real", "Prob. media (puntaje crudo)", "ECE crudo", "Brier crudo",
                                        "Prob. media (ajustada)", "ECE ajustado", "Brier ajustado"], filas, "lrrrrrrr")
        c0 = d["calibracion"]["prueba 20K_fanin200"]
        v.update({"ece_crudo_fan": f(c0["crudo"]["ece"], 3), "ece_aj_fan": f(c0["ajustado"]["ece"], 3),
                  "brier_crudo_fan": f(c0["crudo"]["brier"], 3), "brier_aj_fan": f(c0["ajustado"]["brier"], 3),
                  "pm_crudo_fan": pct(c0["crudo"]["prob_media"], 1), "pm_aj_fan": pct(c0["ajustado"]["prob_media"], 1)})
        # importancia por permutación
        v["tabla_importancia"] = tabla(["Variable", "Caída de PR-AUC al barajarla", "Desv."],
                                       [[f"`{r.variable}`", f(r.caida_pr_auc, 4), f(r.desv, 4)] for r in self.imp.head(12).itertuples()], "lrr")
        v["imp_top3"] = ", ".join(f"`{r.variable}` ({f(r.caida_pr_auc, 3)})" for r in self.imp.head(3).itertuples())
        return v

    # ------------------------------------------------------------------ mini-traza 2→2→1
    def verificar_ejemplo(self):
        """Recalcula la traza didáctica con NumPy desde cero y exige que coincida con reportes/ejemplo_didactico.json."""
        e = self.ejemplo
        x, y, lr = np.array(e["x"]), e["y"], e["lr"]
        W1, b1, W2, b2 = np.array(e["W1"]), np.array(e["b1"]), np.array(e["W2"]), np.array(e["b2"])
        z1 = x @ W1 + b1
        a1 = np.maximum(z1, 0)
        z2 = a1 @ W2 + b2
        p = float(sigmoide(z2)[0])
        dz2 = p - y
        dW2 = np.outer(a1, [dz2])
        da1 = np.array([dz2]) @ W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = np.outer(x, dz1)
        nuevos = {"z1": z1, "a1": a1, "z2": z2, "p": p, "dz2": [dz2], "dW2": dW2, "da1": da1, "dz1": dz1, "dW1": dW1,
                  "W1_nuevo": W1 - lr * dW1, "b1_nuevo": b1 - lr * dz1, "W2_nuevo": W2 - lr * dW2, "b2_nuevo": b2 - lr * dz2}
        for k, val in nuevos.items():
            if not np.allclose(np.asarray(e[k], dtype=float).ravel(), np.asarray(val, dtype=float).ravel(), atol=2e-6):
                raise ErrorDocumentacion(f"La mini-traza recalculada no coincide con ejemplo_didactico.json en «{k}».")
        perdida = -np.log(p)
        if abs(perdida - e["perdida"]) > 2e-6:
            raise ErrorDocumentacion("La pérdida de la mini-traza no coincide.")
        return True

    def tablas_ejemplo(self):
        e = self.ejemplo
        self.verificar_ejemplo()
        g = lambda a, d=6: ", ".join(f(float(t), d) for t in np.asarray(a).ravel())
        v = {
            "ej_x": g(e["x"], 1), "ej_y": f(e["y"], 0), "ej_lr": f(e["lr"], 2),
            "ej_W1_00": f(e["W1"][0][0], 1), "ej_W1_01": f(e["W1"][0][1], 1), "ej_W1_10": f(e["W1"][1][0], 1), "ej_W1_11": f(e["W1"][1][1], 1),
            "ej_b1_0": f(e["b1"][0], 1), "ej_b1_1": f(e["b1"][1], 1), "ej_W2_0": f(e["W2"][0][0], 1), "ej_W2_1": f(e["W2"][1][0], 1),
            "ej_b2": f(e["b2"][0], 2),
            "ej_z1_0": f(e["z1"][0], 6), "ej_z1_1": f(e["z1"][1], 6), "ej_a1_0": f(e["a1"][0], 6), "ej_a1_1": f(e["a1"][1], 6),
            "ej_z2": f(e["z2"][0], 6), "ej_p": f(e["p"], 6), "ej_J": f(e["perdida"], 6),
            "ej_dz2": f(e["dz2"][0], 6), "ej_dW2_0": f(e["dW2"][0][0], 6), "ej_dW2_1": f(e["dW2"][1][0], 6), "ej_db2": f(e["db2"][0], 6),
            "ej_da1_0": f(e["da1"][0], 6), "ej_da1_1": f(e["da1"][1], 6), "ej_dz1_0": f(e["dz1"][0], 6), "ej_dz1_1": f(e["dz1"][1], 6),
            "ej_dW1_00": f(e["dW1"][0][0], 6), "ej_dW1_01": f(e["dW1"][0][1], 6), "ej_dW1_10": f(e["dW1"][1][0], 6), "ej_dW1_11": f(e["dW1"][1][1], 6),
            "ej_db1_0": f(e["db1"][0], 6), "ej_db1_1": f(e["db1"][1], 6),
            "ej_W1n_00": f(e["W1_nuevo"][0][0], 6), "ej_W1n_01": f(e["W1_nuevo"][0][1], 6), "ej_W1n_10": f(e["W1_nuevo"][1][0], 6),
            "ej_W1n_11": f(e["W1_nuevo"][1][1], 6), "ej_b1n_0": f(e["b1_nuevo"][0], 6), "ej_b1n_1": f(e["b1_nuevo"][1], 6),
            "ej_W2n_0": f(e["W2_nuevo"][0][0], 6), "ej_W2n_1": f(e["W2_nuevo"][1][0], 6), "ej_b2n": f(e["b2_nuevo"][0], 6),
            "ej_pn": f(e["p_nuevo"], 6), "ej_Jn": f(e["perdida_nueva"], 6),
            "ej_gc0_a": f(e["verificacion_numerica"][0]["analitico"], 8), "ej_gc0_n": f(e["verificacion_numerica"][0]["numerico"], 8),
            "ej_gc1_a": f(e["verificacion_numerica"][1]["analitico"], 8), "ej_gc1_n": f(e["verificacion_numerica"][1]["numerico"], 8),
            "ej_coincide": "sí" if e["coincide_con_RedDensaNumpy"] else "NO",
            "ej_baja_J": f(e["perdida"] - e["perdida_nueva"], 6), "ej_p_pct": f"{100 * e['p']:.1f} %",
        }
        # la «prueba de papel»: cada cuenta se puede rehacer con calculadora
        v["ej_calc_z1_0"] = f"1,0·0,4 + 0,5·0,3 + 0,1 = {f(e['z1'][0], 2)}"
        v["ej_calc_z1_1"] = f"1,0·(−0,2) + 0,5·0,8 + (−0,1) = {f(e['z1'][1], 2)}"
        v["ej_calc_z2"] = f"{f(e['a1'][0], 2)}·0,5 + {f(e['a1'][1], 2)}·(−0,6) + 0,05 = {f(e['z2'][0], 3)}"
        return v

    # ------------------------------------------------------------------ presets reales del simulador
    def presets_vivos(self):
        """Puntúa con el motor real los casos de demostración de la interfaz. Si el motor no carga, lo dice (sin inventar)."""
        try:
            from interfaz import Servicio
            from simulador import puntaje_caso
            s = Servicio()
            if s.motor is None:
                return {"tabla_presets": f"*No se pudieron calcular los casos de demostración: {s.error_motor}.*", "presets_ok": False}
            esc = s.fondo_defecto
            pr = s.presets(esc)["presets"]
            cuentas, tx, _ = s.fondo(esc)
            filas, niveles = [], {}
            for nombre, par in pr.items():
                p = puntaje_caso(s.motor, par, cuentas, tx)
                niv = str(s.motor._nivel(np.array([p]))[0])
                niveles[nombre] = (p, niv)
                filas.append([nombre, par["n_remitentes"], par["tx_por_remitente"], par["n_destinatarios"], par["largo_ciclo"],
                              par["dias_actividad"], f(p, 4), pct(float(s.motor.probabilidad_ajustada(p)), 2), niv])
            v = {"tabla_presets": tabla(["Caso", "Remitentes", "Tx por remitente", "Destinatarios", "Largo de ciclo", "Días de actividad",
                                         "Puntaje de la red", "Prob. ajustada por prevalencia", "Nivel"], filas, "lrrrrrrrl"),
                 "presets_ok": True, "preset_fondo": esc}
            for nombre, (p, niv) in niveles.items():
                v[f"preset_{nombre}_p"], v[f"preset_{nombre}_n"] = f(p, 3), niv
            v["preset_pitufeo_rem"] = pr["pitufeo"]["n_remitentes"]
            v["preset_pitufeo_dias"] = pr["pitufeo"]["dias_actividad"]
            v["preset_triangulacion_ciclo"] = pr["triangulacion"]["largo_ciclo"]
            # cuenta sin transacciones: comportamiento fuera de distribución
            import pandas as pd
            c2 = pd.concat([cuentas, pd.DataFrame({"cuenta_id": [777777777], "saldo_inicial": [2500.0]})], ignore_index=True)
            a, _ = s.motor.puntuar(c2, tx)
            fila = a[a["cuenta_id"] == 777777777].iloc[0]
            v["sin_tx_puntaje"] = f(float(fila["puntaje_riesgo"]), 4)
            v["sin_tx_nivel"] = str(fila["nivel"])
            v["sin_tx_marcada"] = "sí" if bool(fila["sin_transacciones"]) else "no"
            return v
        except Exception as ex:                                  # el documento se genera igual, con la advertencia explícita
            return {"tabla_presets": f"*No se pudieron calcular los casos de demostración ({type(ex).__name__}: {ex}).*", "presets_ok": False,
                    "preset_fondo": "n/d", "preset_pitufeo_rem": "n/d", "preset_pitufeo_dias": "n/d", "preset_triangulacion_ciclo": "n/d", "sin_tx_puntaje": "n/d", "sin_tx_nivel": "n/d", "sin_tx_marcada": "n/d"}

    def registro(self):
        v = {}
        v.update(self.encabezado())
        v.update(self.tablas_datos())
        v.update(self.tablas_entrenamiento())
        v.update(self.tablas_evaluacion())
        v.update(self.tablas_ejemplo())
        v.update(self.presets_vivos())
        return v
