"""Plantilla del Documento 2 (parte B): el código explicado bloque por bloque, con la línea real de cada pieza."""

ANCLAS = {
    # config y utils
    "b_fuga": ("src/config.py", r"^FEATURES_FUGA"),
    "b_esc": ("src/config.py", r"^ESCENARIOS = "),
    "b_semilla": ("src/config.py", r"^SEMILLA"),
    "b_nofeat": ("src/config.py", r"^COLUMNAS_NO_FEATURE"),
    "b_guardar": ("src/utils.py", r"def guardar_tabla"),
    "b_leer": ("src/utils.py", r"def leer_tabla"),
    "b_limpiar_json": ("src/utils.py", r"def limpiar_json"),
    # bronce
    "b_br_sha": ("src/bronce_ingesta.py", r"def sha256_bytes"),
    "b_br_zip": ("src/bronce_ingesta.py", r"def buscar_en_zip"),
    "b_br_dir": ("src/bronce_ingesta.py", r"def buscar_en_directorio"),
    "b_br_loc": ("src/bronce_ingesta.py", r"def localizar"),
    "b_br_desc": ("src/bronce_ingesta.py", r"def descargar_zip_repo"),
    "b_br_inm": ("src/bronce_ingesta.py", r"def escribir_inmutable"),
    "b_br_igual": ("src/bronce_ingesta.py", r"return \"sin_cambios\""),
    "b_br_exit": ("src/bronce_ingesta.py", r"Bronce es inmutable"),
    "b_br_man": ("src/bronce_ingesta.py", r"manifiesto = \{\"fuente\""),
    "b_br_info": ("src/bronce_ingesta.py", r"info\[arch\] = \{\"origen\""),
    # plata
    "b_pl_aislar": ("src/plata_limpieza.py", r"def aislar"),
    "b_pl_cuentas": ("src/plata_limpieza.py", r"def limpiar_cuentas"),
    "b_pl_tx": ("src/plata_limpieza.py", r"def limpiar_transacciones"),
    "b_pl_c4": ("src/plata_limpieza.py", r"n\[\"C4\"\] = "),
    "b_pl_t5": ("src/plata_limpieza.py", r"df = df\.drop_duplicates\(llave"),
    "b_pl_n_reg": ("src/plata_limpieza.py", r"df\[\"n_registros_origen\"\] = df\.groupby"),
    "b_pl_val": ("src/plata_limpieza.py", r"def validar"),
    "b_pl_fk": ("src/plata_limpieza.py", r"d\[f\"\{v\} tx: cuenta_\{lado\}"),
    "b_pl_conc": ("src/plata_limpieza.py", r"d\[f\"R \{esc\}: cuentas Bronce"),
    "b_pl_main": ("src/plata_limpieza.py", r"def main"),
    "b_pl_exit": ("src/plata_limpieza.py", r"sys\.exit\(1\)"),
    "b_pl_texto": ("src/plata_limpieza.py", r"nodes = pd\.read_csv\(carpeta / \"nodes\.csv\", dtype=str\)"),
    # oro
    "b_or_fn": ("src/oro_variables.py", r"def variables_escenario"),
    "b_or_env": ("src/oro_variables.py", r"env = tx\.groupby\(\"cuenta_origen\"\)"),
    "b_or_largo": ("src/oro_variables.py", r"largo = pd\.concat"),
    "b_or_raf": ("src/oro_variables.py", r"tx_dia = tx\.groupby"),
    "b_or_A": ("src/oro_variables.py", r"A = sparse\.csr_matrix"),
    "b_or_c2": ("src/oro_variables.py", r"X\[\"ciclos_2\"\]"),
    "b_or_c3": ("src/oro_variables.py", r"X\[\"ciclos_3\"\]"),
    "b_or_c4": ("src/oro_variables.py", r"X\[\"ciclos_4\"\]"),
    "b_or_div": ("src/oro_variables.py", r"X\[\"diversidad_origen\"\]"),
    "b_or_paso": ("src/oro_variables.py", r"X\[\"primer_paso\"\] = "),
    "b_or_main": ("src/oro_variables.py", r"def main"),
    # red densa
    "r_clase": ("src/red_densa_numpy.py", r"^class RedDensaNumpy"),
    "r_init": ("src/red_densa_numpy.py", r"def __init__"),
    "r_tamanos": ("src/red_densa_numpy.py", r"self\.tamanos = "),
    "r_rng": ("src/red_densa_numpy.py", r"self\.rng = np\.random\.default_rng"),
    "r_inicializar": ("src/red_densa_numpy.py", r"def _inicializar"),
    "r_b0": ("src/red_densa_numpy.py", r"self\.b\.append\(np\.zeros\(fan_out\)\)"),
    "r_adam_estado": ("src/red_densa_numpy.py", r"self\.mW = \[np\.zeros_like"),
    "r_forward": ("src/red_densa_numpy.py", r"def _forward"),
    "r_hidden": ("src/red_densa_numpy.py", r"if l < n_capas - 1:"),
    "r_drop_if": ("src/red_densa_numpy.py", r"if entrenando and self\.dropout > 0:"),
    "r_apply_mask": ("src/red_densa_numpy.py", r"al = al \* m"),
    "r_clip": ("src/red_densa_numpy.py", r"p = np\.clip\(p, 1e-12"),
    "r_perdida": ("src/red_densa_numpy.py", r"def perdida\(self"),
    "r_grad": ("src/red_densa_numpy.py", r"def gradientes"),
    "r_grad_fwd": ("src/red_densa_numpy.py", r"a, z, mascaras = self\._forward\(X, entrenando\)"),
    "r_grad_loop": ("src/red_densa_numpy.py", r"for l in range\(L - 1, -1, -1\):"),
    "r_adam": ("src/red_densa_numpy.py", r"def _adam"),
    "r_t": ("src/red_densa_numpy.py", r"self\.t \+= 1"),
    "r_fit": ("src/red_densa_numpy.py", r"def fit\("),
    "r_perm": ("src/red_densa_numpy.py", r"orden = self\.rng\.permutation\(n\)"),
    "r_batch": ("src/red_densa_numpy.py", r"idx = orden\[i:i \+ self\.batch\]"),
    "r_call_grad": ("src/red_densa_numpy.py", r"dW, db = self\.gradientes\(Xtr\[idx\]"),
    "r_normas": ("src/red_densa_numpy.py", r"normas\.append\(\[_norma\(g\) for g in dW\]\)"),
    "r_antes": ("src/red_densa_numpy.py", r"antes = \[w\.copy\(\) for w in self\.W\]"),
    "r_call_adam": ("src/red_densa_numpy.py", r"self\._adam\(dW, db\)"),
    "r_razon": ("src/red_densa_numpy.py", r"razones\.append"),
    "r_val_fwd": ("src/red_densa_numpy.py", r"a_va, z_va, _ = self\._forward\(Xva, entrenando=False\)"),
    "r_pr": ("src/red_densa_numpy.py", r"pr = average_precision_score\(yva, p_va\)"),
    "r_jent": ("src/red_densa_numpy.py", r"h\[\"perdida_entrenamiento\"\]\.append"),
    "r_muertas": ("src/red_densa_numpy.py", r"h\[\"fraccion_relu_muertas\"\]\.append"),
    "r_mejor": ("src/red_densa_numpy.py", r"es_mejor = pr > mejor"),
    "r_guarda_mejor": ("src/red_densa_numpy.py", r"mejor_pesos = \(\[w\.copy\(\)"),
    "r_paciencia": ("src/red_densa_numpy.py", r"if not es_mejor and sin_mejora >= self\.paciencia:"),
    "r_restaurar": ("src/red_densa_numpy.py", r"self\.W, self\.b = mejor_pesos"),
    "r_traza": ("src/red_densa_numpy.py", r"def traza"),
    "r_predict": ("src/red_densa_numpy.py", r"def predict_proba"),
    "r_guardar": ("src/red_densa_numpy.py", r"def guardar"),
    "r_cargar": ("src/red_densa_numpy.py", r"def cargar"),
    "r_cargar_drop": ("src/red_densa_numpy.py", r"red = cls\(W\[0\]\.shape\[0\]"),
    # modelo
    "m_keras": ("src/modelo_red_densa.py", r"^class RedKeras"),
    "m_sk": ("src/modelo_red_densa.py", r"^class RedSklearn"),
    "m_log": ("src/modelo_red_densa.py", r"^class Logistica"),
    "m_umbral": ("src/modelo_red_densa.py", r"def umbral_f1"),
    "m_metricas": ("src/modelo_red_densa.py", r"def metricas\("),
    "m_perm": ("src/modelo_red_densa.py", r"def importancia_permutacion"),
    "m_exp": ("src/modelo_red_densa.py", r"def correr_experimento"),
    "m_part": ("src/modelo_red_densa.py", r"tr, va = train_test_split"),
    "m_prep": ("src/modelo_red_densa.py", r"prep = Pipeline"),
    "m_xtr": ("src/modelo_red_densa.py", r"Xtr = prep\.fit_transform"),
    "m_pruebas": ("src/modelo_red_densa.py", r"conjuntos\[f\"prueba_\{e\}\"\]"),
    "m_modelos": ("src/modelo_red_densa.py", r"modelos = \{\"logistica\""),
    "m_fit": ("src/modelo_red_densa.py", r"modelo\.fit\(Xtr, ytr, Xva, yva\)"),
    "m_umb_calc": ("src/modelo_red_densa.py", r"umbral = umbral_f1\(yva"),
    "m_meta": ("src/modelo_red_densa.py", r"def guardar_metadatos"),
    "m_medio": ("src/modelo_red_densa.py", r"\"umbral_medio\":"),
    "m_factor": ("src/modelo_red_densa.py", r"\"factor_prior\":"),
    "m_ref": ("src/modelo_red_densa.py", r"\"referencia\":"),
    "m_main": ("src/modelo_red_densa.py", r"^def main"),
    "m_exps": ("src/modelo_red_densa.py", r"experimentos = \{"),
    "m_guardar": ("src/modelo_red_densa.py", r"exp\[\"modelos\"\]\[\"red_densa\"\]\.guardar"),
    # diagnóstico
    "d_ej": ("src/diagnostico_entrenamiento.py", r"def ejemplo_didactico"),
    "d_gc": ("src/diagnostico_entrenamiento.py", r"def gradient_check_real"),
    "d_norm": ("src/diagnostico_entrenamiento.py", r"def verificar_normalizacion"),
    "d_repro": ("src/diagnostico_entrenamiento.py", r"def reproducibilidad"),
    "d_umbral": ("src/diagnostico_entrenamiento.py", r"def metricas_en_umbral"),
    "d_barrido": ("src/diagnostico_entrenamiento.py", r"def barrido_umbral"),
    "d_curvas": ("src/diagnostico_entrenamiento.py", r"def curvas"),
    "d_calib": ("src/diagnostico_entrenamiento.py", r"def calibracion"),
    "d_main": ("src/diagnostico_entrenamiento.py", r"^def main"),
    "d_reentrena": ("src/diagnostico_entrenamiento.py", r"exp = correr_experimento\(\"sin variables de fuga\""),
    "d_log": ("src/diagnostico_entrenamiento.py", r"\.to_csv\(RUTA_REPORTES / \"log_entrenamiento\.csv\""),
    # pruebas estadísticas
    "p_cliff": ("src/pruebas_estadisticas.py", r"def cliffs_delta"),
    "p_bh": ("src/pruebas_estadisticas.py", r"def ajuste_bh"),
    "p_univ": ("src/pruebas_estadisticas.py", r"def analisis_univariado"),
    "p_multi": ("src/pruebas_estadisticas.py", r"def multisemilla"),
    "p_ic": ("src/pruebas_estadisticas.py", r"def ic_t"),
    "p_resumen": ("src/pruebas_estadisticas.py", r"def resumen_multisemilla"),
    "p_boot": ("src/pruebas_estadisticas.py", r"def bootstrap"),
    "p_mc": ("src/pruebas_estadisticas.py", r"def mcnemar"),
    "p_cal": ("src/pruebas_estadisticas.py", r"def calibracion"),
    "p_main": ("src/pruebas_estadisticas.py", r"^def main"),
    # estadísticas de etapas
    "e_desc": ("src/estadisticas_etapas.py", r"def describir"),
    "e_psi": ("src/estadisticas_etapas.py", r"def psi\("),
    "e_perfil": ("src/estadisticas_etapas.py", r"def perfil_columnas"),
    "e_bronce": ("src/estadisticas_etapas.py", r"def estadisticas_bronce"),
    "e_plata": ("src/estadisticas_etapas.py", r"def estadisticas_plata"),
    "e_oro": ("src/estadisticas_etapas.py", r"def estadisticas_oro"),
    "e_main": ("src/estadisticas_etapas.py", r"^def main"),
    # motor
    "mo_clase": ("src/motor_riesgo.py", r"^class MotorRiesgo"),
    "mo_sha": ("src/motor_riesgo.py", r"huella = hashlib\.sha256"),
    "mo_sha_cmp": ("src/motor_riesgo.py", r"if huella != self\.meta\[\"sha256_modelo\"\]:"),
    "mo_cargar": ("src/motor_riesgo.py", r"def _cargar_modelo"),
    "mo_validar": ("src/motor_riesgo.py", r"def _validar"),
    "mo_t1": ("src/motor_riesgo.py", r"# T1"),
    "mo_t5": ("src/motor_riesgo.py", r"# T5"),
    "mo_prior": ("src/motor_riesgo.py", r"def probabilidad_ajustada"),
    "mo_calc": ("src/motor_riesgo.py", r"def _calcular"),
    "mo_oro": ("src/motor_riesgo.py", r"oro = variables_escenario\(base, t\)"),
    "mo_x": ("src/motor_riesgo.py", r"X = self\.prep\.transform\(oro\[self\.columnas\]\)"),
    "mo_p": ("src/motor_riesgo.py", r"p = self\.modelo\.predict_proba\(X\)"),
    "mo_nivel": ("src/motor_riesgo.py", r"def _nivel"),
    "mo_puntuar": ("src/motor_riesgo.py", r"def puntuar"),
    "mo_sin_tx": ("src/motor_riesgo.py", r"out\[\"sin_transacciones\"\]"),
    "mo_vent": ("src/motor_riesgo.py", r"advertencia_ventana"),
    "mo_auditar": ("src/motor_riesgo.py", r"def auditar"),
    "mo_traza": ("src/motor_riesgo.py", r"traza = self\.modelo\.traza\(X\[i\]\)"),
    "mo_contrib": ("src/motor_riesgo.py", r"contrib = \["),
    "mo_psi": ("src/motor_riesgo.py", r"def _psi"),
    "mo_deriva": ("src/motor_riesgo.py", r"def _deriva"),
    "mo_caidas": ("src/motor_riesgo.py", r"def _caidas"),
    "mo_razones": ("src/motor_riesgo.py", r"def _razones"),
    # simulador
    "s_param": ("src/simulador.py", r"^PARAMETROS = "),
    "s_fondo": ("src/simulador.py", r"def cargar_fondo"),
    "s_valid": ("src/simulador.py", r"def validar_parametros"),
    "s_clip": ("src/simulador.py", r"v = min\(max\(v, lo\), hi\)"),
    "s_caso": ("src/simulador.py", r"def construir_caso"),
    "s_rec": ("src/simulador.py", r"for _ in range\(p\[\"n_remitentes\"\]\):"),
    "s_env": ("src/simulador.py", r"for _ in range\(p\[\"n_destinatarios\"\]\):"),
    "s_ciclo": ("src/simulador.py", r"if k >= 2:"),
    "s_puntaje": ("src/simulador.py", r"def puntaje_caso"),
    "s_presets": ("src/simulador.py", r"def presets_desde_oro"),
    "s_estruct": ("src/simulador.py", r"def _estructuracion_hasta_alto"),
    # interfaz y API
    "i_serv": ("src/interfaz.py", r"^class Servicio"),
    "i_estado": ("src/interfaz.py", r"def estado"),
    "i_simular": ("src/interfaz.py", r"def simular"),
    "i_puntuar": ("src/interfaz.py", r"def puntuar"),
    "i_lista": ("src/interfaz.py", r"def _archivo_permitido"),
    "i_csp": ("src/interfaz.py", r"Content-Security-Policy"),
    "i_get": ("src/interfaz.py", r"def do_GET"),
    "i_post": ("src/interfaz.py", r"def do_POST"),
    "i_max": ("src/interfaz.py", r"^MAX_BYTES"),
    "i_host": ("src/interfaz.py", r"ap\.add_argument\(\"--host\", default=\"127\.0\.0\.1\"\)"),
    "i_bloqueo": ("src/interfaz.py", r"self\.bloqueo = threading\.Lock\(\)"),
    "l_lote": ("src/puntuar_lote.py", r"def main"),
    "a_api": ("src/api.py", r"^class Solicitud"),
    "a_key": ("src/api.py", r"def autorizar"),
    "a_puntuar": ("src/api.py", r"def puntuar"),
    "pi_main": ("src/pipeline.py", r"def main"),
    "pi_correr": ("src/pipeline.py", r"def correr"),
}

BLOQUES = {
    "bloque_aislar": ("src/plata_limpieza.py", r"def aislar", r"return df\[~mascara\]"),
    "bloque_ciclos": ("src/oro_variables.py", r"pos = pd\.Series", r"X\[\"ciclos_4\"\]"),
    "bloque_fit_lote": ("src/red_densa_numpy.py", r"for epoca in range\(self\.epocas\):", r"self\._adam\(dW, db\)"),
    "bloque_parada": ("src/red_densa_numpy.py", r"es_mejor = pr > mejor", r"self\.W, self\.b = mejor_pesos"),
    "bloque_experimento": ("src/modelo_red_densa.py", r"tr, va = train_test_split", r"conjuntos\[f\"prueba_\{e\}\"\]"),
    "bloque_validar_motor": ("src/motor_riesgo.py", r"t = t\.dropna", r"t = t\[t\[\"cuenta_origen\"\] != t\[\"cuenta_destino\"\]\]"),
    "bloque_calcular": ("src/motor_riesgo.py", r"def _calcular", r"return c, t, informe, oro, X, p"),
    "bloque_caso": ("src/simulador.py", r"for _ in range\(p\[\"n_remitentes\"\]\):", r"filas\.append\(\(nodos\[j\]"),
    "bloque_lista_blanca": ("src/interfaz.py", r"def _archivo_permitido", r"return f if f\.suffix in sufijos"),
}

PLANTILLA = r"""
---

## 5. El código, bloque por bloque

Cada subsección sigue el mismo guion: **qué hace**, **cómo está construido** (con la línea exacta), **decisiones de diseño**, **cómo se prueba** y **la pregunta que puede hacer el profesor**.
Las referencias `archivo:línea` se calcularon sobre el código real al generar este documento.

### 5.1 `config.py` y `utils.py`: lo compartido

**Qué hace.** `config.py` centraliza rutas, escenarios (<<L:b_esc>>), la semilla única (<<L:b_semilla>>), las columnas que **nunca** entran al modelo (<<L:b_nofeat>>) y las **variables de fuga** (<<L:b_fuga>>).
`utils.py` guarda/lee tablas en Parquet con copia CSV (<<L:b_guardar>>, <<L:b_leer>>) y limpia valores no JSON (<<L:b_limpiar_json>>). `signed_log` está en <<L:slog>>.

**Decisión de diseño.** Una sola semilla (`SEMILLA = <<V:semilla>>`) gobierna partición, inicialización y mezcla de lotes: es lo que hace reproducible todo el pipeline.

### 5.2 `bronce_ingesta.py`: copia inmutable con linaje

**Qué hace.** Localiza `nodes.csv` y `transactions.csv` de cada escenario dentro del ZIP o la carpeta de AMLSim **por el nombre del escenario** (<<L:b_br_zip>>, <<L:b_br_dir>>, <<L:b_br_loc>>), así funciona aunque IBM reorganice `sample/`.
Si no se da `--origen`, intenta descargar el repositorio (<<L:b_br_desc>>); si falla, explica cómo hacerlo a mano.

**Cómo está construido.**

- <<L:b_br_sha>>: huella SHA-256 de los bytes. Es la «cédula» de cada archivo.
- <<L:b_br_inm>>: **escritura inmutable.** Si el destino existe con la misma huella, no hace nada (<<L:b_br_igual>>); si existe con otra huella, **se detiene** (<<L:b_br_exit>>) salvo que se use `--forzar`. Bronce nunca se edita.
- <<L:b_br_man>>: el manifiesto (`_manifiesto_bronce.json`) guarda origen, fecha, bytes, filas y SHA-256 de cada archivo (<<L:b_br_info>>). Es el **linaje**: permite demostrar que Plata partió de estos bytes.

**Decisión.** Copiar byte a byte (sin pasar por pandas) garantiza que Bronce no cambia tipos ni formato. El tipado es responsabilidad de Plata.

**Pregunta probable:** *«¿Por qué guardar una copia si ya tiene el ZIP?»* — Porque el manifiesto con SHA-256 prueba que los datos usados son los de la fuente, y porque Bronce deja una capa estable aunque la fuente cambie.

### 5.3 `plata_limpieza.py`: reglas, cuarentena y contrato de datos

**Qué hace.** Lee Bronce **como texto** (<<L:b_pl_texto>>: el tipado es de Plata), aplica reglas y publica tablas limpias + cuarentena + reporte de calidad.

**Cómo está construido.**

<<C:bloque_aislar>>

`aislar` es el corazón: dada una máscara, **cuenta** los registros (para el reporte), **los guarda en cuarentena con la regla y el motivo** y devuelve el resto. Nada se borra en silencio.

- Cuentas (<<L:b_pl_cuentas>>): C1 nulos/no numéricos, C2 dominio, C3 llave repetida → **cuarentena**; C4 el centinela −1 de `fraudStep` se convierte en nulo real (<<L:b_pl_c4>>); C5 una cuenta no fraudulenta con paso de fraude se corrige.
- Transacciones (<<L:b_pl_tx>>): T1–T4 a cuarentena; **T5** colapsa duplicados exactos (<<L:b_pl_t5>>) pero **conserva el conteo** en `n_registros_origen` (<<L:b_pl_n_reg>>), de modo que `Σ n_registros_origen = Bronce − cuarentena` (conciliación R, <<L:b_pl_conc>>).
- <<L:b_pl_val>>: **contrato de datos**, <<V:n_validaciones>> verificaciones; incluye integridad referencial por escenario (<<L:b_pl_fk>>).
- Si alguna validación falla, el proceso **termina con error** y no publica Plata (<<L:b_pl_exit>>).

**Decisión.** T5 no borra: colapsa y cuenta. En estos datos el <<V:fuga_dup_origen_fraude>> de las transacciones duplicadas sale de una cuenta fraudulenta, así que el conteo se conserva, pero como variable de fuga (`n_duplicados_colapsados`), para medir su efecto.

**Cómo se prueba.** `tests/prueba_reglas_plata.py` **siembra errores a propósito** y comprueba que cada regla aísla exactamente lo esperado (el dataset oficial viene casi limpio, así que varias reglas no tienen casos reales: la prueba demuestra que funcionan).

**Pregunta probable:** *«Su Plata casi no rechazó nada: ¿cómo sé que las reglas funcionan?»* — Por la prueba que las dispara con datos sucios sembrados, y porque el embudo y las 22 validaciones cuadran fila a fila.

### 5.4 `oro_variables.py`: las variables de cada cuenta

**Qué hace.** <<L:b_or_fn>> convierte las transacciones de un escenario en una fila por cuenta con <<V:n_vars_oro>> variables. Agrega **por cuenta y por escenario** (los `cuenta_id` se repiten entre escenarios: son simulaciones distintas).

**Cómo está construido (cinco bloques):**

1. **Envíos y recepciones** (<<L:b_or_env>>): conteo, suma, media, máximo, mínimo y **contrapartes distintas** (`nunique`) = fan-out / fan-in.
2. **Vista larga** (<<L:b_or_largo>>): cada transacción cuenta para sus dos cuentas; de ahí `n_tx`, días activos, primer y último paso.
3. **Ráfagas normalizadas** (<<L:b_or_raf>>): para cada cuenta y día, qué fracción del total de transacciones del día representa. La actividad global de la red no es estacionaria, así que una cuenta con 5 transacciones en un día quieto no es igual a 5 en un día pico.
4. **Grafo con álgebra lineal:**

<<C:bloque_ciclos>>

   Con la adyacencia binaria $A$ (<<L:b_or_A>>), $(A^2)_{ij}$ cuenta los caminos de 2 saltos de $i$ a $j$. Multiplicar elemento a elemento por $A^{\top}$ (el arco $j\to i$ que cierra el camino) y sumar por filas da, para cada cuenta $i$,
   el número de ciclos que pasan por ella: **ciclos_2** (<<L:b_or_c2>>), **ciclos_3** (<<L:b_or_c3>>) y **ciclos_4** (<<L:b_or_c4>>). *Matiz honesto:* como no hay autotransferencias (la regla T4 las saca), `ciclos_3` cuenta ciclos de 3 cuentas reales;
   `ciclos_4` cuenta caminos cerrados de 4 saltos y puede incluir recorridos degenerados (ida y vuelta repetida), así que es un **indicador de ciclicidad**, no un conteo exacto de ciclos simples.
5. **Derivadas** (<<L:b_or_div>> y siguientes): razones y diversidad. `diversidad_origen` = contrapartes de origen / recepciones ≈ 1 cuando cada recepción viene de una cuenta distinta (pitufeo). Primer/último paso se dividen por el máximo de la ventana (<<L:b_or_paso>>).

**Decisión crítica.** Ninguna variable usa `paso_fraude` ni la etiqueta de otras cuentas: eso sería **fuga de información**. Las variables que delatan artefactos del simulador se separan en `FEATURES_FUGA`.

**Pregunta probable:** *«¿Por qué esas variables y no las transacciones crudas?»* — Porque la etiqueta es de **cuenta** y el patrón (muchas contrapartes, ciclos) solo existe al agregar; una transacción aislada no es sospechosa por sí sola.

### 5.5 `red_densa_numpy.py`: la red, línea por línea

Este es el archivo central. Contiene la clase <<L:r_clase>> y no usa ninguna librería de redes neuronales: solo NumPy (y scikit-learn únicamente para calcular la PR-AUC de validación).

#### 5.5.1 Construcción e inicialización

- <<K:r_tamanos>> — la arquitectura como lista: `[n_entradas, 64, 32, 16, 1]`.
- <<K:r_rng>> — **un solo generador** aleatorio con semilla: inicialización, máscaras de dropout y mezcla de lotes salen de él. Por eso el entrenamiento es reproducible.
- <<K:ini_w>> — inicialización **He**: $W\sim\mathcal N(0,2/n_{\text{in}})$ (sección 3.7).
- <<K:r_b0>> — sesgos en 0.
- <<K:r_adam_estado>> — estado de Adam: $m$ y $v$ de cada peso y sesgo, en 0 (los de sesgos en la línea siguiente).

#### 5.5.2 Paso hacia adelante

- <<K:fwd_z>> — preactivación $z^{[l]}=a^{[l-1]}W^{[l]}+b^{[l]}$ (multiplicación de matrices).
- <<K:r_hidden>> — capa oculta.
- <<K:fwd_relu>> — ReLU.
- <<K:r_drop_if>> — el dropout solo existe al entrenar.
- <<K:fwd_mask>> — máscara de Bernoulli escalada por $1/(1-q)$ (dropout **invertido**).
- <<K:r_apply_mask>> — se aplica a la activación.
- <<K:fwd_sig>> — la última capa usa la sigmoide, no ReLU.

Se devuelven **todas** las $a$, $z$ y máscaras porque la retropropagación las necesita.

#### 5.5.3 Pérdida

- <<K:r_clip>> — recorta $p$ para evitar $\ln 0$.
- <<K:los_bce>> — entropía cruzada por cuenta.
- <<K:los_l2>> — $\lambda\sum\|W\|^2$ (solo pesos).
- <<K:los_J>> — media ponderada + regularización: la $J$ de la sección 3.4.
- <<K:r_perdida>> — versión que primero hace el forward (se usa en el *gradient checking*).

#### 5.5.4 Retropropagación

- <<K:r_grad_fwd>> — primero un forward **con dropout** (si `entrenando=True`) para guardar $a$, $z$ y máscaras.
- <<K:bp_dz>> — **$\delta^{[L]}=(w/m)(p-y)$**: la derivada simplificada de la sección 3.5.
- <<K:r_grad_loop>> — de la última capa a la primera.
- <<K:bp_dW>> — $dW=a^{\top}\delta+2\lambda W$.
- <<K:bp_db>> — $db=\sum\delta$.
- <<K:bp_da>> — propagar el error: $\delta\,W^{\top}$.
- <<K:bp_mask>> — el dropout también filtra el gradiente.
- <<K:bp_relu>> — derivada de la ReLU: pasa solo donde $z>0$.

#### 5.5.5 Adam

- <<K:r_t>> — contador de pasos $t$ (para la corrección de sesgo).
- <<K:ad_m>>, <<K:ad_v>> — promedios móviles de $g$ y $g^2$.
- <<K:ad_mh>>, <<K:ad_vh>> — corrección de sesgo.
- <<K:ad_p>> — actualización del parámetro: $\theta\leftarrow\theta-\eta\,\hat m/(\sqrt{\hat v}+\varepsilon)$.

#### 5.5.6 El bucle de entrenamiento (`fit`)

- <<K:pesos_clase>> — pesos «balanced» $n/(2n_c)$.
- <<K:r_perm>> — **orden aleatorio** de las cuentas en cada época.
- <<K:r_batch>> — el siguiente mini-lote de 256 cuentas.
- <<K:r_call_grad>> — retropropagación **sobre ese lote**.
- <<K:r_normas>> — se registra la norma del gradiente de cada capa (evidencia de gradientes sanos).
- <<K:r_antes>> y <<K:r_razon>> — se guardan los pesos antes y se mide $\|\Delta W\|/\|W\|$ (tamaño relativo del paso).
- <<K:r_call_adam>> — **corrección de los pesos**.

<<C:bloque_fit_lote>>

Al terminar cada época:

- <<K:r_val_fwd>> — se evalúa la validación **sin dropout**.
- <<K:r_pr>> — PR-AUC de validación: el criterio de parada.
- <<K:r_jent>> — pérdida de entrenamiento de la época (también sin dropout, para que sea comparable con la de validación).
- <<K:r_muertas>> — fracción de neuronas ReLU que no se activan con ningún ejemplo de validación.

<<C:bloque_parada>>

- <<K:r_mejor>> — ¿mejoró la PR-AUC?
- <<K:r_guarda_mejor>> — si mejoró, **copia** los pesos (no una referencia).
- <<K:r_paciencia>> — tras `paciencia` épocas sin mejora, parar.
- <<K:r_restaurar>> — **restaurar los mejores pesos**: el modelo guardado es el de la época <<V:mejor_epoca>>, no el de la última.

**Observación importante:** el detalle de diagnóstico (`detalle=True`) solo **mira**; no consume números aleatorios. La trayectoria es idéntica con o sin él. Está documentado en `fit` y lo comprueba el diagnóstico de reproducibilidad.

#### 5.5.7 Inspección, guardado y carga

- <<K:r_traza>> — calcula $z$ y $a$ de cada capa para **una** cuenta (lo usa la auditoría interna de la interfaz).
- <<K:r_predict>> — probabilidades sin dropout.
- <<L:r_guardar>> y <<L:r_cargar>> — se guardan solo $W$ y $b$ en `.npz`; <<K:r_cargar_drop>> recrea la red con dropout 0 lista para predecir. El motor verifica el SHA-256 de este archivo antes de cargarlo.

**Cómo se prueba.** `tests/prueba_retropropagacion.py`: *gradient checking* de todos los parámetros, que la pérdida baje, que la red aprenda XOR y que la misma semilla dé el mismo resultado.

**Preguntas probables:** *«¿Por qué `dz = (p − y) · w / m` y no solo `p − y`?»* — Por el promedio sobre el lote ($1/m$) y el peso de clase $w_i$; la derivación está en la sección 3.5. *«¿Por qué copia los pesos en vez de guardar la referencia?»* — Porque `W` se modifica en el sitio (`-=`);
sin copia, «el mejor» sería siempre el último.

### 5.6 `modelo_red_densa.py`: el experimento completo

**Qué hace.** Orquesta: partición, normalización, entrenar **red densa y logística**, calcular métricas en validación y en escenarios de prueba, guardar el modelo y sus metadatos, y dibujar curvas.

**Cómo está construido.**

<<C:bloque_experimento>>

- <<K:m_part>> — validación estratificada del 20 % **dentro** del escenario de entrenamiento; los otros dos escenarios son prueba pura.
- <<K:m_prep>> y <<K:m_xtr>> — `signed_log` + `StandardScaler`, **ajustado solo con entrenamiento**.
- <<K:m_pruebas>> — los escenarios de prueba solo se **transforman**.
- <<K:m_modelos>> — la logística y la red se entrenan con los mismos datos y se evalúan con las mismas métricas (<<L:m_metricas>>).
- <<K:m_umb_calc>> — **el umbral se elige en validación** (máximo F1, <<L:m_umbral>>), no en prueba: si se eligiera en prueba, la evaluación sería optimista.
- <<L:m_keras>> y <<L:m_sk>> — los otros backends (Keras añade *BatchNormalization*; scikit-learn sobremuestrea porque su MLP no admite pesos de clase).
- <<L:m_perm>> — importancia por permutación.
- <<L:m_meta>> — ficha del modelo: versión, SHA-256, columnas, umbral ALTO (<<L:m_umb_calc>>), umbral MEDIO = percentil 80 de validación (<<L:m_medio>>), **factor de prevalencia** (<<L:m_factor>>) y distribuciones de referencia para el PSI (<<L:m_ref>>).
- <<L:m_exps>> — el mismo experimento **con y sin** variables de fuga; solo el segundo se guarda como modelo desplegado (<<L:m_guardar>>).

**Decisión.** El umbral ALTO sale del F1 en validación; el MEDIO es un percentil porque su propósito es operativo (capacidad de revisión), no estadístico.

**Pregunta probable:** *«¿No hay fuga entre validación y entrenamiento?»* — El escalador se ajusta solo con entrenamiento, la validación solo se transforma, y las pruebas son **otras simulaciones**, no cuentas del mismo escenario.

### 5.7 `diagnostico_entrenamiento.py`: la evidencia del entrenamiento

**Qué hace.** Reentrena el modelo desplegado con la **misma semilla y partición** (<<L:d_reentrena>>) y documenta todo lo que un profesor querría ver: log por época (<<L:d_log>>), normalización (<<L:d_norm>>),
reproducibilidad frente al `.npz` guardado (<<L:d_repro>>), *gradient checking* con datos reales (<<L:d_gc>>), métricas por umbral (<<L:d_umbral>>), barrido de umbral (<<L:d_barrido>>), curvas ROC/PR (<<L:d_curvas>>),
calibración (<<L:d_calib>>) y la mini-traza 2→2→1 (<<L:d_ej>>).

**Decisión.** Si el reentrenamiento no reproduce los pesos guardados, lo dice (no lo oculta). Aplica solo al backend NumPy, el único con retropropagación visible.

### 5.8 `pruebas_estadisticas.py`: ¿es real la diferencia?

| Función | Qué hace |
|:---|:---|
| <<L:p_univ>> | Mann–Whitney, KS, δ de Cliff (<<L:p_cliff>>) y Benjamini–Hochberg (<<L:p_bh>>) por variable. |
| <<L:p_multi>> | Entrena red y logística con 10 semillas (con y sin fuga). |
| <<L:p_resumen>> | Media, desviación, IC 95 % t de Student (<<L:p_ic>>) y Wilcoxon por pares. |
| <<L:p_boot>> | Bootstrap por cuentas (1 000) de PR-AUC y recall@top 5 % y de su diferencia. |
| <<L:p_mc>> | McNemar exacto sobre los aciertos de cada modelo **en su propio umbral** (el que maximiza F1 en validación). |
| <<L:p_cal>> | Brier, ECE y tabla de confiabilidad. |

**Cuidado.** Las cuentas forman una red: McNemar (y cualquier prueba que suponga independencia) es **optimista**. Está dicho en el informe y en la interfaz.

### 5.9 `estadisticas_etapas.py`: estadísticas de Bronce, Plata y Oro

<<L:e_bronce>> perfila cada columna cruda (nulos, no numéricos, únicos, rangos, centinela −1, autotransferencias, duplicados, montos < 100); <<L:e_plata>> mide el embudo y cuánto aísla cada regla;
<<L:e_oro>> calcula descriptivas, asimetría, correlación de Spearman, VIF, PSI entre escenarios y prevalencias. Auxiliares: <<L:e_desc>> (descriptivas), <<L:e_psi>> (PSI) y <<L:e_perfil>> (perfil de una columna).
Deja `etapas_resumen.json`, varios CSV y las figuras `etapa_*.png`; la interfaz y esta documentación leen ese JSON. `tests/prueba_etapas.py` concilia esos números con los archivos reales.

### 5.10 `motor_riesgo.py`: el motor que se integra

**Qué hace.** Es la pieza que usa el negocio: recibe cuentas y transacciones **sin etiqueta** y devuelve puntaje, nivel y razones. Clase <<L:mo_clase>>.

**Cómo está construido.**

- **Integridad** (<<L:mo_sha>>, <<L:mo_sha_cmp>>): calcula el SHA-256 del archivo de pesos y se niega a cargarlo si no coincide con `metadatos.json`.
- **Calidad de entrada** (<<L:mo_validar>>): mismas reglas de Plata (T1–T5) aplicadas a datos nuevos; lo inválido **no se puntúa y queda en el informe**.

<<C:bloque_validar_motor>>

- **Cadena de puntuación** (<<L:mo_calc>>):

<<C:bloque_calcular>>

  Reutiliza **la misma** función de Oro que el entrenamiento (<<L:mo_oro>>), el mismo escalador (<<L:mo_x>>) y la red (<<L:mo_p>>): así se evita el **sesgo entrenamiento/producción** (que las variables se calculen distinto).
- **Niveles** (<<L:mo_nivel>>): ALTO si $p\ge$ umbral alto, MEDIO si $p\ge$ umbral medio, BAJO en otro caso.
- **Probabilidad ajustada** (<<L:mo_prior>>): corrección de prevalencia (sección 3.10).
- **`puntuar`** (<<L:mo_puntuar>>): ordena por puntaje, agrega ranking, razones (<<L:mo_razones>>) y el reporte de deriva (<<L:mo_deriva>>, con PSI <<L:mo_psi>>). Marca las cuentas **sin transacciones** (<<L:mo_sin_tx>>) y advierte si la ventana difiere de la de entrenamiento (<<L:mo_vent>>).
- **`auditar`** (<<L:mo_auditar>>): para UNA cuenta devuelve cada variable en tres versiones (cruda, log, estandarizada), la traza de cada capa (<<L:mo_traza>>), las contribuciones de la neurona de salida (<<L:mo_contrib>>) y la explicación por oclusión (<<L:mo_caidas>>).

**Pregunta probable:** *«¿Qué garantiza que lo que se evalúa en producción es lo mismo que se entrenó?»* — Mismo código de variables (`variables_escenario`), mismo escalador guardado, mismo archivo de pesos verificado por SHA-256, y una prueba de integración que compara los puntajes del motor con los del pipeline.

### 5.11 `simulador.py`: de parámetros a transacciones reales

**Qué hace.** La red no ve «una transacción»: ve el comportamiento de una cuenta. El simulador convierte parámetros legibles (cuántos remitentes, cuánto, en cuántos días, largo del ciclo) en **transacciones explícitas**, las inyecta en un escenario real de AMLSim sin etiquetas (<<L:s_fondo>>) y deja que el **motor completo** haga el cálculo.

<<C:bloque_caso>>

- <<L:s_param>> define los 11 parámetros con sus límites; <<L:s_valid>> los recorta a su rango (<<L:s_clip>>): una entrada fuera de rango se **corrige y se avisa**, no falla.
- <<L:s_caso>>: las recepciones son `n_remitentes × tx_por_remitente`, los envíos `n_destinatarios × tx_por_destinatario`, y el ciclo de largo $k$ añade $k$ transferencias. Se pueden contar a mano (y la prueba lo verifica).
- <<L:s_presets>>: **los casos de demostración se calculan con los datos y se verifican con el motor** (no están escritos a mano). «Sospechoso» se escala hasta que el motor lo puntúa ALTO (<<L:s_estruct>>); «normal» se toma de una cuenta real de bajo puntaje.
  «Pitufeo» y «triangulación» son tipologías de libro de texto **sin ajustar**, y por eso pueden no llegar a ALTO (ver sección 9).

### 5.12 `interfaz.py` y `src/web/`: la interfaz

**Qué hace.** Servidor local de la biblioteca estándar (sin instalar nada) que sirve la interfaz de ocho pestañas y una API JSON. Clase <<L:i_serv>>.

| Ruta | Método | Qué devuelve |
|:---|:---|:---|
| `/` | GET | `index.html` |
| `/api/estado` | GET | Estado del motor, metadatos del modelo, parámetros del simulador, documentos (<<L:i_estado>>) |
| `/api/reportes` | GET | Todos los CSV/JSON de `reportes/` que usan las pestañas |
| `/api/presets` | GET | Casos de demostración verificados con el motor |
| `/api/pesos` | GET | Pesos y gradientes de un lote real (para los mapas de calor) |
| `/api/simular` | POST | Cuenta simulada → puntaje + auditoría completa (<<L:i_simular>>) |
| `/api/puntuar` | POST | Lote de cuentas (escenario de prueba o CSV subidos) (<<L:i_puntuar>>) |
| `/figuras/…`, `/reportes/…`, `/docs/…`, `/*.js`, `/*.css` | GET | Archivos de una **lista blanca** |

**Seguridad (decisiones de diseño).**

- Escucha solo en `127.0.0.1` por defecto (<<L:i_host>>).
- **Lista blanca de archivos** (<<L:i_lista>>): solo carpetas y extensiones permitidas, sin subcarpetas ni `..`; `tests/prueba_interfaz.py` intenta salir de las carpetas y exige 404.
- Cabeceras `Content-Security-Policy: script-src 'self'` (<<L:i_csp>>) y `nosniff`: la página **no tiene JavaScript en línea**.
- Límite de tamaño por solicitud (<<L:i_max>>) y un candado que serializa el uso del motor (<<L:i_bloqueo>>).
- No guarda cuentas ni montos; el registro del servidor solo imprime método y ruta.

**Front-end (`src/web/`).** `graficos.js` es una librería propia de gráficos SVG/canvas (líneas, histogramas, barras, mapas de calor, tablas ordenables) con soporte de tema claro/oscuro; `app.js` contiene el núcleo, el **simulador** y el **lote**;
`paneles.js` las pestañas de etapas, desempeño, umbral y costo, entrenamiento y documentos; `laboratorio.js` una red pequeña que aprende XOR en el navegador, con la **misma mecánica** de este proyecto. Las pruebas comprueban
que los JS pasan `node --check` y que el laboratorio hace *gradient checking* bajo `node`.

**Por qué no Streamlit/Plotly.** No estaban disponibles en el entorno donde se construyó el proyecto. En lugar de entregar código que no se pudo ejecutar, se construyó una interfaz sin dependencias, que **sí se ejecutó y se probó** (escritorio, móvil de 390 px, tema oscuro y sin errores en consola). Si se prefiere Streamlit o Plotly, se pueden añadir sobre la misma clase `MotorRiesgo` (<<L:mo_clase>>) o sobre la API local sin cambiar el modelo.

### 5.13 `puntuar_lote.py`, `api.py` y `pipeline.py`

- **Lote** (<<L:l_lote>>): lee dos CSV, puntúa y escribe `alertas_<fecha>.csv` (lo que revisa cumplimiento) e `informe_<fecha>.json` (trazabilidad: versión del modelo, conteos, rechazos, deriva).
- **API** (<<L:a_api>>): FastAPI con clave en la cabecera `X-API-Key` (<<L:a_key>>), límites de tamaño y registro solo de conteos; `POST /puntuar` (<<L:a_puntuar>>). Pensada para ir detrás del gateway de la entidad. No tiene prueba automática propia en `tests/`: lo que `/puntuar` invoca (el motor) sí está cubierto por `prueba_integracion.py`, pero el endpoint HTTP no se ejecutó al construir esta entrega (FastAPI no estaba instalado). El `Dockerfile` la empaqueta.
- **Pipeline** (<<L:pi_main>>): ejecuta todos los pasos en orden con la función `correr` (<<L:pi_correr>>), que **detiene todo** si un paso falla. Las pruebas están entre pasos a propósito: no se entrena con una Plata o una retropropagación sin verificar. Con `--sintetico` genera antes los datos de prueba; si el Bronce que ya estaba en disco era sintético (lo declara el manifiesto) y se indica un origen real, lo reemplaza, pero no sobrescribe datos reales con sintéticos sin `--forzar`.

### 5.14 Pruebas automáticas (`tests/`)

| Archivo | Qué comprueba |
|:---|:---|
| `prueba_reglas_plata.py` | Siembra errores y comprueba que cada regla C1–C5/T1–T5 aísla exactamente lo esperado. |
| `prueba_retropropagacion.py` | *Gradient checking* de todos los parámetros de una red pequeña; la pérdida baja; aprende XOR; determinismo con la misma semilla. |
| `prueba_integracion.py` | El motor reproduce los puntajes del pipeline; datos sucios rechazados y reportados; entrada por fecha = por paso; cuenta sin transacciones marcada; un modelo alterado **no carga**; la deriva se activa con datos distorsionados. |
| `prueba_simulador.py` | La auditoría reproduce a mano $z=aW+b$ capa por capa; la neurona de salida cumple $\sum a_iw_i+b=z$; oclusión recalculada a mano; conteos del simulador; recorte de parámetros; presets normal→BAJO y sospechoso→ALTO. |
| `prueba_interfaz.py` | Levanta el servidor y prueba rutas, lista blanca, API, errores legibles, concurrencia (8 solicitudes) y política CSP. |
| `prueba_etapas.py` | Estadísticas de etapas: `describir`, `psi`, `perfil_columnas` y conciliaciones con los datos reales. |
| `prueba_laboratorio.js` | El núcleo numérico del laboratorio XOR bajo `node`: gradient checking, aprendizaje, ejemplo a mano = lote de tamaño 1, reproducibilidad. |
"""
