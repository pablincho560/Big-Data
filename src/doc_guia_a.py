"""Plantilla del Documento 2 (parte A): portada, mapa del proyecto, matemática de la red y traza numérica a mano."""

ANCLAS = {
    "ini_w": ("src/red_densa_numpy.py", r"self\.W\.append\(self\.rng\.normal"),
    "fwd_z": ("src/red_densa_numpy.py", r"zl = a\[-1\] @ self\.W\[l\] \+ self\.b\[l\]"),
    "fwd_relu": ("src/red_densa_numpy.py", r"al = np\.maximum\(zl, 0\.0\)"),
    "fwd_mask": ("src/red_densa_numpy.py", r"m = \(self\.rng\.random\(al\.shape\) >= self\.dropout\)"),
    "fwd_sig": ("src/red_densa_numpy.py", r"al = sigmoide\(zl\)"),
    "los_bce": ("src/red_densa_numpy.py", r"bce = -\(y \* np\.log\(p\)"),
    "los_l2": ("src/red_densa_numpy.py", r"reg = self\.l2 \* sum"),
    "los_J": ("src/red_densa_numpy.py", r"return float\(np\.mean\(pesos \* bce\) \+ reg\)"),
    "bp_dz": ("src/red_densa_numpy.py", r"dz = \(\(a\[-1\]\.ravel\(\) - y\) \* pesos / m\)"),
    "bp_dW": ("src/red_densa_numpy.py", r"dW\[l\] = a\[l\]\.T @ dz \+ 2\.0 \* self\.l2 \* self\.W\[l\]"),
    "bp_db": ("src/red_densa_numpy.py", r"db\[l\] = dz\.sum\(axis=0\)"),
    "bp_da": ("src/red_densa_numpy.py", r"da = dz @ self\.W\[l\]\.T"),
    "bp_mask": ("src/red_densa_numpy.py", r"da = da \* mascaras\[l - 1\]"),
    "bp_relu": ("src/red_densa_numpy.py", r"dz = da \* \(z\[l - 1\] > 0\)"),
    "ad_m": ("src/red_densa_numpy.py", r"m\[l\] = self\.b1 \* m\[l\]"),
    "ad_v": ("src/red_densa_numpy.py", r"v\[l\] = self\.b2 \* v\[l\]"),
    "ad_mh": ("src/red_densa_numpy.py", r"m_hat = m\[l\]"),
    "ad_vh": ("src/red_densa_numpy.py", r"v_hat = v\[l\]"),
    "ad_p": ("src/red_densa_numpy.py", r"p\[l\] -= self\.lr \* m_hat"),
    "pesos_clase": ("src/red_densa_numpy.py", r"w_clase = \{0: n"),
    "sigm_estable": ("src/red_densa_numpy.py", r"def sigmoide"),
    "gc_f": ("src/diagnostico_entrenamiento.py", r"def gradient_check_real"),
    "gc_rel": ("src/diagnostico_entrenamiento.py", r"\"error_relativo\": float"),
    "ej_f": ("src/diagnostico_entrenamiento.py", r"def ejemplo_didactico"),
    "ece_f": ("src/diagnostico_entrenamiento.py", r"ece \+= sel\.mean\(\)"),
    "prior_f": ("src/motor_riesgo.py", r"odds = p / \(1 - p\) \* self\.factor_prior"),
    "psi_f": ("src/motor_riesgo.py", r"return float\(np\.sum\(\(a - e\) \* np\.log\(a / e\)\)\)"),
    "ocl_f": ("src/motor_riesgo.py", r"caidas\[:, j\] = base - logit"),
    "slog": ("src/utils.py", r"def signed_log"),
    "esc_fit": ("src/modelo_red_densa.py", r"Xtr = prep\.fit_transform"),
    "umbral_f1": ("src/modelo_red_densa.py", r"def umbral_f1"),
}

BLOQUES = {
    "bloque_forward": ("src/red_densa_numpy.py", r"def _forward", r"return a, z, mascaras"),
    "bloque_perdida": ("src/red_densa_numpy.py", r"def _perdida_desde_p", r"return float\(np\.mean\(pesos \* bce\) \+ reg\)"),
    "bloque_backward": ("src/red_densa_numpy.py", r"def gradientes", r"return dW, db"),
    "bloque_adam": ("src/red_densa_numpy.py", r"def _adam", r"p\[l\] -= self\.lr \* m_hat"),
    "bloque_sigmoide": ("src/red_densa_numpy.py", r"def sigmoide", r"return out"),
    "bloque_ejemplo": ("src/diagnostico_entrenamiento.py", r"# forward", r"perdida_n = -np\.log\(pn\)"),
}

INVENTARIO = [
    ("src/config.py", "Constantes compartidas: rutas, escenarios, semilla, lista de variables de fuga.", "—", "—"),
    ("src/utils.py", "Guardar/leer tablas (Parquet o CSV), `signed_log`, `limpiar_json`.", "DataFrame", "archivos .csv/.parquet"),
    ("src/bronce_ingesta.py", "**Bronce:** copia inmutable de `nodes.csv` y `transactions.csv` con SHA-256, tamaño y filas (manifiesto).", "ZIP o carpeta de AMLSim", "`data/bronce/`"),
    ("src/plata_limpieza.py", "**Plata:** tipado, reglas C1–C5 y T1–T5, cuarentena, 22 validaciones; aborta si alguna falla.", "`data/bronce/`", "`data/plata/`"),
    ("src/oro_variables.py", "**Oro:** 33 variables por cuenta (montos, contrapartes, ráfagas, ciclos con álgebra de matrices).", "`data/plata/`", "`data/oro/oro_cuentas`"),
    ("src/estadisticas_etapas.py", "Estadísticas y figuras de Bronce, Plata y Oro (calidad, embudo, VIF, PSI, correlación).", "`data/*`", "`reportes/etapas_*`"),
    ("src/red_densa_numpy.py", "**La red:** forward, pérdida, retropropagación, Adam, parada temprana y diagnóstico por época.", "matrices NumPy", "pesos `.npz`, historia"),
    ("src/modelo_red_densa.py", "Orquesta el experimento: partición, normalización, red + logística, métricas, umbral, metadatos.", "`data/oro/`", "`modelos/`, `reportes/`"),
    ("src/diagnostico_entrenamiento.py", "Evidencia del entrenamiento: log por época, gradient checking, mini-traza, calibración, curvas.", "`modelos/`, `data/oro/`", "`reportes/diagnostico_*`, figuras"),
    ("src/pruebas_estadisticas.py", "Mann–Whitney, δ de Cliff, BH, multisemilla + Wilcoxon, bootstrap, McNemar, calibración.", "`data/oro/`", "`reportes/*.csv`, `informe_resultados.md`"),
    ("src/motor_riesgo.py", "**El motor:** valida la entrada, calcula variables, normaliza, puntúa, asigna nivel, explica, audita y vigila la deriva.", "cuentas + transacciones", "puntaje, nivel, razones"),
    ("src/simulador.py", "Convierte parámetros de comportamiento en transacciones explícitas y las puntúa con el motor real.", "parámetros", "cuentas, transacciones"),
    ("src/interfaz.py", "Servidor web local (biblioteca estándar) y API JSON de la interfaz.", "HTTP", "JSON, archivos"),
    ("src/web/", "Front-end sin dependencias: `index.html`, `estilo.css`, `graficos.js`, `app.js`, `paneles.js`, `laboratorio.js`.", "API local", "interfaz de 8 pestañas"),
    ("src/puntuar_lote.py", "Proceso por lotes: CSV → alertas y trazabilidad.", "CSV", "`alertas_*.csv`, `informe_*.json`"),
    ("src/api.py", "API REST (FastAPI) detrás del gateway de la entidad.", "JSON", "JSON"),
    ("src/pipeline.py", "Ejecuta todo en orden, con pruebas entre pasos.", "—", "todo"),
    ("src/generar_documentacion.py", "Genera estos dos documentos desde `reportes/` y el código real.", "`reportes/`, `modelos/`", "`docs/`"),
    ("tests/", "Pruebas automáticas (Plata, retropropagación, integración, simulador, interfaz, laboratorio, etapas).", "—", "OK / error"),
]

PLANTILLA = r"""
# Guía de sustentación: matemática y código

| | |
|:---|:---|
| **Proyecto** | Scoring de riesgo SARLAFT con red neuronal densa (AMLSim → Bronce → Plata → Oro → modelo → motor) |
| **Autor** | Pablo Tomás Forero Salazar — Ingeniería de Sistemas, 8.º semestre — Big Data & Machine Learning (grupo 6) |
| **Versión del modelo** | `<<V:version>>` (SHA-256 `<<V:sha256_corto>>`) |
| **Datos de esta corrida** | <<V:datos_tipo>> |
| **Documento generado** | <<V:fecha_doc>> por `src/generar_documentacion.py` |

<<V:aviso_datos>>

> **Para qué sirve esta guía.** Es el documento para **defender** el proyecto: qué hace cada archivo, cómo está construido, la matemática completa del
> entrenamiento (propagación, pérdida, retropropagación, corrección de los pesos), la evidencia de que funciona y las preguntas difíciles con su respuesta.
> Todo número viene de `reportes/` y toda referencia `archivo:línea` se buscó en el código real al generar el documento.

---

## 0. Cómo usar esta guía

**Pitch de 60 segundos.** «Partimos de los archivos crudos de AMLSim y los pasamos por una arquitectura medallón: Bronce guarda el dato intacto con huella SHA-256; Plata aplica reglas
de calidad y manda a cuarentena lo inválido; Oro construye <<V:n_vars_oro>> variables por cuenta, incluidas estructuras de grafo como ciclos con álgebra de matrices. Con <<V:n_vars>> de esas variables entrenamos una red neuronal densa
<<V:arq>> cuya retropropagación escribimos a mano en NumPy y verificamos contra derivadas numéricas (error relativo máximo <<V:gc_max>>). Medimos el desempeño en escenarios que la red nunca vio, con y sin variables que
delatan artefactos del simulador, y lo comparamos con una regresión logística usando pruebas estadísticas: la ventaja de la red existe pero es modesta. El resultado queda integrado en un motor de puntuación con
interfaz web, proceso por lotes y API.»

**Orden recomendado para una exposición de 15 minutos:** (1) pitch y mapa, sección 1 — 2 min; (2) datos y medallón, sección 5.2–5.4 y el Documento 1 — 3 min; (3) la matemática de la retropropagación, secciones 3.5 y 4, con la mini-traza en el tablero — 4 min;
(4) evidencia del entrenamiento, sección 6 — 2 min; (5) demostración en vivo, sección 8 — 3 min; (6) limitaciones — 1 min. Las preguntas difíciles están en la sección 10.

**Si solo tiene 5 minutos:** sección 3.5 (retropropagación), sección 4 (la mini-traza) y las preguntas 1, 3 y 4 de la sección 10.

---

## 1. Mapa del proyecto

### 1.1 Qué hace cada archivo

<<V:tabla_inventario>>

### 1.2 Correspondencia con la estructura de proyecto solicitada

El proyecto conserva los nombres originales de las carpetas (`src/`, `tests/`, `modelos/`, `reportes/`). Esta tabla traduce la estructura que suele pedirse a los archivos reales:

| Estructura solicitada | Dónde está en este proyecto | Nota |
|:---|:---|:---|
| `data/` | `data/bronce/`, `data/plata/`, `data/oro/` | Igual: una carpeta por capa del medallón. |
| `model/neural_network.py` | `src/red_densa_numpy.py` | La red con retropropagación escrita a mano. |
| `model/train.py` | `src/modelo_red_densa.py` (entrena y evalúa) y `src/diagnostico_entrenamiento.py` (evidencia del entrenamiento) | El entrenamiento propiamente dicho es `RedDensaNumpy.fit`. |
| `app/dashboard.py` (Streamlit) | `src/interfaz.py` + `src/web/` | **No se usó Streamlit ni Plotly** (no estaban instalados y el entorno no permitió instalarlos). La interfaz es un servidor de biblioteca estándar de Python con HTML/CSS/JS propios y gráficos SVG propios: no instala nada. |
| `docs/01_Documento_Tecnico_Resultados.md` | `docs/01_Documento_Tecnico_Resultados.md` (y `.docx`) | Generado por `src/generar_documentacion.py`. |
| `docs/02_Guia_Sustentacion_Matematica_y_Codigo.md` | `docs/02_Guia_Sustentacion_Matematica_y_Codigo.md` (y `.docx`) | Este documento. |
| `requirements.txt`, `README.md` | Igual | Instalación y ejecución en dos comandos. |

### 1.3 Flujo de ejecución

```
python src/pipeline.py --origen AMLSim-master.zip --backend numpy      (sin internet: --sintetico, que antes genera datos de prueba)
  1. bronce_ingesta.py        ZIP de AMLSim ──► data/bronce/<escenario>/{nodes,transactions}.csv  + _manifiesto_bronce.json
  2. prueba_reglas_plata.py   las reglas C1–C5 / T1–T5 se prueban con datos mínimos antes de usarlas
  3. plata_limpieza.py        bronce ──► data/plata/ (cuentas, transacciones, cuarentena, reporte de calidad)
  4. oro_variables.py         plata ──► data/oro/oro_cuentas   (33 variables por cuenta)
  5. estadisticas_etapas.py   estadísticas de Bronce, Plata y Oro
  6. prueba_retropropagacion  gradient checking de la red antes de entrenarla
  7. modelo_red_densa.py      entrena red + logística (con y sin fuga) ──► modelos/ y reportes/
  8. diagnostico_entrenamiento.py   evidencia del entrenamiento (log por época, gradientes, mini-traza)
  9. pruebas_estadisticas.py  multisemilla, Wilcoxon, bootstrap, McNemar, calibración
 10. pruebas de integración   motor, simulador, etapas, interfaz y laboratorio XOR (este último necesita node)
 11. generar_documentacion.py docs/01_… y docs/02_…
python src/interfaz.py        ──► http://127.0.0.1:8765
```

---

## 2. Qué se construyó y por qué (en lenguaje llano)

| Pieza | La pregunta que responde | Por qué es necesaria |
|:---|:---|:---|
| **Bronce** | ¿Qué datos llegaron, exactamente? | Si el dato crudo se edita, ya no se puede auditar de dónde salió cada número. |
| **Plata** | ¿Qué tan sucio venía y qué se hizo? | Los modelos aprenden también los errores de los datos; las reglas explícitas y la cuarentena dejan evidencia. |
| **Oro** | ¿Qué ve la red de cada cuenta? | Una red no lee transacciones sueltas: necesita el comportamiento de la cuenta resumido en variables. |
| **Red densa** | ¿Qué combinación de variables indica riesgo? | Aprende interacciones que una regla fija o una regresión lineal no capturan. |
| **Línea base logística** | ¿Cuánto aporta realmente la red? | Sin comparación no se sabe si la complejidad se justifica. |
| **Pruebas estadísticas** | ¿La diferencia es real o ruido? | Una sola corrida puede engañar; se repite con semillas y se mide la incertidumbre. |
| **Motor de riesgo** | ¿Cómo se usa con cuentas nuevas sin etiqueta? | El modelo debe validar su entrada, normalizar igual que en el entrenamiento y explicar su puntaje. |
| **Interfaz** | ¿Cómo lo ve y lo prueba una persona? | Un analista o un profesor entiende más rápido viendo el caso que leyendo código. |

---

## 3. La matemática de la red neuronal, completa

Esta sección deduce **cada** fórmula que implementa `src/red_densa_numpy.py`, y al final de cada una se indica en qué línea del código está. Léala con la mini-traza numérica de la sección 4 al lado.

### 3.1 Notación

| Símbolo | Significado | En el código |
|:---|:---|:---|
| $m$ | cuentas en el lote | `m = X.shape[0]` |
| $d$ | variables de entrada (<<V:n_vars>>) | `n_entradas` |
| $L$ | número de capas con parámetros (4) | `L = len(self.W)` |
| $a^{[0]} = X$ | entrada, forma $m\times d$ | `a[0]` |
| $W^{[l]}, b^{[l]}$ | pesos y sesgos de la capa $l$ | `self.W[l-1]`, `self.b[l-1]` |
| $z^{[l]}$ | preactivación: $a^{[l-1]}W^{[l]}+b^{[l]}$ | `z[l-1]` |
| $a^{[l]}$ | activación: $g(z^{[l]})$ | `a[l]` |
| $g$ | ReLU en capas ocultas; sigmoide $\sigma$ en la salida | — |
| $p_i = a^{[L]}_i$ | probabilidad estimada de fraude de la cuenta $i$ | `p` |
| $y_i\in\{0,1\}$ | etiqueta (1 = fraude) | `y` |
| $w_i$ | peso de clase de la cuenta $i$ (<<V:w0>> para no fraude, <<V:w1>> para fraude) | `pesos` |
| $\lambda$ | coeficiente de L2 ($10^{-4}$) | `self.l2` |
| $\delta^{[l]} = \partial J/\partial z^{[l]}$ | «error» de la capa $l$ | `dz` |

*(El código numera las capas desde 0; aquí se numeran desde 1 como en los textos.)*

### 3.2 Propagación hacia adelante

Para cada capa $l = 1,\dots,L$:

$$z^{[l]} = a^{[l-1]}\,W^{[l]} + b^{[l]}, \qquad a^{[l]} = \begin{cases}\max(0, z^{[l]}) & l<L \text{ (ReLU)}\\[2pt] \sigma(z^{[L]}) = \dfrac{1}{1+e^{-z^{[L]}}} & l=L\end{cases}$$

Formas en esta red ($m$ cuentas por lote):

| Capa | Operación | Formas | Parámetros |
|:---|:---|:---|---:|
| 1 | $z^{[1]}=a^{[0]}W^{[1]}+b^{[1]}$ | $(m\times <<V:n_vars>>)\cdot(<<V:n_vars>>\times 64)\to m\times 64$ | 1 856 |
| 2 | $z^{[2]}=a^{[1]}W^{[2]}+b^{[2]}$ | $(m\times 64)\cdot(64\times 32)\to m\times 32$ | 2 080 |
| 3 | $z^{[3]}=a^{[2]}W^{[3]}+b^{[3]}$ | $(m\times 32)\cdot(32\times 16)\to m\times 16$ | 528 |
| 4 | $z^{[4]}=a^{[3]}W^{[4]}+b^{[4]}$, $p=\sigma(z^{[4]})$ | $(m\times 16)\cdot(16\times 1)\to m\times 1$ | 17 |

En el código (con `dropout` apagado al evaluar): <<K:fwd_z>>, <<K:fwd_relu>>, <<K:fwd_sig>>.

<<C:bloque_forward>>

**Dropout invertido (solo al entrenar).** Tras la ReLU de una capa oculta se multiplica por una máscara $M$ con $M_{ij}\in\{0,\,1/(1-q)\}$, donde $q=0{,}3$ es la probabilidad de apagar la neurona: $a^{[l]} \leftarrow a^{[l]}\odot M$.
El factor $1/(1-q)$ hace que $\mathbb{E}[M_{ij}]=1$, así que **la activación esperada no cambia** y al predecir no hace falta reescalar (por eso se llama *invertido*) — <<K:fwd_mask>>.

### 3.3 Funciones de activación y sus derivadas

**ReLU:** $f(z)=\max(0,z)$, $f'(z)=\mathbb{1}[z>0]$. Es 0 o 1: no «aplasta» los gradientes. En $z=0$ no es derivable; se toma 0 por convención (<<K:bp_relu>>).

**Sigmoide:** $\sigma(z)=\dfrac{1}{1+e^{-z}}$. Su derivada se deduce con la regla del cociente:

$$\sigma'(z)=\frac{e^{-z}}{(1+e^{-z})^2}=\frac{1}{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}}=\sigma(z)\,\bigl(1-\sigma(z)\bigr)\le \tfrac14 .$$

**Estabilidad numérica.** Para $z\ll 0$, $e^{-z}$ desborda. La implementación usa $\sigma(z)=1/(1+e^{-z})$ si $z\ge 0$ y $e^{z}/(1+e^{z})$ si $z<0$ (matemáticamente idénticas, ambas con exponentes ≤ 0):

<<C:bloque_sigmoide>>

### 3.4 Función de pérdida

**Entropía cruzada binaria como log-verosimilitud.** Si $y\sim\text{Bernoulli}(p)$, la verosimilitud de un ejemplo es $p^{y}(1-p)^{1-y}$; su logaritmo negativo es

$$\text{BCE}(y,p)=-\bigl[y\ln p+(1-y)\ln(1-p)\bigr].$$

Minimizar la BCE promedio equivale a **maximizar la verosimilitud** del modelo. (Con $y=1$ castiga $-\ln p$: crece sin límite si la red dice $p\to0$ para un fraude.)

**Pérdida total** que minimiza esta red (con pesos de clase y regularización L2):

$$J=\frac{1}{m}\sum_{i=1}^{m} w_i\,\text{BCE}(y_i,p_i)\;+\;\lambda\sum_{l=1}^{L}\bigl\|W^{[l]}\bigr\|_F^{2}.$$

Los sesgos no se penalizan. Para evitar $\ln 0$ se recorta $p\in[10^{-12},\,1-10^{-12}]$.

<<C:bloque_perdida>>

- BCE: <<K:los_bce>>
- L2: <<K:los_l2>>
- $J$: <<K:los_J>>

**Pesos de clase.** El fraude es la minoría (<<V:prev_ent>> en entrenamiento). Sin pesos, la red ganaría casi todo diciendo «no fraude». Con $w_c = \dfrac{n}{2\,n_c}$ cada clase aporta lo mismo a la pérdida total:
$w_0=<<V:w0>>$ y $w_1=<<V:w1>>$ — <<K:pesos_clase>>.

### 3.5 Retropropagación: derivación completa

Queremos $\partial J/\partial W^{[l]}$ y $\partial J/\partial b^{[l]}$ para **todas** las capas. Se aplica la **regla de la cadena** de la salida hacia la entrada, definiendo para cada capa el error

$$\delta^{[l]}\;=\;\frac{\partial J}{\partial z^{[l]}}\qquad(\text{matriz } m\times n_l).$$

**Paso 1 — el error de la capa de salida.** Para el ejemplo $i$ (ignorando por ahora L2, que no depende de $z$), con $p_i=\sigma(z_i^{[L]})$:

$$\frac{\partial J}{\partial p_i}=\frac{w_i}{m}\left(-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\right),\qquad \frac{\partial p_i}{\partial z_i^{[L]}}=p_i(1-p_i).$$

Multiplicando (regla de la cadena):

$$\delta_i^{[L]}=\frac{w_i}{m}\left(-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\right)p_i(1-p_i)=\frac{w_i}{m}\bigl[-y_i(1-p_i)+(1-y_i)\,p_i\bigr]=\boxed{\frac{w_i}{m}\,(p_i-y_i)}$$

La sigmoide y la entropía cruzada se **simplifican**: el error de salida es la diferencia entre lo predicho y lo real, ponderada. Ese es el motivo por el que se emparejan. En el código: <<K:bp_dz>>

**Paso 2 — gradiente de los pesos de una capa.** Como $z^{[l]}_{ik}=\sum_j a^{[l-1]}_{ij}W^{[l]}_{jk}+b^{[l]}_k$, se cumple $\partial z^{[l]}_{ik}/\partial W^{[l]}_{jk}=a^{[l-1]}_{ij}$ y $\partial z^{[l]}_{ik}/\partial b^{[l]}_{k}=1$. Sumando sobre los ejemplos:

$$\frac{\partial J}{\partial W^{[l]}_{jk}}=\sum_{i=1}^{m}a^{[l-1]}_{ij}\,\delta^{[l]}_{ik}+2\lambda W^{[l]}_{jk}\;\;\Longrightarrow\;\;\boxed{\frac{\partial J}{\partial W^{[l]}}=\bigl(a^{[l-1]}\bigr)^{\!\top}\delta^{[l]}+2\lambda W^{[l]}}\qquad
\boxed{\frac{\partial J}{\partial b^{[l]}}=\sum_{i}\delta^{[l]}_{i\cdot}}$$

En el código: <<K:bp_dW>> y <<K:bp_db>>. El término $2\lambda W$ es la derivada de $\lambda\|W\|_F^2$.

**Paso 3 — propagar el error a la capa anterior.** Como $z^{[l]}$ depende de $a^{[l-1]}$ a través de $W^{[l]}$:

$$\frac{\partial J}{\partial a^{[l-1]}}=\delta^{[l]}\,\bigl(W^{[l]}\bigr)^{\!\top}\qquad\Longrightarrow\qquad \delta^{[l-1]}=\frac{\partial J}{\partial a^{[l-1]}}\;\odot\;g'\!\bigl(z^{[l-1]}\bigr).$$

Para ReLU, $g'(z)=\mathbb{1}[z>0]$: **las neuronas inactivas no reciben error** (su gradiente es cero). En el código: <<K:bp_da>> y <<K:bp_relu>>.

**Paso 4 — con dropout.** Si $a^{[l-1]}=\text{ReLU}(z^{[l-1]})\odot M$, entonces $\partial a^{[l-1]}/\partial \text{ReLU}(z^{[l-1]})=M$, así que el error se multiplica también por la máscara: las neuronas apagadas en el paso hacia adelante tampoco reciben gradiente — <<K:bp_mask>>. Nótese que `a[l]` ya contiene la máscara, y por eso $\partial J/\partial W^{[l]}$ usa la activación con dropout.

**Algoritmo completo** (lo que ejecuta `gradientes`):

1. Forward: calcular y guardar $z^{[l]}, a^{[l]}$ y las máscaras de cada capa.
2. $\delta^{[L]}=\dfrac{w}{m}\odot(p-y)$.
3. Para $l=L,L-1,\dots,1$: $dW^{[l]}=(a^{[l-1]})^{\top}\delta^{[l]}+2\lambda W^{[l]}$; $db^{[l]}=\sum_i\delta^{[l]}_{i\cdot}$; si $l>1$: $\delta^{[l-1]}=\bigl(\delta^{[l]}W^{[l]\top}\odot M^{[l-1]}\bigr)\odot\mathbb{1}[z^{[l-1]}>0]$.

<<C:bloque_backward>>

**Formas de cada gradiente** (deben coincidir con las de los parámetros): $\delta^{[4]}$: $m\times1$; $dW^{[4]}$: $16\times1$; $\delta^{[3]}$: $m\times16$; $dW^{[3]}$: $32\times16$; $\delta^{[2]}$: $m\times32$; $dW^{[2]}$: $64\times32$; $\delta^{[1]}$: $m\times64$; $dW^{[1]}$: $<<V:n_vars>>\times64$.
**Costo:** una retropropagación cuesta del orden de dos veces un paso hacia adelante (cada capa hace dos multiplicaciones de matrices: una para $dW$ y otra para $\delta$ de la capa anterior).

### 3.6 Corrección de los pesos: descenso de gradiente y Adam

**Descenso de gradiente.** Una vez conocido $g=\partial J/\partial\theta$, se corrige cada parámetro en la dirección que **reduce** $J$:

$$\theta\;\leftarrow\;\theta-\eta\,g .$$

Si $g>0$ (aumentar $\theta$ aumenta $J$), $\theta$ baja; si $g<0$, sube. La mini-traza de la sección 4 aplica exactamente esta regla.

**Adam** (el optimizador usado) adapta el paso de **cada parámetro** con dos promedios móviles del gradiente:

$$m_t=\beta_1 m_{t-1}+(1-\beta_1)\,g_t,\qquad v_t=\beta_2 v_{t-1}+(1-\beta_2)\,g_t^{2},$$

$$\hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\qquad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}},\qquad \theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.$$

con $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\varepsilon=10^{-8}$, $\eta=10^{-3}$. Cada elemento:

- $m_t$ (momento): promedio del gradiente; suaviza el ruido de los lotes y mantiene la dirección.
- $v_t$: promedio del gradiente al cuadrado; parámetros con gradientes grandes reciben pasos relativamente más pequeños.
- **Corrección de sesgo** $1/(1-\beta^t)$: como $m_0=v_0=0$, en los primeros pasos $m_t,v_t$ están sesgados hacia 0 ($\mathbb{E}[m_t]=(1-\beta_1^t)\,\mathbb{E}[g]$); dividir por $(1-\beta^t)$ lo compensa.
- **Primer paso:** $\hat m_1=g_1$ y $\hat v_1=g_1^2$, de modo que el paso es $\eta\,g_1/(|g_1|+\varepsilon)\approx\eta\cdot\text{signo}(g_1)$: **cada peso se mueve ≈ $\eta$** sin importar la escala del gradiente. Por eso, en la época 1, la razón $\|\Delta W\|/\|W\|$ promedio de las capas 1 a 4 fue <<V:razon_ep1>> (sección 6).

<<C:bloque_adam>>

- $m$: <<K:ad_m>>
- $v$: <<K:ad_v>>
- sesgo de $m$: <<K:ad_mh>>
- sesgo de $v$: <<K:ad_vh>>
- actualización: <<K:ad_p>>

*Detalle:* el L2 está **dentro del gradiente** (se suma $2\lambda W$ a $dW$ antes de Adam), no como *weight decay* desacoplado (AdamW); son comportamientos ligeramente distintos.

### 3.7 Inicialización He

Si los pesos son independientes, de media 0 y varianza $\sigma_w^2$, y la entrada de la capa tiene $n_{\text{in}}$ componentes, entonces $\operatorname{Var}(z)=n_{\text{in}}\,\sigma_w^2\,\mathbb{E}[a^2]$. Para $a=\text{ReLU}(z)$ con $z$ simétrico en torno a 0,
$\mathbb{E}[a^2]=\tfrac12\operatorname{Var}(z_{\text{prev}})$. Para que la varianza **no crezca ni se encoja** capa tras capa se exige $n_{\text{in}}\sigma_w^2\cdot\tfrac12=1$, o sea

$$\sigma_w^2=\frac{2}{n_{\text{in}}}\quad\Longrightarrow\quad W\sim\mathcal N\!\bigl(0,\,2/n_{\text{in}}\bigr),\; b=0 .$$

En el código: <<K:ini_w>>.

### 3.8 Gradientes que se desvanecen y que explotan

Aplicando la regla de la cadena repetidamente, el error de la capa 1 es un producto de matrices:

$$\delta^{[1]}=\left(\cdots\bigl((\delta^{[L]}W^{[L]\top})\odot g'(z^{[L-1]})\bigr)W^{[L-1]\top}\cdots\right)\odot g'(z^{[1]}),\qquad
\bigl\|\delta^{[1]}\bigr\|\le\bigl\|\delta^{[L]}\bigr\|\prod_{l=2}^{L}\bigl\|W^{[l]}\bigr\|\,\bigl\|g'(z^{[l-1]})\bigr\|.$$

- **Desvanecimiento:** con sigmoides $g'\le\tfrac14$, y cada factor encoge el error: con 3 capas ocultas el gradiente llega multiplicado por ≲ $(1/4)^3$ (más si los pesos son < 1). Las primeras capas casi no aprenden.
- **Explosión:** si $\|W\|>1$ de forma sostenida los factores se acumulan y el gradiente crece sin control.
- **Qué hace este proyecto:** ReLU ($g'\in\{0,1\}$, sin saturación), inicialización He (mantiene la escala), L2, Adam (normaliza el paso por la magnitud del gradiente) y parada temprana.
- **Evidencia:** la razón entre la norma del gradiente de la capa 1 y la de la capa de salida al final del entrenamiento es **<<V:razon_cap1_cap4>>** (del orden de 1: un desvanecimiento daría un cociente ≪ 1 y una explosión uno ≫ 1) y la fracción de ReLU muertas es <<V:relu_muertas>> (sección 6).

### 3.9 Regularización

- **L2** equivale a asumir un *prior* gaussiano sobre los pesos (estimación MAP): empuja los pesos hacia 0 y limita la complejidad.
- **Dropout** entrena, en cada lote, una subred distinta; reduce la co-adaptación entre neuronas.
- **Parada temprana** corta cuando la PR-AUC de validación no mejora durante <<V:paciencia>> épocas y **restaura los mejores pesos** (época <<V:mejor_epoca>> de <<V:n_epocas>>).

### 3.10 Desbalance y corrección de prevalencia

Con pesos $w_c=n/(2n_c)$, cada clase pesa el 50 % de la pérdida total: el modelo aprende como si **la prevalencia fuera 1/2**. Si $L(x)=P(x\mid y{=}1)/P(x\mid y{=}0)$ es la razón de verosimilitudes, la red estima
las odds $\dfrac{q}{1-q}=L(x)\cdot\dfrac{1/2}{1/2}=L(x)$. Con la prevalencia real $\pi$ del entrenamiento, el teorema de Bayes da las odds reales:

$$\frac{P(y{=}1\mid x)}{P(y{=}0\mid x)}=L(x)\cdot\frac{\pi}{1-\pi}\quad\Longrightarrow\quad \text{odds}_{\text{real}}=\text{odds}_{\text{modelo}}\times\frac{\pi}{1-\pi}.$$

Aquí $\pi=<<V:prev_ent_frac>>$ (<<V:prev_ent>>), por lo que el factor es <<V:factor_prior>>. En el código: <<K:prior_f>>. **Es una corrección de escala global, no una calibración**: si la prevalencia en producción es otra, hay que cambiar $\pi$ o
calibrar con datos reales.

### 3.11 Normalización de las variables

Las variables tienen escalas y colas muy distintas (un saldo de miles frente a un conteo de 3). Se aplica $\tilde x=\operatorname{sign}(x)\ln(1+|x|)$ (<<K:slog>>) y luego $x'=(\tilde x-\mu)/\sigma$ con $\mu,\sigma$ **del entrenamiento** (<<K:esc_fit>>).
Sin normalizar, los gradientes de las variables de escala grande dominarían y el paso de aprendizaje sería inadecuado para el resto.

### 3.12 *Gradient checking*

Para verificar la retropropagación se compara cada derivada analítica con la **diferencia central**:

$$\frac{\partial J}{\partial\theta}\;\approx\;\frac{J(\theta+\varepsilon)-J(\theta-\varepsilon)}{2\varepsilon},\qquad\text{error relativo}=\frac{|g_{\text{ana}}-g_{\text{num}}|}{\max\bigl(|g_{\text{ana}}|+|g_{\text{num}}|,\,10^{-12}\bigr)}.$$

Por el desarrollo de Taylor, el error de truncamiento de la diferencia central es $O(\varepsilon^2)$ (la diferencia hacia adelante es solo $O(\varepsilon)$); con $\varepsilon\approx10^{-6}$ el error de redondeo domina y es del orden de $10^{-10}$. Criterio habitual: error relativo < $10^{-5}$ ⇒ correcto.
El proyecto lo comprueba de dos maneras:

1. `tests/prueba_retropropagacion.py` verifica **todos** los parámetros de una red pequeña ($h=10^{-5}$) con L2 y pesos de clase activos.
2. <<L:gc_f>> verifica <<V:gc_n>> parámetros al azar de **la red ya entrenada con datos reales** ($\varepsilon=10^{-6}$): error relativo máximo **<<V:gc_max>>**, mediana <<V:gc_mediana>>.

En ambos casos el dropout está apagado, porque con máscaras aleatorias $J$ no es determinista (cada evaluación sortearía otra máscara).
*Caso límite:* en una preactivación exactamente igual a 0 la ReLU no es derivable y la diferencia central puede discrepar; por eso la prueba usa sesgos pequeños no nulos y el laboratorio inicializa los sesgos con 0,1.

### 3.13 Métricas de evaluación

| Métrica | Definición | Cuándo importa |
|:---|:---|:---|
| Precisión | $\text{TP}/(\text{TP}+\text{FP})$ | De las alertas, cuántas son reales (costo de revisión). |
| Recall (sensibilidad) | $\text{TP}/(\text{TP}+\text{FN})$ | Del fraude, cuánto se detecta. |
| Especificidad | $\text{TN}/(\text{TN}+\text{FP})$ | Cuántas cuentas normales no se molestan. |
| F1 | $2PR/(P+R)$ | Equilibrio entre precisión y recall. |
| Exactitud balanceada | $(\text{recall}+\text{especificidad})/2$ | Exactitud corregida por desbalance. |
| PR-AUC (*average precision*) | $\sum_n (R_n-R_{n-1})\,P_n$ | **La principal** con clase rara; su línea base es la prevalencia. |
| ROC-AUC | $\Pr(s^+>s^-)+\tfrac12\Pr(s^+=s^-)$ | Capacidad de ordenar; poco sensible al desbalance (puede verse alta con precisión baja). |
| Recall@top 5 % | fraudes entre el 5 % de cuentas con mayor puntaje / fraudes totales | Capacidad de revisión limitada de cumplimiento. |

La **exactitud** engaña con clases raras: un modelo que dice siempre «no fraude» tiene exactitud $1-\pi$.

### 3.14 Calibración (Brier y ECE)

$$\text{Brier}=\frac1n\sum_i(p_i-y_i)^2,\qquad \text{ECE}=\sum_{b=1}^{10}\frac{n_b}{n}\,\bigl|\,\overline{p}_b-\overline{y}_b\,\bigr|$$

con 10 intervalos de igual ancho en $[0,1]$ (<<K:ece_f>>): en cada intervalo se compara la probabilidad media predicha con la frecuencia observada de fraude. Es 0 si el puntaje es una probabilidad perfectamente calibrada.

### 3.15 PSI (estabilidad)

$$\text{PSI}=\sum_{k}(a_k-e_k)\,\ln\frac{a_k}{e_k},$$

donde $e_k$ es la proporción de referencia (entrenamiento) en el intervalo $k$ (deciles) y $a_k$ la actual; se recortan a $10^{-4}$ para evitar $\ln 0$ (<<K:psi_f>>). PSI < 0,10 estable, 0,10–0,25 vigilar, > 0,25 deriva importante.

### 3.16 Explicación local por oclusión

Para una cuenta con logit $\ell(x)=\ln\frac{p}{1-p}$, la «caída» de la variable $j$ es $\ell(x)-\ell(x_{j\to 0})$, donde $x_{j\to0}$ lleva la variable $j$ a su promedio de entrenamiento (0 en el espacio estandarizado) — <<K:ocl_f>>.
Una caída positiva grande significa «esta variable empuja el puntaje hacia arriba». Es una **aproximación local de una variable a la vez**; no considera interacciones ni cumple las propiedades de SHAP.

### 3.17 Pruebas estadísticas usadas

| Prueba | Para qué | Idea |
|:---|:---|:---|
| **U de Mann–Whitney** | ¿Difiere la distribución de una variable entre fraude y no fraude? | Compara rangos; no supone normalidad. |
| **δ de Cliff** | Tamaño del efecto | $\Pr(X>Y)-\Pr(X<Y)\in[-1,1]$. |
| **Benjamini–Hochberg** | Corregir <<V:n_univ>> pruebas simultáneas | Controla la tasa de falsos descubrimientos. |
| **Wilcoxon por pares** | ¿Gana la red a la logística de forma consistente en las 10 semillas? | Compara las diferencias por semilla con rangos. |
| **IC 95 % (t de Student)** | Incertidumbre de la diferencia media entre semillas | $\bar d\pm t_{0{,}975,\,n-1}\,s/\sqrt n$. |
| **Bootstrap por cuentas** | Incertidumbre debida a la muestra de prueba | 1 000 remuestreos con reemplazo; percentiles 2,5 y 97,5. |
| **McNemar exacto** | ¿Difieren los aciertos de los dos modelos en las mismas cuentas? | Binomial sobre los casos discordantes $b$ y $c$. Supone independencia (aquí dudosa). |

---

## 4. La traza numérica a mano (2 → 2 → 1)

Una red mínima con **2 entradas, 2 neuronas ocultas ReLU y 1 neurona de salida sigmoide**, un solo ejemplo, sin dropout, sin L2 y con descenso de gradiente simple. Todo se puede rehacer con calculadora, y el
generador **la recalcula con NumPy y exige que coincida** con `reportes/ejemplo_didactico.json` antes de escribir este documento. Código: <<L:ej_f>>.

**Datos:** $x=(<<V:ej_x>>)$, $y=<<V:ej_y>>$ (es fraude), $\eta=<<V:ej_lr>>$.

$$W^{[1]}=\begin{pmatrix}<<V:ej_W1_00>> & <<V:ej_W1_01>>\\ <<V:ej_W1_10>> & <<V:ej_W1_11>>\end{pmatrix},\quad b^{[1]}=(<<V:ej_b1_0>>,\,<<V:ej_b1_1>>),\quad W^{[2]}=\begin{pmatrix}<<V:ej_W2_0>>\\ <<V:ej_W2_1>>\end{pmatrix},\quad b^{[2]}=<<V:ej_b2>>$$

### 4.1 Paso hacia adelante

| Cantidad | Cálculo | Resultado |
|:---|:---|---:|
| $z^{[1]}_1$ | <<V:ej_calc_z1_0>> | <<V:ej_z1_0>> |
| $z^{[1]}_2$ | <<V:ej_calc_z1_1>> | <<V:ej_z1_1>> |
| $a^{[1]}=\text{ReLU}(z^{[1]})$ | ambos > 0, pasan sin cambio | (<<V:ej_a1_0>>, <<V:ej_a1_1>>) |
| $z^{[2]}$ | <<V:ej_calc_z2>> | <<V:ej_z2>> |
| $p=\sigma(z^{[2]})$ | $1/(1+e^{-<<V:ej_z2>>})$ | <<V:ej_p>> |
| $J=-\ln p$ | porque $y=1$ | <<V:ej_J>> |

La red dice <<V:ej_p_pct>> para un fraude: no está mal, pero se puede mejorar.

### 4.2 Retropropagación (de la salida a la entrada)

| Cantidad | Fórmula | Resultado |
|:---|:---|---:|
| $\delta^{[2]}=dz^{[2]}$ | $p-y=<<V:ej_p>>-1$ | <<V:ej_dz2>> |
| $dW^{[2]}$ | $(a^{[1]})^{\top}\delta^{[2]}$ | (<<V:ej_dW2_0>>, <<V:ej_dW2_1>>) |
| $db^{[2]}$ | $\delta^{[2]}$ | <<V:ej_db2>> |
| $da^{[1]}$ | $\delta^{[2]}\,W^{[2]\top}$ | (<<V:ej_da1_0>>, <<V:ej_da1_1>>) |
| $\delta^{[1]}=da^{[1]}\odot\mathbb{1}[z^{[1]}>0]$ | ambas ReLU activas ⇒ pasa igual | (<<V:ej_dz1_0>>, <<V:ej_dz1_1>>) |
| $dW^{[1]}=x^{\top}\delta^{[1]}$ | fila 1 ($x_1=1$), fila 2 ($x_2=0{,}5$) | $\begin{pmatrix}<<V:ej_dW1_00>> & <<V:ej_dW1_01>>\\ <<V:ej_dW1_10>> & <<V:ej_dW1_11>>\end{pmatrix}$ |
| $db^{[1]}$ | $\delta^{[1]}$ | (<<V:ej_db1_0>>, <<V:ej_db1_1>>) |

*Variante para el tablero:* si $z^{[1]}_2$ hubiera sido negativo, $\mathbb{1}[z^{[1]}_2>0]=0$ y la segunda columna de $dW^{[1]}$ y $db^{[1]}_2$ serían 0: **esa neurona no se corrige en este ejemplo** (no participó en la predicción).

### 4.3 Corrección de los pesos: $\theta\leftarrow\theta-\eta\,g$

| Parámetro | Antes | Gradiente | Después |
|:---|---:|---:|---:|
| $W^{[1]}_{11}$ | <<V:ej_W1_00>> | <<V:ej_dW1_00>> | <<V:ej_W1n_00>> |
| $W^{[1]}_{12}$ | <<V:ej_W1_01>> | <<V:ej_dW1_01>> | <<V:ej_W1n_01>> |
| $W^{[1]}_{21}$ | <<V:ej_W1_10>> | <<V:ej_dW1_10>> | <<V:ej_W1n_10>> |
| $W^{[1]}_{22}$ | <<V:ej_W1_11>> | <<V:ej_dW1_11>> | <<V:ej_W1n_11>> |
| $b^{[1]}_1$ | <<V:ej_b1_0>> | <<V:ej_db1_0>> | <<V:ej_b1n_0>> |
| $b^{[1]}_2$ | <<V:ej_b1_1>> | <<V:ej_db1_1>> | <<V:ej_b1n_1>> |
| $W^{[2]}_{1}$ | <<V:ej_W2_0>> | <<V:ej_dW2_0>> | <<V:ej_W2n_0>> |
| $W^{[2]}_{2}$ | <<V:ej_W2_1>> | <<V:ej_dW2_1>> | <<V:ej_W2n_1>> |
| $b^{[2]}$ | <<V:ej_b2>> | <<V:ej_db2>> | <<V:ej_b2n>> |

### 4.4 Comprobación: ¿bajó la pérdida?

Con los pesos nuevos, repitiendo el paso hacia adelante: $p=<<V:ej_pn>>$ y $J=<<V:ej_Jn>>$. La pérdida pasó de <<V:ej_J>> a <<V:ej_Jn>> (bajó <<V:ej_baja_J>>) y la probabilidad de fraude subió de <<V:ej_p>> a <<V:ej_pn>>:
**un solo paso de retropropagación + corrección ya mejoró la predicción.** Es exactamente el mismo ciclo que se repite miles de veces con lotes de 256 cuentas.

### 4.5 Verificación numérica y contra el código

| Parámetro | Gradiente analítico | Gradiente numérico (diferencia central, $\varepsilon=10^{-6}$) |
|:---|---:|---:|
| $W^{[1]}_{11}$ | <<V:ej_gc0_a>> | <<V:ej_gc0_n>> |
| $W^{[1]}_{22}$ | <<V:ej_gc1_a>> | <<V:ej_gc1_n>> |

Los gradientes de esta mini-traza **coinciden con los que devuelve `RedDensaNumpy.gradientes`** sobre la misma red: <<V:ej_coincide>>. Y el laboratorio XOR de la interfaz (pestaña *Laboratorio XOR*) muestra estas mismas filas
para una red que aprende XOR en el navegador.

El bloque del código que genera esta traza:

<<C:bloque_ejemplo>>
"""
