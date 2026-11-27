# Guía de sustentación: matemática y código

| | |
|:---|:---|
| **Proyecto** | Scoring de riesgo SARLAFT con red neuronal densa (AMLSim → Bronce → Plata → Oro → modelo → motor) |
| **Autor** | Pablo Tomás Forero Salazar — Ingeniería de Sistemas, 8.º semestre — Big Data & Machine Learning (grupo 6) |
| **Versión del modelo** | `2026.11.27-1936` (SHA-256 `6ca0478078d2d8b9…`) |
| **Datos de esta corrida** | SINTÉTICOS con el esquema de AMLSim |
| **Documento generado** | 2026-11-27 14:37 por `src/generar_documentacion.py` |

> **Lea esto antes de citar cualquier cifra.** Este documento se generó sobre datos **sintéticos** con el mismo esquema de AMLSim (`nodes.csv` / `transactions.csv`, 6 000 cuentas por escenario), porque el entorno donde se construyó el proyecto no pudo descargar el repositorio oficial de IBM. Las cifras de este documento describen esa corrida y **no son resultados de AMLSim oficial**. Con los datos oficiales, la documentación se regenera sola: `python src/pipeline.py --origen AMLSim-master.zip --backend numpy`. El **Anexo A** recoge los resultados de la corrida con datos oficiales que entregó el autor del proyecto.

> **Para qué sirve esta guía.** Es el documento para **defender** el proyecto: qué hace cada archivo, cómo está construido, la matemática completa del
> entrenamiento (propagación, pérdida, retropropagación, corrección de los pesos), la evidencia de que funciona y las preguntas difíciles con su respuesta.
> Todo número viene de `reportes/` y toda referencia `archivo:línea` se buscó en el código real al generar el documento.

---

## 0. Cómo usar esta guía

**Pitch de 60 segundos.** «Partimos de los archivos crudos de AMLSim y los pasamos por una arquitectura medallón: Bronce guarda el dato intacto con huella SHA-256; Plata aplica reglas
de calidad y manda a cuarentena lo inválido; Oro construye 33 variables por cuenta, incluidas estructuras de grafo como ciclos con álgebra de matrices. Con 28 de esas variables entrenamos una red neuronal densa
28-64-32-16-1 cuya retropropagación escribimos a mano en NumPy y verificamos contra derivadas numéricas (error relativo máximo 8.79e-07). Medimos el desempeño en escenarios que la red nunca vio, con y sin variables que
delatan artefactos del simulador, y lo comparamos con una regresión logística usando pruebas estadísticas: la ventaja de la red existe pero es modesta. El resultado queda integrado en un motor de puntuación con
interfaz web, proceso por lotes y API.»

**Orden recomendado para una exposición de 15 minutos:** (1) pitch y mapa, sección 1 — 2 min; (2) datos y medallón, sección 5.2–5.4 y el Documento 1 — 3 min; (3) la matemática de la retropropagación, secciones 3.5 y 4, con la mini-traza en el tablero — 4 min;
(4) evidencia del entrenamiento, sección 6 — 2 min; (5) demostración en vivo, sección 8 — 3 min; (6) limitaciones — 1 min. Las preguntas difíciles están en la sección 10.

**Si solo tiene 5 minutos:** sección 3.5 (retropropagación), sección 4 (la mini-traza) y las preguntas 1, 3 y 4 de la sección 10.

---

## 1. Mapa del proyecto

### 1.1 Qué hace cada archivo

| Archivo | Qué hace | Entra | Sale | Líneas |
|:---|:---|:---|:---|---:|
| `src/config.py` | Constantes compartidas: rutas, escenarios, semilla, lista de variables de fuga. | — | — | 31 |
| `src/utils.py` | Guardar/leer tablas (Parquet o CSV), `signed_log`, `limpiar_json`. | DataFrame | archivos .csv/.parquet | 48 |
| `src/bronce_ingesta.py` | **Bronce:** copia inmutable de `nodes.csv` y `transactions.csv` con SHA-256, tamaño y filas (manifiesto). | ZIP o carpeta de AMLSim | `data/bronce/` | 214 |
| `src/plata_limpieza.py` | **Plata:** tipado, reglas C1–C5 y T1–T5, cuarentena, 22 validaciones; aborta si alguna falla. | `data/bronce/` | `data/plata/` | 179 |
| `src/oro_variables.py` | **Oro:** 33 variables por cuenta (montos, contrapartes, ráfagas, ciclos con álgebra de matrices). | `data/plata/` | `data/oro/oro_cuentas` | 106 |
| `src/estadisticas_etapas.py` | Estadísticas y figuras de Bronce, Plata y Oro (calidad, embudo, VIF, PSI, correlación). | `data/*` | `reportes/etapas_*` | 403 |
| `src/red_densa_numpy.py` | **La red:** forward, pérdida, retropropagación, Adam, parada temprana y diagnóstico por época. | matrices NumPy | pesos `.npz`, historia | 264 |
| `src/modelo_red_densa.py` | Orquesta el experimento: partición, normalización, red + logística, métricas, umbral, metadatos. | `data/oro/` | `modelos/`, `reportes/` | 327 |
| `src/diagnostico_entrenamiento.py` | Evidencia del entrenamiento: log por época, gradient checking, mini-traza, calibración, curvas. | `modelos/`, `data/oro/` | `reportes/diagnostico_*`, figuras | 418 |
| `src/pruebas_estadisticas.py` | Mann–Whitney, δ de Cliff, BH, multisemilla + Wilcoxon, bootstrap, McNemar, calibración. | `data/oro/` | `reportes/*.csv`, `informe_resultados.md` | 300 |
| `src/motor_riesgo.py` | **El motor:** valida la entrada, calcula variables, normaliza, puntúa, asigna nivel, explica, audita y vigila la deriva. | cuentas + transacciones | puntaje, nivel, razones | 266 |
| `src/simulador.py` | Convierte parámetros de comportamiento en transacciones explícitas y las puntúa con el motor real. | parámetros | cuentas, transacciones | 223 |
| `src/interfaz.py` | Servidor web local (biblioteca estándar) y API JSON de la interfaz. | HTTP | JSON, archivos | 305 |
| `src/web/` | Front-end sin dependencias: `index.html`, `estilo.css`, `graficos.js`, `app.js`, `paneles.js`, `laboratorio.js`. | API local | interfaz de 8 pestañas | 1 375 |
| `src/puntuar_lote.py` | Proceso por lotes: CSV → alertas y trazabilidad. | CSV | `alertas_*.csv`, `informe_*.json` | 40 |
| `src/api.py` | API REST (FastAPI) detrás del gateway de la entidad. | JSON | JSON | 91 |
| `src/pipeline.py` | Ejecuta todo en orden, con pruebas entre pasos. | — | todo | 123 |
| `src/generar_documentacion.py` | Genera estos dos documentos desde `reportes/` y el código real. | `reportes/`, `modelos/` | `docs/` | 258 |
| `tests/prueba_*` (7 archivos) | Pruebas automáticas (Plata, retropropagación, integración, simulador, interfaz, laboratorio, etapas). | — | OK / error | 609 |
| `src/doc_*.py` (6 archivos) | Plantillas y datos de los documentos: cada cifra y cada `archivo:línea` se calcula al generar. | `reportes/`, `modelos/`, código | texto | 2 621 |
| `tests/datos_sinteticos.py` | Genera datos sintéticos con el esquema de AMLSim para probar el pipeline sin descargar nada. | — | `data/bronce/` | 84 |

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
| $d$ | variables de entrada (28) | `n_entradas` |
| $L$ | número de capas con parámetros (4) | `L = len(self.W)` |
| $a^{[0]} = X$ | entrada, forma $m\times d$ | `a[0]` |
| $W^{[l]}, b^{[l]}$ | pesos y sesgos de la capa $l$ | `self.W[l-1]`, `self.b[l-1]` |
| $z^{[l]}$ | preactivación: $a^{[l-1]}W^{[l]}+b^{[l]}$ | `z[l-1]` |
| $a^{[l]}$ | activación: $g(z^{[l]})$ | `a[l]` |
| $g$ | ReLU en capas ocultas; sigmoide $\sigma$ en la salida | — |
| $p_i = a^{[L]}_i$ | probabilidad estimada de fraude de la cuenta $i$ | `p` |
| $y_i\in\{0,1\}$ | etiqueta (1 = fraude) | `y` |
| $w_i$ | peso de clase de la cuenta $i$ (0.5492 para no fraude, 5.5814 para fraude) | `pesos` |
| $\lambda$ | coeficiente de L2 ($10^{-4}$) | `self.l2` |
| $\delta^{[l]} = \partial J/\partial z^{[l]}$ | «error» de la capa $l$ | `dz` |

*(El código numera las capas desde 0; aquí se numeran desde 1 como en los textos.)*

### 3.2 Propagación hacia adelante

Para cada capa $l = 1,\dots,L$:

$$z^{[l]} = a^{[l-1]}\,W^{[l]} + b^{[l]}, \qquad a^{[l]} = \begin{cases}\max(0, z^{[l]}) & l<L \text{ (ReLU)}\\[2pt] \sigma(z^{[L]}) = \dfrac{1}{1+e^{-z^{[L]}}} & l=L\end{cases}$$

Formas en esta red ($m$ cuentas por lote):

| Capa | Operación | Formas | Parámetros |
|:---|:---|:---|---:|
| 1 | $z^{[1]}=a^{[0]}W^{[1]}+b^{[1]}$ | $(m\times 28)\cdot(28\times 64)\to m\times 64$ | 1 856 |
| 2 | $z^{[2]}=a^{[1]}W^{[2]}+b^{[2]}$ | $(m\times 64)\cdot(64\times 32)\to m\times 32$ | 2 080 |
| 3 | $z^{[3]}=a^{[2]}W^{[3]}+b^{[3]}$ | $(m\times 32)\cdot(32\times 16)\to m\times 16$ | 528 |
| 4 | $z^{[4]}=a^{[3]}W^{[4]}+b^{[4]}$, $p=\sigma(z^{[4]})$ | $(m\times 16)\cdot(16\times 1)\to m\times 1$ | 17 |

En el código (con `dropout` apagado al evaluar): **`src/red_densa_numpy.py:77`** `zl = a[-1] @ self.W[l] + self.b[l]`, **`src/red_densa_numpy.py:80`** `al = np.maximum(zl, 0.0)`, **`src/red_densa_numpy.py:88`** `al = sigmoide(zl)`.

*src/red_densa_numpy.py, líneas 73–90*

```python
  73  def _forward(self, X, entrenando=False):
  74      a, z, mascaras = [X], [], []
  75      n_capas = len(self.W)
  76      for l in range(n_capas):
  77          zl = a[-1] @ self.W[l] + self.b[l]
  78          z.append(zl)
  79          if l < n_capas - 1:                                   # capa oculta: ReLU (+ dropout al entrenar)
  80              al = np.maximum(zl, 0.0)
  81              if entrenando and self.dropout > 0:
  82                  m = (self.rng.random(al.shape) >= self.dropout) / (1.0 - self.dropout)   # dropout invertido
  83                  al = al * m
  84                  mascaras.append(m)
  85              else:
  86                  mascaras.append(None)
  87          else:                                                  # salida: sigmoide
  88              al = sigmoide(zl)
  89          a.append(al)
  90      return a, z, mascaras
```

**Dropout invertido (solo al entrenar).** Tras la ReLU de una capa oculta se multiplica por una máscara $M$ con $M_{ij}\in\{0,\,1/(1-q)\}$, donde $q=0{,}3$ es la probabilidad de apagar la neurona: $a^{[l]} \leftarrow a^{[l]}\odot M$.
El factor $1/(1-q)$ hace que $\mathbb{E}[M_{ij}]=1$, así que **la activación esperada no cambia** y al predecir no hace falta reescalar (por eso se llama *invertido*) — **`src/red_densa_numpy.py:82`** `m = (self.rng.random(al.shape) >= self.dropout) / (1.0 - self.dropout)   # dropout invertido`.

### 3.3 Funciones de activación y sus derivadas

**ReLU:** $f(z)=\max(0,z)$, $f'(z)=\mathbb{1}[z>0]$. Es 0 o 1: no «aplasta» los gradientes. En $z=0$ no es derivable; se toma 0 por convención (**`src/red_densa_numpy.py:119`** `dz = da * (z[l - 1] > 0)                             # derivada de ReLU`).

**Sigmoide:** $\sigma(z)=\dfrac{1}{1+e^{-z}}$. Su derivada se deduce con la regla del cociente:

$$\sigma'(z)=\frac{e^{-z}}{(1+e^{-z})^2}=\frac{1}{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}}=\sigma(z)\,\bigl(1-\sigma(z)\bigr)\le \tfrac14 .$$

**Estabilidad numérica.** Para $z\ll 0$, $e^{-z}$ desborda. La implementación usa $\sigma(z)=1/(1+e^{-z})$ si $z\ge 0$ y $e^{z}/(1+e^{z})$ si $z<0$ (matemáticamente idénticas, ambas con exponentes ≤ 0):

*src/red_densa_numpy.py, líneas 36–43*

```python
  36  def sigmoide(z):
  37      # Versión estable: evita overflow en exp() para valores muy negativos/positivos.
  38      out = np.empty_like(z)
  39      pos = z >= 0
  40      out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
  41      ez = np.exp(z[~pos])
  42      out[~pos] = ez / (1.0 + ez)
  43      return out
```

### 3.4 Función de pérdida

**Entropía cruzada binaria como log-verosimilitud.** Si $y\sim\text{Bernoulli}(p)$, la verosimilitud de un ejemplo es $p^{y}(1-p)^{1-y}$; su logaritmo negativo es

$$\text{BCE}(y,p)=-\bigl[y\ln p+(1-y)\ln(1-p)\bigr].$$

Minimizar la BCE promedio equivale a **maximizar la verosimilitud** del modelo. (Con $y=1$ castiga $-\ln p$: crece sin límite si la red dice $p\to0$ para un fraude.)

**Pérdida total** que minimiza esta red (con pesos de clase y regularización L2):

$$J=\frac{1}{m}\sum_{i=1}^{m} w_i\,\text{BCE}(y_i,p_i)\;+\;\lambda\sum_{l=1}^{L}\bigl\|W^{[l]}\bigr\|_F^{2}.$$

Los sesgos no se penalizan. Para evitar $\ln 0$ se recorta $p\in[10^{-12},\,1-10^{-12}]$.

*src/red_densa_numpy.py, líneas 93–97*

```python
  93  def _perdida_desde_p(self, p, y, pesos):
  94      p = np.clip(p, 1e-12, 1 - 1e-12)
  95      bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
  96      reg = self.l2 * sum(np.sum(w ** 2) for w in self.W)
  97      return float(np.mean(pesos * bce) + reg)
```

- BCE: **`src/red_densa_numpy.py:95`** `bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))`
- L2: **`src/red_densa_numpy.py:96`** `reg = self.l2 * sum(np.sum(w ** 2) for w in self.W)`
- $J$: **`src/red_densa_numpy.py:97`** `return float(np.mean(pesos * bce) + reg)`

**Pesos de clase.** El fraude es la minoría (8.96 % en entrenamiento). Sin pesos, la red ganaría casi todo diciendo «no fraude». Con $w_c = \dfrac{n}{2\,n_c}$ cada clase aporta lo mismo a la pérdida total:
$w_0=0.5492$ y $w_1=5.5814$ — **`src/red_densa_numpy.py:152`** `w_clase = {0: n / (2 * (n - n1)), 1: n / (2 * n1)}          # pesos "balanced"`.

### 3.5 Retropropagación: derivación completa

Queremos $\partial J/\partial W^{[l]}$ y $\partial J/\partial b^{[l]}$ para **todas** las capas. Se aplica la **regla de la cadena** de la salida hacia la entrada, definiendo para cada capa el error

$$\delta^{[l]}\;=\;\frac{\partial J}{\partial z^{[l]}}\qquad(\text{matriz } m\times n_l).$$

**Paso 1 — el error de la capa de salida.** Para el ejemplo $i$ (ignorando por ahora L2, que no depende de $z$), con $p_i=\sigma(z_i^{[L]})$:

$$\frac{\partial J}{\partial p_i}=\frac{w_i}{m}\left(-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\right),\qquad \frac{\partial p_i}{\partial z_i^{[L]}}=p_i(1-p_i).$$

Multiplicando (regla de la cadena):

$$\delta_i^{[L]}=\frac{w_i}{m}\left(-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\right)p_i(1-p_i)=\frac{w_i}{m}\bigl[-y_i(1-p_i)+(1-y_i)\,p_i\bigr]=\boxed{\frac{w_i}{m}\,(p_i-y_i)}$$

La sigmoide y la entropía cruzada se **simplifican**: el error de salida es la diferencia entre lo predicho y lo real, ponderada. Ese es el motivo por el que se emparejan. En el código: **`src/red_densa_numpy.py:111`** `dz = ((a[-1].ravel() - y) * pesos / m).reshape(-1, 1)      # dJ/dz[L]`

**Paso 2 — gradiente de los pesos de una capa.** Como $z^{[l]}_{ik}=\sum_j a^{[l-1]}_{ij}W^{[l]}_{jk}+b^{[l]}_k$, se cumple $\partial z^{[l]}_{ik}/\partial W^{[l]}_{jk}=a^{[l-1]}_{ij}$ y $\partial z^{[l]}_{ik}/\partial b^{[l]}_{k}=1$. Sumando sobre los ejemplos:

$$\frac{\partial J}{\partial W^{[l]}_{jk}}=\sum_{i=1}^{m}a^{[l-1]}_{ij}\,\delta^{[l]}_{ik}+2\lambda W^{[l]}_{jk}\;\;\Longrightarrow\;\;\boxed{\frac{\partial J}{\partial W^{[l]}}=\bigl(a^{[l-1]}\bigr)^{\!\top}\delta^{[l]}+2\lambda W^{[l]}}\qquad
\boxed{\frac{\partial J}{\partial b^{[l]}}=\sum_{i}\delta^{[l]}_{i\cdot}}$$

En el código: **`src/red_densa_numpy.py:113`** `dW[l] = a[l].T @ dz + 2.0 * self.l2 * self.W[l]` y **`src/red_densa_numpy.py:114`** `db[l] = dz.sum(axis=0)`. El término $2\lambda W$ es la derivada de $\lambda\|W\|_F^2$.

**Paso 3 — propagar el error a la capa anterior.** Como $z^{[l]}$ depende de $a^{[l-1]}$ a través de $W^{[l]}$:

$$\frac{\partial J}{\partial a^{[l-1]}}=\delta^{[l]}\,\bigl(W^{[l]}\bigr)^{\!\top}\qquad\Longrightarrow\qquad \delta^{[l-1]}=\frac{\partial J}{\partial a^{[l-1]}}\;\odot\;g'\!\bigl(z^{[l-1]}\bigr).$$

Para ReLU, $g'(z)=\mathbb{1}[z>0]$: **las neuronas inactivas no reciben error** (su gradiente es cero). En el código: **`src/red_densa_numpy.py:116`** `da = dz @ self.W[l].T                                # propaga hacia la capa anterior` y **`src/red_densa_numpy.py:119`** `dz = da * (z[l - 1] > 0)                             # derivada de ReLU`.

**Paso 4 — con dropout.** Si $a^{[l-1]}=\text{ReLU}(z^{[l-1]})\odot M$, entonces $\partial a^{[l-1]}/\partial \text{ReLU}(z^{[l-1]})=M$, así que el error se multiplica también por la máscara: las neuronas apagadas en el paso hacia adelante tampoco reciben gradiente — **`src/red_densa_numpy.py:118`** `da = da * mascaras[l - 1]                        # el dropout también "filtra" el gradiente`. Nótese que `a[l]` ya contiene la máscara, y por eso $\partial J/\partial W^{[l]}$ usa la activación con dropout.

**Algoritmo completo** (lo que ejecuta `gradientes`):

1. Forward: calcular y guardar $z^{[l]}, a^{[l]}$ y las máscaras de cada capa.
2. $\delta^{[L]}=\dfrac{w}{m}\odot(p-y)$.
3. Para $l=L,L-1,\dots,1$: $dW^{[l]}=(a^{[l-1]})^{\top}\delta^{[l]}+2\lambda W^{[l]}$; $db^{[l]}=\sum_i\delta^{[l]}_{i\cdot}$; si $l>1$: $\delta^{[l-1]}=\bigl(\delta^{[l]}W^{[l]\top}\odot M^{[l-1]}\bigr)\odot\mathbb{1}[z^{[l-1]}>0]$.

*src/red_densa_numpy.py, líneas 104–120*

```python
 104  def gradientes(self, X, y, pesos, entrenando=True):
 105      """Devuelve (dW, db) analíticos de J respecto a todos los parámetros."""
 106      m = X.shape[0]
 107      a, z, mascaras = self._forward(X, entrenando)
 108      L = len(self.W)
 109      dW, db = [None] * L, [None] * L
 110  
 111      dz = ((a[-1].ravel() - y) * pesos / m).reshape(-1, 1)      # dJ/dz[L]
 112      for l in range(L - 1, -1, -1):
 113          dW[l] = a[l].T @ dz + 2.0 * self.l2 * self.W[l]
 114          db[l] = dz.sum(axis=0)
 115          if l > 0:
 116              da = dz @ self.W[l].T                                # propaga hacia la capa anterior
 117              if mascaras[l - 1] is not None:
 118                  da = da * mascaras[l - 1]                        # el dropout también "filtra" el gradiente
 119              dz = da * (z[l - 1] > 0)                             # derivada de ReLU
 120      return dW, db
```

**Formas de cada gradiente** (deben coincidir con las de los parámetros): $\delta^{[4]}$: $m\times1$; $dW^{[4]}$: $16\times1$; $\delta^{[3]}$: $m\times16$; $dW^{[3]}$: $32\times16$; $\delta^{[2]}$: $m\times32$; $dW^{[2]}$: $64\times32$; $\delta^{[1]}$: $m\times64$; $dW^{[1]}$: $28\times64$.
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
- **Primer paso:** $\hat m_1=g_1$ y $\hat v_1=g_1^2$, de modo que el paso es $\eta\,g_1/(|g_1|+\varepsilon)\approx\eta\cdot\text{signo}(g_1)$: **cada peso se mueve ≈ $\eta$** sin importar la escala del gradiente. Por eso, en la época 1, la razón $\|\Delta W\|/\|W\|$ promedio de las capas 1 a 4 fue 2.0e-03, 3.1e-03, 2.1e-03, 1.8e-03 (sección 6).

*src/red_densa_numpy.py, líneas 123–131*

```python
 123  def _adam(self, dW, db):
 124      self.t += 1
 125      for l in range(len(self.W)):
 126          for p, g, m, v in ((self.W, dW, self.mW, self.vW), (self.b, db, self.mb, self.vb)):
 127              m[l] = self.b1 * m[l] + (1 - self.b1) * g[l]
 128              v[l] = self.b2 * v[l] + (1 - self.b2) * g[l] ** 2
 129              m_hat = m[l] / (1 - self.b1 ** self.t)               # corrección de sesgo
 130              v_hat = v[l] / (1 - self.b2 ** self.t)
 131              p[l] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
```

- $m$: **`src/red_densa_numpy.py:127`** `m[l] = self.b1 * m[l] + (1 - self.b1) * g[l]`
- $v$: **`src/red_densa_numpy.py:128`** `v[l] = self.b2 * v[l] + (1 - self.b2) * g[l] ** 2`
- sesgo de $m$: **`src/red_densa_numpy.py:129`** `m_hat = m[l] / (1 - self.b1 ** self.t)               # corrección de sesgo`
- sesgo de $v$: **`src/red_densa_numpy.py:130`** `v_hat = v[l] / (1 - self.b2 ** self.t)`
- actualización: **`src/red_densa_numpy.py:131`** `p[l] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)`

*Detalle:* el L2 está **dentro del gradiente** (se suma $2\lambda W$ a $dW$ antes de Adam), no como *weight decay* desacoplado (AdamW); son comportamientos ligeramente distintos.

### 3.7 Inicialización He

Si los pesos son independientes, de media 0 y varianza $\sigma_w^2$, y la entrada de la capa tiene $n_{\text{in}}$ componentes, entonces $\operatorname{Var}(z)=n_{\text{in}}\,\sigma_w^2\,\mathbb{E}[a^2]$. Para $a=\text{ReLU}(z)$ con $z$ simétrico en torno a 0,
$\mathbb{E}[a^2]=\tfrac12\operatorname{Var}(z_{\text{prev}})$. Para que la varianza **no crezca ni se encoja** capa tras capa se exige $n_{\text{in}}\sigma_w^2\cdot\tfrac12=1$, o sea

$$\sigma_w^2=\frac{2}{n_{\text{in}}}\quad\Longrightarrow\quad W\sim\mathcal N\!\bigl(0,\,2/n_{\text{in}}\bigr),\; b=0 .$$

En el código: **`src/red_densa_numpy.py:66`** `self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))`.

### 3.8 Gradientes que se desvanecen y que explotan

Aplicando la regla de la cadena repetidamente, el error de la capa 1 es un producto de matrices:

$$\delta^{[1]}=\left(\cdots\bigl((\delta^{[L]}W^{[L]\top})\odot g'(z^{[L-1]})\bigr)W^{[L-1]\top}\cdots\right)\odot g'(z^{[1]}),\qquad
\bigl\|\delta^{[1]}\bigr\|\le\bigl\|\delta^{[L]}\bigr\|\prod_{l=2}^{L}\bigl\|W^{[l]}\bigr\|\,\bigl\|g'(z^{[l-1]})\bigr\|.$$

- **Desvanecimiento:** con sigmoides $g'\le\tfrac14$, y cada factor encoge el error: con 3 capas ocultas el gradiente llega multiplicado por ≲ $(1/4)^3$ (más si los pesos son < 1). Las primeras capas casi no aprenden.
- **Explosión:** si $\|W\|>1$ de forma sostenida los factores se acumulan y el gradiente crece sin control.
- **Qué hace este proyecto:** ReLU ($g'\in\{0,1\}$, sin saturación), inicialización He (mantiene la escala), L2, Adam (normaliza el paso por la magnitud del gradiente) y parada temprana.
- **Evidencia:** la razón entre la norma del gradiente de la capa 1 y la de la capa de salida al final del entrenamiento es **2.00** (del orden de 1: un desvanecimiento daría un cociente ≪ 1 y una explosión uno ≫ 1) y la fracción de ReLU muertas es 0.0 %, 0.0 %, 0.0 % (sección 6).

### 3.9 Regularización

- **L2** equivale a asumir un *prior* gaussiano sobre los pesos (estimación MAP): empuja los pesos hacia 0 y limita la complejidad.
- **Dropout** entrena, en cada lote, una subred distinta; reduce la co-adaptación entre neuronas.
- **Parada temprana** corta cuando la PR-AUC de validación no mejora durante 15 épocas y **restaura los mejores pesos** (época 66 de 81).

### 3.10 Desbalance y corrección de prevalencia

Con pesos $w_c=n/(2n_c)$, cada clase pesa el 50 % de la pérdida total: el modelo aprende como si **la prevalencia fuera 1/2**. Si $L(x)=P(x\mid y{=}1)/P(x\mid y{=}0)$ es la razón de verosimilitudes, la red estima
las odds $\dfrac{q}{1-q}=L(x)\cdot\dfrac{1/2}{1/2}=L(x)$. Con la prevalencia real $\pi$ del entrenamiento, el teorema de Bayes da las odds reales:

$$\frac{P(y{=}1\mid x)}{P(y{=}0\mid x)}=L(x)\cdot\frac{\pi}{1-\pi}\quad\Longrightarrow\quad \text{odds}_{\text{real}}=\text{odds}_{\text{modelo}}\times\frac{\pi}{1-\pi}.$$

Aquí $\pi=0.0896$ (8.96 %), por lo que el factor es 0.0984. En el código: **`src/motor_riesgo.py:137`** `odds = p / (1 - p) * self.factor_prior`. **Es una corrección de escala global, no una calibración**: si la prevalencia en producción es otra, hay que cambiar $\pi$ o
calibrar con datos reales.

### 3.11 Normalización de las variables

Las variables tienen escalas y colas muy distintas (un saldo de miles frente a un conteo de 3). Se aplica $\tilde x=\operatorname{sign}(x)\ln(1+|x|)$ (**`src/utils.py:26`** `def signed_log(x):`) y luego $x'=(\tilde x-\mu)/\sigma$ con $\mu,\sigma$ **del entrenamiento** (**`src/modelo_red_densa.py:174`** `Xtr = prep.fit_transform(tr[columnas])                 # el escalador se ajusta SOLO con entrenamiento`).
Sin normalizar, los gradientes de las variables de escala grande dominarían y el paso de aprendizaje sería inadecuado para el resto.

### 3.12 *Gradient checking*

Para verificar la retropropagación se compara cada derivada analítica con la **diferencia central**:

$$\frac{\partial J}{\partial\theta}\;\approx\;\frac{J(\theta+\varepsilon)-J(\theta-\varepsilon)}{2\varepsilon},\qquad\text{error relativo}=\frac{|g_{\text{ana}}-g_{\text{num}}|}{\max\bigl(|g_{\text{ana}}|+|g_{\text{num}}|,\,10^{-12}\bigr)}.$$

Por el desarrollo de Taylor, el error de truncamiento de la diferencia central es $O(\varepsilon^2)$ (la diferencia hacia adelante es solo $O(\varepsilon)$); con $\varepsilon\approx10^{-6}$ el error de redondeo domina y es del orden de $10^{-10}$. Criterio habitual: error relativo < $10^{-5}$ ⇒ correcto.
El proyecto lo comprueba de dos maneras:

1. `tests/prueba_retropropagacion.py` verifica **todos** los parámetros de una red pequeña ($h=10^{-5}$) con L2 y pesos de clase activos.
2. `src/diagnostico_entrenamiento.py:95` verifica 20 parámetros al azar de **la red ya entrenada con datos reales** ($\varepsilon=10^{-6}$): error relativo máximo **8.79e-07**, mediana 4.59e-09.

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

con 10 intervalos de igual ancho en $[0,1]$ (**`src/diagnostico_entrenamiento.py:193`** `ece += sel.mean() * abs(y[sel].mean() - q[sel].mean())`): en cada intervalo se compara la probabilidad media predicha con la frecuencia observada de fraude. Es 0 si el puntaje es una probabilidad perfectamente calibrada.

### 3.15 PSI (estabilidad)

$$\text{PSI}=\sum_{k}(a_k-e_k)\,\ln\frac{a_k}{e_k},$$

donde $e_k$ es la proporción de referencia (entrenamiento) en el intervalo $k$ (deciles) y $a_k$ la actual; se recortan a $10^{-4}$ para evitar $\ln 0$ (**`src/motor_riesgo.py:230`** `return float(np.sum((a - e) * np.log(a / e)))`). PSI < 0,10 estable, 0,10–0,25 vigilar, > 0,25 deriva importante.

### 3.16 Explicación local por oclusión

Para una cuenta con logit $\ell(x)=\ln\frac{p}{1-p}$, la «caída» de la variable $j$ es $\ell(x)-\ell(x_{j\to 0})$, donde $x_{j\to0}$ lleva la variable $j$ a su promedio de entrenamiento (0 en el espacio estandarizado) — **`src/motor_riesgo.py:254`** `caidas[:, j] = base - logit(self.modelo.predict_proba(Xo))`.
Una caída positiva grande significa «esta variable empuja el puntaje hacia arriba». Es una **aproximación local de una variable a la vez**; no considera interacciones ni cumple las propiedades de SHAP.

### 3.17 Pruebas estadísticas usadas

| Prueba | Para qué | Idea |
|:---|:---|:---|
| **U de Mann–Whitney** | ¿Difiere la distribución de una variable entre fraude y no fraude? | Compara rangos; no supone normalidad. |
| **δ de Cliff** | Tamaño del efecto | $\Pr(X>Y)-\Pr(X<Y)\in[-1,1]$. |
| **Benjamini–Hochberg** | Corregir 32 pruebas simultáneas | Controla la tasa de falsos descubrimientos. |
| **Wilcoxon por pares** | ¿Gana la red a la logística de forma consistente en las 10 semillas? | Compara las diferencias por semilla con rangos. |
| **IC 95 % (t de Student)** | Incertidumbre de la diferencia media entre semillas | $\bar d\pm t_{0{,}975,\,n-1}\,s/\sqrt n$. |
| **Bootstrap por cuentas** | Incertidumbre debida a la muestra de prueba | 1 000 remuestreos con reemplazo; percentiles 2,5 y 97,5. |
| **McNemar exacto** | ¿Difieren los aciertos de los dos modelos en las mismas cuentas? | Binomial sobre los casos discordantes $b$ y $c$. Supone independencia (aquí dudosa). |

---

## 4. La traza numérica a mano (2 → 2 → 1)

Una red mínima con **2 entradas, 2 neuronas ocultas ReLU y 1 neurona de salida sigmoide**, un solo ejemplo, sin dropout, sin L2 y con descenso de gradiente simple. Todo se puede rehacer con calculadora, y el
generador **la recalcula con NumPy y exige que coincida** con `reportes/ejemplo_didactico.json` antes de escribir este documento. Código: `src/diagnostico_entrenamiento.py:44`.

**Datos:** $x=(1.0, 0.5)$, $y=1$ (es fraude), $\eta=0.10$.

$$W^{[1]}=\begin{pmatrix}0.4 & -0.2\\ 0.3 & 0.8\end{pmatrix},\quad b^{[1]}=(0.1,\,-0.1),\quad W^{[2]}=\begin{pmatrix}0.5\\ -0.6\end{pmatrix},\quad b^{[2]}=0.05$$

### 4.1 Paso hacia adelante

| Cantidad | Cálculo | Resultado |
|:---|:---|---:|
| $z^{[1]}_1$ | 1,0·0,4 + 0,5·0,3 + 0,1 = 0.65 | 0.650000 |
| $z^{[1]}_2$ | 1,0·(−0,2) + 0,5·0,8 + (−0,1) = 0.10 | 0.100000 |
| $a^{[1]}=\text{ReLU}(z^{[1]})$ | ambos > 0, pasan sin cambio | (0.650000, 0.100000) |
| $z^{[2]}$ | 0.65·0,5 + 0.10·(−0,6) + 0,05 = 0.315 | 0.315000 |
| $p=\sigma(z^{[2]})$ | $1/(1+e^{-0.315000})$ | 0.578105 |
| $J=-\ln p$ | porque $y=1$ | 0.547999 |

La red dice 57.8 % para un fraude: no está mal, pero se puede mejorar.

### 4.2 Retropropagación (de la salida a la entrada)

| Cantidad | Fórmula | Resultado |
|:---|:---|---:|
| $\delta^{[2]}=dz^{[2]}$ | $p-y=0.578105-1$ | -0.421895 |
| $dW^{[2]}$ | $(a^{[1]})^{\top}\delta^{[2]}$ | (-0.274232, -0.042189) |
| $db^{[2]}$ | $\delta^{[2]}$ | -0.421895 |
| $da^{[1]}$ | $\delta^{[2]}\,W^{[2]\top}$ | (-0.210947, 0.253137) |
| $\delta^{[1]}=da^{[1]}\odot\mathbb{1}[z^{[1]}>0]$ | ambas ReLU activas ⇒ pasa igual | (-0.210947, 0.253137) |
| $dW^{[1]}=x^{\top}\delta^{[1]}$ | fila 1 ($x_1=1$), fila 2 ($x_2=0{,}5$) | $\begin{pmatrix}-0.210947 & 0.253137\\ -0.105474 & 0.126568\end{pmatrix}$ |
| $db^{[1]}$ | $\delta^{[1]}$ | (-0.210947, 0.253137) |

*Variante para el tablero:* si $z^{[1]}_2$ hubiera sido negativo, $\mathbb{1}[z^{[1]}_2>0]=0$ y la segunda columna de $dW^{[1]}$ y $db^{[1]}_2$ serían 0: **esa neurona no se corrige en este ejemplo** (no participó en la predicción).

### 4.3 Corrección de los pesos: $\theta\leftarrow\theta-\eta\,g$

| Parámetro | Antes | Gradiente | Después |
|:---|---:|---:|---:|
| $W^{[1]}_{11}$ | 0.4 | -0.210947 | 0.421095 |
| $W^{[1]}_{12}$ | -0.2 | 0.253137 | -0.225314 |
| $W^{[1]}_{21}$ | 0.3 | -0.105474 | 0.310547 |
| $W^{[1]}_{22}$ | 0.8 | 0.126568 | 0.787343 |
| $b^{[1]}_1$ | 0.1 | -0.210947 | 0.121095 |
| $b^{[1]}_2$ | -0.1 | 0.253137 | -0.125314 |
| $W^{[2]}_{1}$ | 0.5 | -0.274232 | 0.527423 |
| $W^{[2]}_{2}$ | -0.6 | -0.042189 | -0.595781 |
| $b^{[2]}$ | 0.05 | -0.421895 | 0.092189 |

### 4.4 Comprobación: ¿bajó la pérdida?

Con los pesos nuevos, repitiendo el paso hacia adelante: $p=0.606925$ y $J=0.499351$. La pérdida pasó de 0.547999 a 0.499351 (bajó 0.048648) y la probabilidad de fraude subió de 0.578105 a 0.606925:
**un solo paso de retropropagación + corrección ya mejoró la predicción.** Es exactamente el mismo ciclo que se repite miles de veces con lotes de 256 cuentas.

### 4.5 Verificación numérica y contra el código

| Parámetro | Gradiente analítico | Gradiente numérico (diferencia central, $\varepsilon=10^{-6}$) |
|:---|---:|---:|
| $W^{[1]}_{11}$ | -0.21094738 | -0.21094738 |
| $W^{[1]}_{22}$ | 0.12656843 | 0.12656843 |

Los gradientes de esta mini-traza **coinciden con los que devuelve `RedDensaNumpy.gradientes`** sobre la misma red: sí. Y el laboratorio XOR de la interfaz (pestaña *Laboratorio XOR*) muestra estas mismas filas
para una red que aprende XOR en el navegador.

El bloque del código que genera esta traza:

*src/diagnostico_entrenamiento.py, líneas 52–70*

```python
  52  # forward
  53  z1 = x @ W1 + b1
  54  a1 = np.maximum(z1, 0)
  55  z2 = a1 @ W2 + b2
  56  p = float(sigmoide(z2)[0])
  57  perdida = -(y * np.log(p) + (1 - y) * np.log(1 - p))
  58  
  59  # backward (regla de la cadena)
  60  dz2 = np.array([p - y])                       # dJ/dz2: sigmoide + entropía cruzada se simplifican
  61  dW2 = np.outer(a1, dz2); db2 = dz2
  62  da1 = dz2 @ W2.T
  63  dz1 = da1 * (z1 > 0)                          # derivada de ReLU: 1 si z>0, 0 si no
  64  dW1 = np.outer(x, dz1); db1 = dz1
  65  
  66  # actualización por descenso de gradiente simple
  67  W1n, b1n, W2n, b2n = W1 - lr * dW1, b1 - lr * db1, W2 - lr * dW2, b2 - lr * db2
  68  z1n = x @ W1n + b1n
  69  pn = float(sigmoide(np.maximum(z1n, 0) @ W2n + b2n)[0])
  70  perdida_n = -np.log(pn)
```

---

## 5. El código, bloque por bloque

Cada subsección sigue el mismo guion: **qué hace**, **cómo está construido** (con la línea exacta), **decisiones de diseño**, **cómo se prueba** y **la pregunta que puede hacer el profesor**.
Las referencias `archivo:línea` se calcularon sobre el código real al generar este documento.

### 5.1 `config.py` y `utils.py`: lo compartido

**Qué hace.** `config.py` centraliza rutas, escenarios (`src/config.py:14`), la semilla única (`src/config.py:21`), las columnas que **nunca** entran al modelo (`src/config.py:31`) y las **variables de fuga** (`src/config.py:26`).
`utils.py` guarda/lee tablas en Parquet con copia CSV (`src/utils.py:8`, `src/utils.py:18`) y limpia valores no JSON (`src/utils.py:32`). `signed_log` está en `src/utils.py:26`.

**Decisión de diseño.** Una sola semilla (`SEMILLA = 42`) gobierna partición, inicialización y mezcla de lotes: es lo que hace reproducible todo el pipeline.

### 5.2 `bronce_ingesta.py`: copia inmutable con linaje

**Qué hace.** Localiza `nodes.csv` y `transactions.csv` de cada escenario dentro del ZIP o la carpeta de AMLSim **por el nombre del escenario** (`src/bronce_ingesta.py:71`, `src/bronce_ingesta.py:110`, `src/bronce_ingesta.py:133`), así funciona aunque IBM reorganice `sample/`.
Si no se da `--origen`, intenta descargar el repositorio (`src/bronce_ingesta.py:139`); si falla, explica cómo hacerlo a mano.

**Cómo está construido.**

- `src/bronce_ingesta.py:37`: huella SHA-256 de los bytes. Es la «cédula» de cada archivo.
- `src/bronce_ingesta.py:151`: **escritura inmutable.** Si el destino existe con la misma huella, no hace nada (`src/bronce_ingesta.py:154`); si existe con otra huella, **se detiene** (`src/bronce_ingesta.py:156`) salvo que se use `--forzar`. Bronce nunca se edita.
- `src/bronce_ingesta.py:185`: el manifiesto (`_manifiesto_bronce.json`) guarda origen, fecha, bytes, filas y SHA-256 de cada archivo (`src/bronce_ingesta.py:196`). Es el **linaje**: permite demostrar que Plata partió de estos bytes.

**Decisión.** Copiar byte a byte (sin pasar por pandas) garantiza que Bronce no cambia tipos ni formato. El tipado es responsabilidad de Plata.

**Pregunta probable:** *«¿Por qué guardar una copia si ya tiene el ZIP?»* — Porque el manifiesto con SHA-256 prueba que los datos usados son los de la fuente, y porque Bronce deja una capa estable aunque la fuente cambie.

### 5.3 `plata_limpieza.py`: reglas, cuarentena y contrato de datos

**Qué hace.** Lee Bronce **como texto** (`src/plata_limpieza.py:135`: el tipado es de Plata), aplica reglas y publica tablas limpias + cuarentena + reporte de calidad.

**Cómo está construido.**

*src/plata_limpieza.py, líneas 24–30*

```python
  24  def aislar(df, mascara, regla, motivo, cuarentena, conteos):
  25      """Manda a cuarentena las filas de `mascara`, registra el conteo y devuelve el resto."""
  26      mascara = mascara.fillna(False).astype(bool)
  27      conteos[regla] = int(mascara.sum())
  28      if mascara.any():
  29          cuarentena.append(df[mascara].assign(regla=regla, motivo=motivo))
  30      return df[~mascara]
```

`aislar` es el corazón: dada una máscara, **cuenta** los registros (para el reporte), **los guarda en cuarentena con la regla y el motivo** y devuelve el resto. Nada se borra en silencio.

- Cuentas (`src/plata_limpieza.py:33`): C1 nulos/no numéricos, C2 dominio, C3 llave repetida → **cuarentena**; C4 el centinela −1 de `fraudStep` se convierte en nulo real (`src/plata_limpieza.py:51`); C5 una cuenta no fraudulenta con paso de fraude se corrige.
- Transacciones (`src/plata_limpieza.py:64`): T1–T4 a cuarentena; **T5** colapsa duplicados exactos (`src/plata_limpieza.py:88`) pero **conserva el conteo** en `n_registros_origen` (`src/plata_limpieza.py:86`), de modo que `Σ n_registros_origen = Bronce − cuarentena` (conciliación R, `src/plata_limpieza.py:123`).
- `src/plata_limpieza.py:98`: **contrato de datos**, 22 verificaciones; incluye integridad referencial por escenario (`src/plata_limpieza.py:119`).
- Si alguna validación falla, el proceso **termina con error** y no publica Plata (`src/plata_limpieza.py:168`).

**Decisión.** T5 no borra: colapsa y cuenta. En estos datos el 100.0 % de las transacciones duplicadas sale de una cuenta fraudulenta, así que el conteo se conserva, pero como variable de fuga (`n_duplicados_colapsados`), para medir su efecto.

**Cómo se prueba.** `tests/prueba_reglas_plata.py` **siembra errores a propósito** y comprueba que cada regla aísla exactamente lo esperado (el dataset oficial viene casi limpio, así que varias reglas no tienen casos reales: la prueba demuestra que funcionan).

**Pregunta probable:** *«Su Plata casi no rechazó nada: ¿cómo sé que las reglas funcionan?»* — Por la prueba que las dispara con datos sucios sembrados, y porque el embudo y las 22 validaciones cuadran fila a fila.

### 5.4 `oro_variables.py`: las variables de cada cuenta

**Qué hace.** `src/oro_variables.py:23` convierte las transacciones de un escenario en una fila por cuenta con 33 variables. Agrega **por cuenta y por escenario** (los `cuenta_id` se repiten entre escenarios: son simulaciones distintas).

**Cómo está construido (cinco bloques):**

1. **Envíos y recepciones** (`src/oro_variables.py:27`): conteo, suma, media, máximo, mínimo y **contrapartes distintas** (`nunique`) = fan-out / fan-in.
2. **Vista larga** (`src/oro_variables.py:39`): cada transacción cuenta para sus dos cuentas; de ahí `n_tx`, días activos, primer y último paso.
3. **Ráfagas normalizadas** (`src/oro_variables.py:50`): para cada cuenta y día, qué fracción del total de transacciones del día representa. La actividad global de la red no es estacionaria, así que una cuenta con 5 transacciones en un día quieto no es igual a 5 en un día pico.
4. **Grafo con álgebra lineal:**

*src/oro_variables.py, líneas 62–71*

```python
  62  pos = pd.Series(np.arange(len(X)), index=X.index)
  63  o = pos.loc[tx["cuenta_origen"]].to_numpy()
  64  d = pos.loc[tx["cuenta_destino"]].to_numpy()
  65  A = sparse.csr_matrix((np.ones(len(o)), (o, d)), shape=(len(X), len(X)))
  66  A.data[:] = 1.0                                   # adyacencia binaria (existe / no existe arista)
  67  A2 = A @ A
  68  # diag(A^k)[i] = número de caminos cerrados de longitud k que pasan por i (ciclos de k saltos)
  69  X["ciclos_2"] = np.asarray(A.multiply(A.T).sum(axis=1)).ravel()    # ida y vuelta
  70  X["ciclos_3"] = np.asarray(A2.multiply(A.T).sum(axis=1)).ravel()
  71  X["ciclos_4"] = np.asarray(A2.multiply(A2.T).sum(axis=1)).ravel()
```

   Con la adyacencia binaria $A$ (`src/oro_variables.py:65`), $(A^2)_{ij}$ cuenta los caminos de 2 saltos de $i$ a $j$. Multiplicar elemento a elemento por $A^{\top}$ (el arco $j\to i$ que cierra el camino) y sumar por filas da, para cada cuenta $i$,
   el número de ciclos que pasan por ella: **ciclos_2** (`src/oro_variables.py:69`), **ciclos_3** (`src/oro_variables.py:70`) y **ciclos_4** (`src/oro_variables.py:71`). *Matiz honesto:* como no hay autotransferencias (la regla T4 las saca), `ciclos_3` cuenta ciclos de 3 cuentas reales;
   `ciclos_4` cuenta caminos cerrados de 4 saltos y puede incluir recorridos degenerados (ida y vuelta repetida), así que es un **indicador de ciclicidad**, no un conteo exacto de ciclos simples.
5. **Derivadas** (`src/oro_variables.py:79` y siguientes): razones y diversidad. `diversidad_origen` = contrapartes de origen / recepciones ≈ 1 cuando cada recepción viene de una cuenta distinta (pitufeo). Primer/último paso se dividen por el máximo de la ventana (`src/oro_variables.py:83`).

**Decisión crítica.** Ninguna variable usa `paso_fraude` ni la etiqueta de otras cuentas: eso sería **fuga de información**. Las variables que delatan artefactos del simulador se separan en `FEATURES_FUGA`.

**Pregunta probable:** *«¿Por qué esas variables y no las transacciones crudas?»* — Porque la etiqueta es de **cuenta** y el patrón (muchas contrapartes, ciclos) solo existe al agregar; una transacción aislada no es sospechosa por sí sola.

### 5.5 `red_densa_numpy.py`: la red, línea por línea

Este es el archivo central. Contiene la clase `src/red_densa_numpy.py:50` y no usa ninguna librería de redes neuronales: solo NumPy (y scikit-learn únicamente para calcular la PR-AUC de validación).

#### 5.5.1 Construcción e inicialización

- **`src/red_densa_numpy.py:53`** `self.tamanos = [n_entradas, *capas, 1]` — la arquitectura como lista: `[n_entradas, 64, 32, 16, 1]`.
- **`src/red_densa_numpy.py:58`** `self.rng = np.random.default_rng(semilla)` — **un solo generador** aleatorio con semilla: inicialización, máscaras de dropout y mezcla de lotes salen de él. Por eso el entrenamiento es reproducible.
- **`src/red_densa_numpy.py:66`** `self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))` — inicialización **He**: $W\sim\mathcal N(0,2/n_{\text{in}})$ (sección 3.7).
- **`src/red_densa_numpy.py:67`** `self.b.append(np.zeros(fan_out))` — sesgos en 0.
- **`src/red_densa_numpy.py:68`** `self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]` — estado de Adam: $m$ y $v$ de cada peso y sesgo, en 0 (los de sesgos en la línea siguiente).

#### 5.5.2 Paso hacia adelante

- **`src/red_densa_numpy.py:77`** `zl = a[-1] @ self.W[l] + self.b[l]` — preactivación $z^{[l]}=a^{[l-1]}W^{[l]}+b^{[l]}$ (multiplicación de matrices).
- **`src/red_densa_numpy.py:79`** `if l < n_capas - 1:                                   # capa oculta: ReLU (+ dropout al entrenar)` — capa oculta.
- **`src/red_densa_numpy.py:80`** `al = np.maximum(zl, 0.0)` — ReLU.
- **`src/red_densa_numpy.py:81`** `if entrenando and self.dropout > 0:` — el dropout solo existe al entrenar.
- **`src/red_densa_numpy.py:82`** `m = (self.rng.random(al.shape) >= self.dropout) / (1.0 - self.dropout)   # dropout invertido` — máscara de Bernoulli escalada por $1/(1-q)$ (dropout **invertido**).
- **`src/red_densa_numpy.py:83`** `al = al * m` — se aplica a la activación.
- **`src/red_densa_numpy.py:88`** `al = sigmoide(zl)` — la última capa usa la sigmoide, no ReLU.

Se devuelven **todas** las $a$, $z$ y máscaras porque la retropropagación las necesita.

#### 5.5.3 Pérdida

- **`src/red_densa_numpy.py:94`** `p = np.clip(p, 1e-12, 1 - 1e-12)` — recorta $p$ para evitar $\ln 0$.
- **`src/red_densa_numpy.py:95`** `bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))` — entropía cruzada por cuenta.
- **`src/red_densa_numpy.py:96`** `reg = self.l2 * sum(np.sum(w ** 2) for w in self.W)` — $\lambda\sum\|W\|^2$ (solo pesos).
- **`src/red_densa_numpy.py:97`** `return float(np.mean(pesos * bce) + reg)` — media ponderada + regularización: la $J$ de la sección 3.4.
- **`src/red_densa_numpy.py:99`** `def perdida(self, X, y, pesos, entrenando=False):` — versión que primero hace el forward (se usa en el *gradient checking*).

#### 5.5.4 Retropropagación

- **`src/red_densa_numpy.py:107`** `a, z, mascaras = self._forward(X, entrenando)` — primero un forward **con dropout** (si `entrenando=True`) para guardar $a$, $z$ y máscaras.
- **`src/red_densa_numpy.py:111`** `dz = ((a[-1].ravel() - y) * pesos / m).reshape(-1, 1)      # dJ/dz[L]` — **$\delta^{[L]}=(w/m)(p-y)$**: la derivada simplificada de la sección 3.5.
- **`src/red_densa_numpy.py:112`** `for l in range(L - 1, -1, -1):` — de la última capa a la primera.
- **`src/red_densa_numpy.py:113`** `dW[l] = a[l].T @ dz + 2.0 * self.l2 * self.W[l]` — $dW=a^{\top}\delta+2\lambda W$.
- **`src/red_densa_numpy.py:114`** `db[l] = dz.sum(axis=0)` — $db=\sum\delta$.
- **`src/red_densa_numpy.py:116`** `da = dz @ self.W[l].T                                # propaga hacia la capa anterior` — propagar el error: $\delta\,W^{\top}$.
- **`src/red_densa_numpy.py:118`** `da = da * mascaras[l - 1]                        # el dropout también "filtra" el gradiente` — el dropout también filtra el gradiente.
- **`src/red_densa_numpy.py:119`** `dz = da * (z[l - 1] > 0)                             # derivada de ReLU` — derivada de la ReLU: pasa solo donde $z>0$.

#### 5.5.5 Adam

- **`src/red_densa_numpy.py:124`** `self.t += 1` — contador de pasos $t$ (para la corrección de sesgo).
- **`src/red_densa_numpy.py:127`** `m[l] = self.b1 * m[l] + (1 - self.b1) * g[l]`, **`src/red_densa_numpy.py:128`** `v[l] = self.b2 * v[l] + (1 - self.b2) * g[l] ** 2` — promedios móviles de $g$ y $g^2$.
- **`src/red_densa_numpy.py:129`** `m_hat = m[l] / (1 - self.b1 ** self.t)               # corrección de sesgo`, **`src/red_densa_numpy.py:130`** `v_hat = v[l] / (1 - self.b2 ** self.t)` — corrección de sesgo.
- **`src/red_densa_numpy.py:131`** `p[l] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)` — actualización del parámetro: $\theta\leftarrow\theta-\eta\,\hat m/(\sqrt{\hat v}+\varepsilon)$.

#### 5.5.6 El bucle de entrenamiento (`fit`)

- **`src/red_densa_numpy.py:152`** `w_clase = {0: n / (2 * (n - n1)), 1: n / (2 * n1)}          # pesos "balanced"` — pesos «balanced» $n/(2n_c)$.
- **`src/red_densa_numpy.py:166`** `orden = self.rng.permutation(n)` — **orden aleatorio** de las cuentas en cada época.
- **`src/red_densa_numpy.py:169`** `idx = orden[i:i + self.batch]` — el siguiente mini-lote de 256 cuentas.
- **`src/red_densa_numpy.py:170`** `dW, db = self.gradientes(Xtr[idx], ytr[idx], pesos[idx], entrenando=True)` — retropropagación **sobre ese lote**.
- **`src/red_densa_numpy.py:173`** `normas.append([_norma(g) for g in dW])` — se registra la norma del gradiente de cada capa (evidencia de gradientes sanos).
- **`src/red_densa_numpy.py:172`** `antes = [w.copy() for w in self.W]` y **`src/red_densa_numpy.py:176`** `razones.append([_norma(w - a) / (_norma(a) + 1e-12) for w, a in zip(self.W, antes)])` — se guardan los pesos antes y se mide $\|\Delta W\|/\|W\|$ (tamaño relativo del paso).
- **`src/red_densa_numpy.py:174`** `self._adam(dW, db)` — **corrección de los pesos**.

*src/red_densa_numpy.py, líneas 165–174*

```python
 165  for epoca in range(self.epocas):
 166      orden = self.rng.permutation(n)
 167      normas, razones = [], []
 168      for i in range(0, n, self.batch):
 169          idx = orden[i:i + self.batch]
 170          dW, db = self.gradientes(Xtr[idx], ytr[idx], pesos[idx], entrenando=True)
 171          if detalle:
 172              antes = [w.copy() for w in self.W]
 173              normas.append([_norma(g) for g in dW])
 174          self._adam(dW, db)
```

Al terminar cada época:

- **`src/red_densa_numpy.py:178`** `a_va, z_va, _ = self._forward(Xva, entrenando=False)` — se evalúa la validación **sin dropout**.
- **`src/red_densa_numpy.py:180`** `pr = average_precision_score(yva, p_va)` — PR-AUC de validación: el criterio de parada.
- **`src/red_densa_numpy.py:185`** `h["perdida_entrenamiento"].append(self._perdida_desde_p(p_tr, ytr, pesos))` — pérdida de entrenamiento de la época (también sin dropout, para que sea comparable con la de validación).
- **`src/red_densa_numpy.py:199`** `h["fraccion_relu_muertas"].append([float(np.mean((zl > 0).sum(axis=0) == 0)) for zl in z_va[:-1]])` — fracción de neuronas ReLU que no se activan con ningún ejemplo de validación.

*src/red_densa_numpy.py, líneas 202–215*

```python
 202      es_mejor = pr > mejor + 1e-6
 203      if es_mejor:
 204          mejor, sin_mejora, self.mejor_epoca = pr, 0, epoca + 1
 205          mejor_pesos = ([w.copy() for w in self.W], [b.copy() for b in self.b])
 206      else:
 207          sin_mejora += 1
 208      if self.verbose and detalle and (epoca == 0 or (epoca + 1) % self.verbose == 0 or es_mejor and epoca < 3):
 209          self._imprimir_epoca(epoca + 1, es_mejor)
 210      if not es_mejor and sin_mejora >= self.paciencia:
 211          if self.verbose:
 212              print(f"  parada temprana: {self.paciencia} épocas sin mejorar PR-AUC de validación (época {epoca + 1})")
 213          break                                                # parada temprana
 214  if mejor_pesos is not None:                                  # restaurar los mejores pesos
 215      self.W, self.b = mejor_pesos
```

- **`src/red_densa_numpy.py:202`** `es_mejor = pr > mejor + 1e-6` — ¿mejoró la PR-AUC?
- **`src/red_densa_numpy.py:205`** `mejor_pesos = ([w.copy() for w in self.W], [b.copy() for b in self.b])` — si mejoró, **copia** los pesos (no una referencia).
- **`src/red_densa_numpy.py:210`** `if not es_mejor and sin_mejora >= self.paciencia:` — tras `paciencia` épocas sin mejora, parar.
- **`src/red_densa_numpy.py:215`** `self.W, self.b = mejor_pesos` — **restaurar los mejores pesos**: el modelo guardado es el de la época 66, no el de la última.

**Observación importante:** el detalle de diagnóstico (`detalle=True`) solo **mira**; no consume números aleatorios. La trayectoria es idéntica con o sin él. Está documentado en `fit` y lo comprueba el diagnóstico de reproducibilidad.

#### 5.5.7 Inspección, guardado y carga

- **`src/red_densa_numpy.py:235`** `def traza(self, x):` — calcula $z$ y $a$ de cada capa para **una** cuenta (lo usa la auditoría interna de la interfaz).
- **`src/red_densa_numpy.py:230`** `def predict_proba(self, X):` — probabilidades sin dropout.
- `src/red_densa_numpy.py:252` y `src/red_densa_numpy.py:257` — se guardan solo $W$ y $b$ en `.npz`; **`src/red_densa_numpy.py:262`** `red = cls(W[0].shape[0], capas=tuple(w.shape[1] for w in W[:-1]), dropout=0.0)` recrea la red con dropout 0 lista para predecir. El motor verifica el SHA-256 de este archivo antes de cargarlo.

**Cómo se prueba.** `tests/prueba_retropropagacion.py`: *gradient checking* de todos los parámetros, que la pérdida baje, que la red aprenda XOR y que la misma semilla dé el mismo resultado.

**Preguntas probables:** *«¿Por qué `dz = (p − y) · w / m` y no solo `p − y`?»* — Por el promedio sobre el lote ($1/m$) y el peso de clase $w_i$; la derivación está en la sección 3.5. *«¿Por qué copia los pesos en vez de guardar la referencia?»* — Porque `W` se modifica en el sitio (`-=`);
sin copia, «el mejor» sería siempre el último.

### 5.6 `modelo_red_densa.py`: el experimento completo

**Qué hace.** Orquesta: partición, normalización, entrenar **red densa y logística**, calcular métricas en validación y en escenarios de prueba, guardar el modelo y sus metadatos, y dibujar curvas.

**Cómo está construido.**

*src/modelo_red_densa.py, líneas 171–179*

```python
 171  tr, va = train_test_split(entrenamiento, test_size=0.2, stratify=entrenamiento["es_fraude"],
 172                            random_state=semilla)
 173  prep = Pipeline([("log", FunctionTransformer(signed_log)), ("escala", StandardScaler())])
 174  Xtr = prep.fit_transform(tr[columnas])                 # el escalador se ajusta SOLO con entrenamiento
 175  ytr = tr["es_fraude"].to_numpy()
 176  Xva, yva = prep.transform(va[columnas]), va["es_fraude"].to_numpy()
 177  conjuntos = {"validacion_interna": (Xva, yva)}
 178  for e, g in pruebas.items():
 179      conjuntos[f"prueba_{e}"] = (prep.transform(g[columnas]), g["es_fraude"].to_numpy())
```

- **`src/modelo_red_densa.py:171`** `tr, va = train_test_split(entrenamiento, test_size=0.2, stratify=entrenamiento["es_fraude"],` — validación estratificada del 20 % **dentro** del escenario de entrenamiento; los otros dos escenarios son prueba pura.
- **`src/modelo_red_densa.py:173`** `prep = Pipeline([("log", FunctionTransformer(signed_log)), ("escala", StandardScaler())])` y **`src/modelo_red_densa.py:174`** `Xtr = prep.fit_transform(tr[columnas])                 # el escalador se ajusta SOLO con entrenamiento` — `signed_log` + `StandardScaler`, **ajustado solo con entrenamiento**.
- **`src/modelo_red_densa.py:179`** `conjuntos[f"prueba_{e}"] = (prep.transform(g[columnas]), g["es_fraude"].to_numpy())` — los escenarios de prueba solo se **transforman**.
- **`src/modelo_red_densa.py:182`** `modelos = {"logistica": Logistica(),` — la logística y la red se entrenan con los mismos datos y se evalúan con las mismas métricas (`src/modelo_red_densa.py:133`).
- **`src/modelo_red_densa.py:191`** `umbral = umbral_f1(yva, modelo.predict_proba(Xva))` — **el umbral se elige en validación** (máximo F1, `src/modelo_red_densa.py:127`), no en prueba: si se eligiera en prueba, la evaluación sería optimista.
- `src/modelo_red_densa.py:48` y `src/modelo_red_densa.py:89` — los otros backends (Keras añade *BatchNormalization*; scikit-learn sobremuestrea porque su MLP no admite pesos de clase).
- `src/modelo_red_densa.py:148` — importancia por permutación.
- `src/modelo_red_densa.py:234` — ficha del modelo: versión, SHA-256, columnas, umbral ALTO (`src/modelo_red_densa.py:191`), umbral MEDIO = percentil 80 de validación (`src/modelo_red_densa.py:252`), **factor de prevalencia** (`src/modelo_red_densa.py:258`) y distribuciones de referencia para el PSI (`src/modelo_red_densa.py:262`).
- `src/modelo_red_densa.py:284` — el mismo experimento **con y sin** variables de fuga; solo el segundo se guarda como modelo desplegado (`src/modelo_red_densa.py:300`).

**Decisión.** El umbral ALTO sale del F1 en validación; el MEDIO es un percentil porque su propósito es operativo (capacidad de revisión), no estadístico.

**Pregunta probable:** *«¿No hay fuga entre validación y entrenamiento?»* — El escalador se ajusta solo con entrenamiento, la validación solo se transforma, y las pruebas son **otras simulaciones**, no cuentas del mismo escenario.

### 5.7 `diagnostico_entrenamiento.py`: la evidencia del entrenamiento

**Qué hace.** Reentrena el modelo desplegado con la **misma semilla y partición** (`src/diagnostico_entrenamiento.py:308`) y documenta todo lo que un profesor querría ver: log por época (`src/diagnostico_entrenamiento.py:324`), normalización (`src/diagnostico_entrenamiento.py:117`),
reproducibilidad frente al `.npz` guardado (`src/diagnostico_entrenamiento.py:134`), *gradient checking* con datos reales (`src/diagnostico_entrenamiento.py:95`), métricas por umbral (`src/diagnostico_entrenamiento.py:147`), barrido de umbral (`src/diagnostico_entrenamiento.py:159`), curvas ROC/PR (`src/diagnostico_entrenamiento.py:168`),
calibración (`src/diagnostico_entrenamiento.py:182`) y la mini-traza 2→2→1 (`src/diagnostico_entrenamiento.py:44`).

**Decisión.** Si el reentrenamiento no reproduce los pesos guardados, lo dice (no lo oculta). Aplica solo al backend NumPy, el único con retropropagación visible.

### 5.8 `pruebas_estadisticas.py`: ¿es real la diferencia?

| Función | Qué hace |
|:---|:---|
| `src/pruebas_estadisticas.py:51` | Mann–Whitney, KS, δ de Cliff (`src/pruebas_estadisticas.py:34`) y Benjamini–Hochberg (`src/pruebas_estadisticas.py:39`) por variable. |
| `src/pruebas_estadisticas.py:84` | Entrena red y logística con 10 semillas (con y sin fuga). |
| `src/pruebas_estadisticas.py:110` | Media, desviación, IC 95 % t de Student (`src/pruebas_estadisticas.py:102`) y Wilcoxon por pares. |
| `src/pruebas_estadisticas.py:153` | Bootstrap por cuentas (1 000) de PR-AUC y recall@top 5 % y de su diferencia. |
| `src/pruebas_estadisticas.py:183` | McNemar exacto sobre los aciertos de cada modelo **en su propio umbral** (el que maximiza F1 en validación). |
| `src/pruebas_estadisticas.py:200` | Brier, ECE y tabla de confiabilidad. |

**Cuidado.** Las cuentas forman una red: McNemar (y cualquier prueba que suponga independencia) es **optimista**. Está dicho en el informe y en la interfaz.

### 5.9 `estadisticas_etapas.py`: estadísticas de Bronce, Plata y Oro

`src/estadisticas_etapas.py:99` perfila cada columna cruda (nulos, no numéricos, únicos, rangos, centinela −1, autotransferencias, duplicados, montos < 100); `src/estadisticas_etapas.py:147` mide el embudo y cuánto aísla cada regla;
`src/estadisticas_etapas.py:182` calcula descriptivas, asimetría, correlación de Spearman, VIF, PSI entre escenarios y prevalencias. Auxiliares: `src/estadisticas_etapas.py:43` (descriptivas), `src/estadisticas_etapas.py:55` (PSI) y `src/estadisticas_etapas.py:80` (perfil de una columna).
Deja `etapas_resumen.json`, varios CSV y las figuras `etapa_*.png`; la interfaz y esta documentación leen ese JSON. `tests/prueba_etapas.py` concilia esos números con los archivos reales.

### 5.10 `motor_riesgo.py`: el motor que se integra

**Qué hace.** Es la pieza que usa el negocio: recibe cuentas y transacciones **sin etiqueta** y devuelve puntaje, nivel y razones. Clase `src/motor_riesgo.py:56`.

**Cómo está construido.**

- **Integridad** (`src/motor_riesgo.py:62`, `src/motor_riesgo.py:63`): calcula el SHA-256 del archivo de pesos y se niega a cargarlo si no coincide con `metadatos.json`.
- **Calidad de entrada** (`src/motor_riesgo.py:98`): mismas reglas de Plata (T1–T5) aplicadas a datos nuevos; lo inválido **no se puntúa y queda en el informe**.

*src/motor_riesgo.py, líneas 116–119*

```python
 116  t = t.dropna(subset=["cuenta_origen", "cuenta_destino", "monto", "paso"])                       # T1
 117  t = t[(t["monto"] > 0) & (t["paso"] >= 1)]                                                       # T2
 118  t = t[t["cuenta_origen"].isin(c["cuenta_id"]) & t["cuenta_destino"].isin(c["cuenta_id"])]        # T3
 119  t = t[t["cuenta_origen"] != t["cuenta_destino"]]                                                 # T4
```

- **Cadena de puntuación** (`src/motor_riesgo.py:140`):

*src/motor_riesgo.py, líneas 140–149*

```python
 140  def _calcular(self, cuentas, transacciones, inicio_ventana):
 141      """Calidad de entrada -> variables Oro -> normalización -> red. Devuelve todo lo intermedio."""
 142      c, t, informe = self._validar(cuentas, transacciones, inicio_ventana)
 143      if c.empty:
 144          raise ValueError("Ninguna cuenta válida para puntuar.")
 145      base = c.assign(escenario="produccion", es_fraude=0)        # es_fraude es solo un marcador de formato
 146      oro = variables_escenario(base, t)
 147      X = self.prep.transform(oro[self.columnas])
 148      p = self.modelo.predict_proba(X)
 149      return c, t, informe, oro, X, p
```

  Reutiliza **la misma** función de Oro que el entrenamiento (`src/motor_riesgo.py:146`), el mismo escalador (`src/motor_riesgo.py:147`) y la red (`src/motor_riesgo.py:148`): así se evita el **sesgo entrenamiento/producción** (que las variables se calculen distinto).
- **Niveles** (`src/motor_riesgo.py:151`): ALTO si $p\ge$ umbral alto, MEDIO si $p\ge$ umbral medio, BAJO en otro caso.
- **Probabilidad ajustada** (`src/motor_riesgo.py:130`): corrección de prevalencia (sección 3.10).
- **`puntuar`** (`src/motor_riesgo.py:154`): ordena por puntaje, agrega ranking, razones (`src/motor_riesgo.py:257`) y el reporte de deriva (`src/motor_riesgo.py:232`, con PSI `src/motor_riesgo.py:225`). Marca las cuentas **sin transacciones** (`src/motor_riesgo.py:160`) y advierte si la ventana difiere de la de entrenamiento (`src/motor_riesgo.py:171`).
- **`auditar`** (`src/motor_riesgo.py:178`): para UNA cuenta devuelve cada variable en tres versiones (cruda, log, estandarizada), la traza de cada capa (`src/motor_riesgo.py:198`), las contribuciones de la neurona de salida (`src/motor_riesgo.py:205`) y la explicación por oclusión (`src/motor_riesgo.py:246`).

**Pregunta probable:** *«¿Qué garantiza que lo que se evalúa en producción es lo mismo que se entrenó?»* — Mismo código de variables (`variables_escenario`), mismo escalador guardado, mismo archivo de pesos verificado por SHA-256, y una prueba de integración que compara los puntajes del motor con los del pipeline.

### 5.11 `simulador.py`: de parámetros a transacciones reales

**Qué hace.** La red no ve «una transacción»: ve el comportamiento de una cuenta. El simulador convierte parámetros legibles (cuántos remitentes, cuánto, en cuántos días, largo del ciclo) en **transacciones explícitas**, las inyecta en un escenario real de AMLSim sin etiquetas (`src/simulador.py:40`) y deja que el **motor completo** haga el cálculo.

*src/simulador.py, líneas 106–118*

```python
 106  for _ in range(p["n_remitentes"]):                       # recepciones (fan-in)
 107      r = contraparte()
 108      for _ in range(p["tx_por_remitente"]):
 109          filas.append((r, ID_OBJETIVO, monto(p["monto_recibido"]), dia()))
 110  for _ in range(p["n_destinatarios"]):                    # envíos (fan-out)
 111      d = contraparte()
 112      for _ in range(p["tx_por_destinatario"]):
 113          filas.append((ID_OBJETIVO, d, monto(p["monto_enviado"]), dia()))
 114  k = p["largo_ciclo"]
 115  if k >= 2:                                               # ciclo: objetivo -> c1 -> ... -> c(k-1) -> objetivo
 116      nodos = [ID_OBJETIVO] + [contraparte() for _ in range(k - 1)]
 117      for j in range(k):
 118          filas.append((nodos[j], nodos[(j + 1) % k], monto(p["monto_ciclo"]), min(d0 + j, ventana)))
```

- `src/simulador.py:22` define los 11 parámetros con sus límites; `src/simulador.py:55` los recorta a su rango (`src/simulador.py:76`): una entrada fuera de rango se **corrige y se avisa**, no falla.
- `src/simulador.py:83`: las recepciones son `n_remitentes × tx_por_remitente`, los envíos `n_destinatarios × tx_por_destinatario`, y el ciclo de largo $k$ añade $k$ transferencias. Se pueden contar a mano (y la prueba lo verifica).
- `src/simulador.py:186`: **los casos de demostración se calculan con los datos y se verifican con el motor** (no están escritos a mano). «Sospechoso» se escala hasta que el motor lo puntúa ALTO (`src/simulador.py:169`); «normal» se toma de una cuenta real de bajo puntaje.
  «Pitufeo» y «triangulación» son tipologías de libro de texto **sin ajustar**, y por eso pueden no llegar a ALTO (ver sección 9).

### 5.12 `interfaz.py` y `src/web/`: la interfaz

**Qué hace.** Servidor local de la biblioteca estándar (sin instalar nada) que sirve la interfaz de ocho pestañas y una API JSON. Clase `src/interfaz.py:56`.

| Ruta | Método | Qué devuelve |
|:---|:---|:---|
| `/` | GET | `index.html` |
| `/api/estado` | GET | Estado del motor, metadatos del modelo, parámetros del simulador, documentos (`src/interfaz.py:79`) |
| `/api/reportes` | GET | Todos los CSV/JSON de `reportes/` que usan las pestañas |
| `/api/presets` | GET | Casos de demostración verificados con el motor |
| `/api/pesos` | GET | Pesos y gradientes de un lote real (para los mapas de calor) |
| `/api/simular` | POST | Cuenta simulada → puntaje + auditoría completa (`src/interfaz.py:128`) |
| `/api/puntuar` | POST | Lote de cuentas (escenario de prueba o CSV subidos) (`src/interfaz.py:153`) |
| `/figuras/…`, `/reportes/…`, `/docs/…`, `/*.js`, `/*.css` | GET | Archivos de una **lista blanca** |

**Seguridad (decisiones de diseño).**

- Escucha solo en `127.0.0.1` por defecto (`src/interfaz.py:287`).
- **Lista blanca de archivos** (`src/interfaz.py:184`): solo carpetas y extensiones permitidas, sin subcarpetas ni `..`; `tests/prueba_interfaz.py` intenta salir de las carpetas y exige 404.
- Cabeceras `Content-Security-Policy: script-src 'self'` (`src/interfaz.py:201`) y `nosniff`: la página **no tiene JavaScript en línea**.
- Límite de tamaño por solicitud (`src/interfaz.py:40`) y un candado que serializa el uso del motor (`src/interfaz.py:59`).
- No guarda cuentas ni montos; el registro del servidor solo imprime método y ruta.

**Front-end (`src/web/`).** `graficos.js` es una librería propia de gráficos SVG/canvas (líneas, histogramas, barras, mapas de calor, tablas ordenables) con soporte de tema claro/oscuro; `app.js` contiene el núcleo, el **simulador** y el **lote**;
`paneles.js` las pestañas de etapas, desempeño, umbral y costo, entrenamiento y documentos; `laboratorio.js` una red pequeña que aprende XOR en el navegador, con la **misma mecánica** de este proyecto. Las pruebas comprueban
que los JS pasan `node --check` y que el laboratorio hace *gradient checking* bajo `node`.

**Por qué no Streamlit/Plotly.** No estaban disponibles en el entorno donde se construyó el proyecto. En lugar de entregar código que no se pudo ejecutar, se construyó una interfaz sin dependencias, que **sí se ejecutó y se probó** (escritorio, móvil de 390 px, tema oscuro y sin errores en consola). Si se prefiere Streamlit o Plotly, se pueden añadir sobre la misma clase `MotorRiesgo` (`src/motor_riesgo.py:56`) o sobre la API local sin cambiar el modelo.

### 5.13 `puntuar_lote.py`, `api.py` y `pipeline.py`

- **Lote** (`src/puntuar_lote.py:19`): lee dos CSV, puntúa y escribe `alertas_<fecha>.csv` (lo que revisa cumplimiento) e `informe_<fecha>.json` (trazabilidad: versión del modelo, conteos, rechazos, deriva).
- **API** (`src/api.py:50`): FastAPI con clave en la cabecera `X-API-Key` (`src/api.py:56`), límites de tamaño y registro solo de conteos; `POST /puntuar` (`src/api.py:74`). Pensada para ir detrás del gateway de la entidad. No tiene prueba automática propia en `tests/`: lo que `/puntuar` invoca (el motor) sí está cubierto por `prueba_integracion.py`, pero el endpoint HTTP no se ejecutó al construir esta entrega (FastAPI no estaba instalado). El `Dockerfile` la empaqueta.
- **Pipeline** (`src/pipeline.py:54`): ejecuta todos los pasos en orden con la función `correr` (`src/pipeline.py:36`), que **detiene todo** si un paso falla. Las pruebas están entre pasos a propósito: no se entrena con una Plata o una retropropagación sin verificar. Con `--sintetico` genera antes los datos de prueba; si el Bronce que ya estaba en disco era sintético (lo declara el manifiesto) y se indica un origen real, lo reemplaza, pero no sobrescribe datos reales con sintéticos sin `--forzar`.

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

---

## 6. La evidencia del entrenamiento: qué mirar y qué decir

Esta sección es un **mapa para defender el entrenamiento**: para cada afirmación («la red aprendió», «la retropropagación es correcta», «no hay gradientes que se desvanezcan»)
dice dónde está la prueba, cuánto vale en esta corrida y cómo comprobarla en vivo. El detalle completo, con todas las tablas y figuras, está en el Documento 1, sección 7.

| Afirmación | Prueba | Valor en esta corrida | Dónde verla |
|:---|:---|:---|:---|
| **La red aprende** | La pérdida $J$ baja en entrenamiento y validación | $J$ de entrenamiento de 0.6713 a 0.4371; de validación, de 0.6664 a 0.4888 (mejor época) | `reportes/log_entrenamiento.csv`; pestaña **Entrenamiento**, «Pérdida J por época» |
| **No memoriza** | Brecha pequeña entre $J$ de validación y de entrenamiento | 0.054 al final | Misma gráfica |
| **La parada temprana funciona** | Se detiene tras 15 épocas sin mejorar la PR-AUC de validación y restaura los mejores pesos | 81 épocas entrenadas; mejor época 66 (PR-AUC de validación 0.5902) | «PR-AUC de validación (criterio de parada)» |
| **Los gradientes no se desvanecen ni explotan** | Norma del gradiente por capa y cociente capa 1 / capa de salida | cociente 2.00 (del orden de 1: sano) | «Norma del gradiente ‖∇J‖ por capa»; `gradientes_por_capa.png` |
| **No hay neuronas ReLU muertas** | Fracción que vale 0 para todo ejemplo de validación | 0.0 %, 0.0 %, 0.0 % por capa al final (máximo en cualquier época: 6.2 %) | «Fracción de neuronas ReLU muertas» |
| **La retropropagación es correcta** | Gradiente analítico = gradiente numérico (diferencias centrales) | error relativo máximo 8.79e-07 en 20 parámetros de la red entrenada | «Verificación del gradiente»; `src/diagnostico_entrenamiento.py:95`; `tests/prueba_retropropagacion.py:22` |
| **El entrenamiento es reproducible** | Reentrenar con la misma semilla da los mismos pesos | coincide exactamente (diferencia máxima 0.0e+00) | `reportes/diagnostico_entrenamiento.json`; `src/diagnostico_entrenamiento.py:134` |
| **Los datos entran bien normalizados** | Media ≈ 0 y desviación ≈ 1 en entrenamiento (en las pruebas pueden desviarse: es la deriva entre escenarios). Las variables constantes en el entrenamiento no cuentan en la desviación mínima (su desviación es 0 por definición): `tiene_transacciones` | tabla de abajo | `src/diagnostico_entrenamiento.py:117` |

| Conjunto | máx. \|media\| por variable | desv. mínima | desv. máxima | mínimo | máximo |
|:---|---:|---:|---:|---:|---:|
| entrenamiento | 2.65e-15 | 1.000 | 1.000 | -20.06 | 15.49 |
| validacion interna | 5.84e-02 | 0.776 | 1.341 | -20.06 | 14.85 |
| prueba 20K cycle200 | 7.78e-02 | 0.745 | 1.105 | -20.06 | 14.39 |
| prueba 20K fanin200 | 5.13e-02 | 0.665 | 1.199 | -28.94 | 14.83 |

*Las variables que son constantes en el entrenamiento (`tiene_transacciones`) quedan en 0 tras estandarizar y no se cuentan en la desviación mínima, porque su desviación es 0 por definición y ocultarían si el resto quedó bien normalizado.*

### 6.1 Cómo leer la tabla de gradientes por capa

| Capa | Forma | ‖dW‖ época 1 | ‖dW‖ época 81 | Cociente final/inicial | ‖ΔW‖/‖W‖ final |
|:---|:---|---:|---:|---:|---:|
| 1 | 28→64 | 0.5835 | 0.2564 | 0.44 | 8.22e-04 |
| 2 | 64→32 | 0.9060 | 0.2245 | 0.25 | 1.03e-03 |
| 3 | 32→16 | 0.6284 | 0.1326 | 0.21 | 7.48e-04 |
| 4 | 16→1 | 0.4327 | 0.1282 | 0.30 | 4.53e-04 |

- **‖dW‖** es la norma de Frobenius del gradiente $\partial J/\partial W^{[l]}$ promediada sobre los mini-lotes de la época. Si la capa 1 (la más lejana de la salida) tuviera una norma miles de veces menor que la de la salida, habría **desvanecimiento**; si fuera miles de veces mayor, **explosión**.
- **‖ΔW‖/‖W‖** es el tamaño relativo del paso que dio Adam. Un valor del orden de $10^{-3}$ por paso es habitual; valores cercanos a 1 indicarían saltos que desestabilizan el aprendizaje.
- **Cociente final/inicial**: cómo cambia la norma del gradiente entre la primera y la última época. Suele bajar porque, al acercarse a un mínimo (o al punto de parada), el gradiente se hace pequeño: es una señal de convergencia.

### 6.2 Cómo se hace el *gradient checking* y cómo explicarlo en un minuto

| Parámetro | Gradiente analítico (retropropagación) | Gradiente numérico (diferencias centrales) | Error relativo |
|:---|---:|---:|---:|
| `W3[5,2]` | -0.0070162419 | -0.0070162419 | 5.50e-10 |
| `W4[4,0]` | -0.0004861708 | -0.0004861708 | 1.53e-08 |
| `W4[9,0]` | -0.0121578555 | -0.0121578555 | 1.22e-10 |
| `W4[2,0]` | 0.0143533631 | 0.0143533632 | 5.41e-10 |
| `W1[12,7]` | -0.0074151261 | -0.0074151261 | 3.92e-09 |
| `W4[8,0]` | -0.0070603186 | -0.0070603187 | 2.89e-09 |
| `W1[0,45]` | 0.0008382359 | 0.0008382359 | 1.97e-08 |
| `W2[3,6]` | 0.0012829481 | 0.0012829480 | 1.48e-08 |
| `W3[5,13]` | -0.0015858704 | -0.0015858704 | 6.73e-09 |
| `W2[3,13]` | 0.0011567288 | 0.0011567288 | 3.18e-09 |
| `W1[16,33]` | 0.0053358358 | 0.0053358359 | 5.12e-09 |
| `W1[19,51]` | 0.0001436214 | 0.0001436214 | 2.99e-08 |
| `W4[6,0]` | 0.0000115561 | 0.0000115561 | 8.79e-07 |
| `W2[53,10]` | -0.0008578332 | -0.0008578331 | 1.09e-08 |
| `W2[63,16]` | 0.0039373240 | 0.0039373240 | 4.07e-09 |
| `b3[11]` | 0.0060338781 | 0.0060338781 | 2.64e-10 |
| `b1[56]` | -0.0010793586 | -0.0010793586 | 1.76e-08 |
| `b3[12]` | 0.0067113795 | 0.0067113795 | 2.40e-09 |
| `b3[13]` | -0.0018516246 | -0.0018516246 | 3.28e-09 |
| `b2[17]` | 0.0001563087 | 0.0001563087 | 4.17e-08 |

1. Se toma un parámetro $\theta_k$ (un peso o un sesgo) de la red ya entrenada.
2. Se calcula $J(\theta_k+\varepsilon)$ y $J(\theta_k-\varepsilon)$ con $\varepsilon=10^{-6}$ y se estima $\dfrac{J(\theta_k+\varepsilon)-J(\theta_k-\varepsilon)}{2\varepsilon}$ (**diferencias centrales**, error $O(\varepsilon^2)$).
3. Se compara con el gradiente que entregó la retropropagación (`src/red_densa_numpy.py:104`): error relativo $\dfrac{|g_a-g_n|}{\max(|g_a|+|g_n|,10^{-12})}$.
4. Debe ser menor que $10^{-5}$ con `float64`. Aquí el máximo fue 8.79e-07 y la mediana 4.59e-09.

*Por qué desactiva el dropout:* con máscaras aleatorias $J$ cambiaría entre las dos evaluaciones y la derivada numérica no tendría sentido (por eso la prueba usa `dropout=0` y la misma semilla).
*Por qué no se repite en cada entrenamiento:* es costoso (dos evaluaciones de $J$ por parámetro); se hace en las pruebas (`tests/prueba_retropropagacion.py:22`, sobre una red pequeña) y una vez sobre la red real (`src/diagnostico_entrenamiento.py:95`).

---

## 7. Matriz de trazabilidad

Cada fila es una cadena completa: **concepto → fórmula (sección de esta guía) → código (archivo:línea) → prueba automática → evidencia generada → pantalla de la interfaz.**
Si el profesor señala cualquier pieza, esta tabla dice dónde está todo lo demás.

| Concepto | Fórmula | Código | Prueba | Evidencia | Pantalla |
|:---|:---|:---|:---|:---|:---|
| Copia inmutable y huella | — | `src/bronce_ingesta.py:151`, `src/bronce_ingesta.py:37` | conciliación de etapas (`tests/prueba_etapas.py:71`) | `data/bronce/_manifiesto_bronce.json` | Etapas de datos › Bronce |
| Reglas de calidad, cuarentena | — | `src/plata_limpieza.py:24`, `src/plata_limpieza.py:64` | `tests/prueba_reglas_plata.py:17` (siembra errores); T5: `tests/prueba_reglas_plata.py:52` | `etapas_plata_reglas.csv`, `etapa_embudo.png` | Etapas de datos › Plata |
| Variables de cada cuenta | — | `src/oro_variables.py:23`, ciclos: `src/oro_variables.py:70` | integración (`tests/prueba_integracion.py:45`) | `etapas_oro_descriptivas.csv` | Etapas de datos › Oro |
| Normalización | 3.11 | `src/modelo_red_densa.py:174` | normalización verificada (`src/diagnostico_entrenamiento.py:117`) | tabla de la sección 6 | Entrenamiento |
| Inicialización He | 3.7 | `src/red_densa_numpy.py:66` | `tests/prueba_retropropagacion.py:22` | `diagnostico_entrenamiento.json` | Entrenamiento › Hiperparámetros |
| Propagación hacia adelante | 3.2 | `src/red_densa_numpy.py:73` | `tests/prueba_simulador.py:46` (se recalcula a mano) | `pesos_y_gradientes.json` | Simulador › Auditoría interna de la red |
| Pérdida BCE ponderada + L2 | 3.4 | `src/red_densa_numpy.py:99` | `tests/prueba_retropropagacion.py:22` | `log_entrenamiento.csv` | Entrenamiento › Pérdida J por época |
| Retropropagación | 3.5 | `src/red_densa_numpy.py:104` | `tests/prueba_retropropagacion.py:22`; `tests/prueba_laboratorio.js:14` (laboratorio) | `diagnostico_entrenamiento.json` (gradient check) | Entrenamiento › Verificación del gradiente |
| Corrección de pesos (Adam) | 3.6 | `src/red_densa_numpy.py:123` | `tests/prueba_retropropagacion.py:52` | `razon_actualizacion` en el log | Entrenamiento › Razón de actualización |
| Mini-lotes y mezcla | — | `src/red_densa_numpy.py:166`, `src/red_densa_numpy.py:169` | reproducibilidad (`src/diagnostico_entrenamiento.py:134`) | `log_entrenamiento.csv` | Entrenamiento |
| Parada temprana | — | `src/red_densa_numpy.py:210`, `src/red_densa_numpy.py:215` | `tests/prueba_retropropagacion.py:52` | `curvas_aprendizaje.png` | Entrenamiento › PR-AUC de validación |
| Pesos de clase | 3.10 | `src/red_densa_numpy.py:152` | `tests/prueba_retropropagacion.py:22` (usa pesos de clase) | `pesos_clase` en `diagnostico_entrenamiento.json` | Entrenamiento › Hiperparámetros |
| Umbral del nivel ALTO | 3.13 | `src/modelo_red_densa.py:127`, `src/modelo_red_densa.py:191` | sin prueba unitaria propia; se evalúa en `src/diagnostico_entrenamiento.py:147` | `metadatos.json`, `curvas_umbral.png` | Umbral y costo |
| Corrección de prevalencia | 3.10 | `src/motor_riesgo.py:130` | `tests/prueba_simulador.py:46` (odds × prevalencia/(1−prevalencia)) | `calibracion.csv` | Desempeño › Calibración |
| Explicación por oclusión | 3.16 | `src/motor_riesgo.py:246` | `tests/prueba_simulador.py:65` | — | Simulador › ¿Por qué esta puntuación? |
| Deriva (PSI) | 3.15 | `src/motor_riesgo.py:225`, `src/estadisticas_etapas.py:55` | `tests/prueba_integracion.py:93`; `tests/prueba_etapas.py:41` | `etapas_oro_psi_escenarios.csv` | Etapas de datos › Oro (PSI) |
| Pruebas estadísticas | 3.17 | `src/pruebas_estadisticas.py:84`, `src/pruebas_estadisticas.py:153`, `src/pruebas_estadisticas.py:183` | — | `multisemilla.csv`, `bootstrap_ic.csv`, `mcnemar.csv` | Desempeño › Pruebas estadísticas |
| Integridad del modelo | — | `src/motor_riesgo.py:63` | `tests/prueba_integracion.py:85` | `modelos/metadatos.json` | Encabezado de la interfaz |
| Entrada sucia rechazada | — | `src/motor_riesgo.py:98` | `tests/prueba_integracion.py:59` | informe del lote | Lote de cuentas |
| Simulador de cuentas | — | `src/simulador.py:83`, `src/simulador.py:186` | `tests/prueba_simulador.py:76`; `tests/prueba_simulador.py:93` | tabla de casos de la sección 9 | Simulador en vivo |
| Seguridad de la interfaz | — | `src/interfaz.py:184`, `src/interfaz.py:201` | `tests/prueba_interfaz.py:64`; `tests/prueba_interfaz.py:52` | — | — |
| Laboratorio XOR | 3.5 (mismo método) | `src/web/laboratorio.js` | `tests/prueba_laboratorio.js:14`; `tests/prueba_laboratorio.js:35` | — | Laboratorio XOR |

---

## 8. Guion de demostración en vivo (unos 10 minutos)

**Antes de empezar** (en la terminal, una sola vez): `python src/interfaz.py` abre `http://127.0.0.1:8765`. Los nombres de pestañas y botones de abajo son exactamente los de la pantalla (`src/web/app.js:298`).
Si va a mostrar los resultados con datos oficiales, ejecute antes `python src/pipeline.py --origen AMLSim-master.zip --backend numpy` (la interfaz y los documentos se actualizan solos).

| # | Dónde | Qué hacer | Qué decir |
|:--:|:---|:---|:---|
| 1 | Encabezado | Señalar las insignias (versión, backend, tipo de datos y los primeros caracteres del SHA-256). | «El modelo es el de la versión `2026.11.27-1936`; el motor verificó su huella SHA-256 al cargarlo, y los datos de esta corrida son SINTÉTICOS con el esquema de AMLSim.» |
| 2 | **Etapas de datos** › Bronce, Plata, Oro | Mostrar el embudo Bronce → Plata y las 22 validaciones. | «Bronce es la copia inmutable; Plata aplica C1–C5 y T1–T5 sin borrar en silencio (lo rechazado va a cuarentena); Oro entrega las 33 variables por cuenta, de las que la red usa 28.» |
| 3 | **Simulador en vivo** | Pulsar **Cargar caso normal** (`src/web/app.js:205`) y luego **Evaluar cuenta** (`src/web/app.js:208`). | «Se crearon transacciones explícitas para una cuenta nueva, se inyectaron en un escenario real y el motor completo las puntuó: puntaje 0.178, nivel BAJO.» |
| 4 | Simulador | Pulsar **Cargar caso sospechoso** (`src/web/app.js:205`). | «Estructuración con ciclo de 3 cuentas: puntaje 0.999, nivel ALTO: acción «Bloqueo preventivo y revisión inmediata por el oficial de cumplimiento (posible ROS ante la UIAF)».» |
| 5 | Simulador › «¿Por qué esta puntuación?» | Leer las razones y las caídas de logit por oclusión. | «Cada variable se reemplaza por su valor típico y se mide cuánto cae el logit: es una explicación local aproximada, no SHAP.» |
| 6 | Simulador › «La señal viajando por la red» y «Auditoría interna de la red» | Abrir la tabla de una neurona. | «Aquí está $z=\sum a_iw_i+b$ de cada neurona, la ReLU, y finalmente la sigmoide: es el forward de la sección 3.2 con los números reales de esta cuenta.» |
| 7 | Simulador | Mover **Cuentas distintas que le envían** (`src/simulador.py:24`) y ver cómo cambian puntaje y nivel. | «Más contrapartes distintas aumentan `contrapartes_origen` y `diversidad_origen`. El puntaje tiende a subir, pero no tiene por qué hacerlo de forma estrictamente monótona: la red combina las 28 variables a la vez, así que un tramo que baje no es un error.» |
| 8 | Simulador | Pulsar **Pitufeo (fan-in)** y **Triangulación (ciclo)**. | «Son las tipologías de libro de texto **sin ajustar**: puntúan BAJO (0.325) y MEDIO (0.686). Lo muestro porque es una limitación real, no un error de la interfaz (sección 11).» |
| 9 | **Lote de cuentas** | Elegir un escenario de prueba y pulsar **Puntuar el lote** (`src/web/app.js:233`); ordenar la tabla; filtrar. | «En un escenario que la red no vio, con las etiquetas conocidas, ¿cuántos fraudes hay en el 1 %, 5 % y 10 % de mayor puntaje?» |
| 10 | **Entrenamiento** | «Pérdida J por época», «Norma del gradiente por capa», «Fracción de neuronas ReLU muertas». | «La pérdida baja, el gradiente llega a la primera capa (cociente 2.00) y no hay neuronas muertas.» |
| 11 | Entrenamiento › «Pesos y gradientes de la red entrenada» | Alternar entre W y el gradiente de un lote; cambiar de capa. | «Cada celda es un peso o su gradiente: rojo/azul es el signo, la intensidad es la magnitud. Este es el gradiente que corrige los pesos en el paso Adam.» |
| 12 | Entrenamiento › «Verificación del gradiente» (`src/web/paneles.js:281`) | Mostrar la tabla analítico vs numérico. | «Error relativo máximo 8.79e-07: la retropropagación está bien implementada.» |
| 13 | Entrenamiento › «Un paso de entrenamiento a mano» (`src/web/paneles.js:295`) | Recorrer forward, retropropagación y corrección. | «La misma red pequeña de la sección 4: antes de la corrección la probabilidad es 57.8 % y, tras un paso, la pérdida baja en 0.048648.» |
| 14 | **Laboratorio XOR** | Entrenar la red pequeña en el navegador. | «Es el mismo método (He, ReLU, BCE, Adam, gradient checking) corriendo en vivo para que se vea la frontera de decisión formarse.» |
| 15 | **Desempeño** y **Umbral y costo** | Curvas ROC y PR, matriz de confusión, calibración; mover el umbral. | «Se reportan PR-AUC y *lift*, no solo exactitud: con prevalencia de 6.68 % una exactitud alta no significa nada.» |
| 16 | **Documentos** | Abrir los dos documentos. | «Toda cifra y toda referencia `archivo:línea` se regeneran desde los reportes y el código.» |

**Plan B si algo falla.** Si la interfaz no abre: `python src/interfaz.py --no-abrir` y abrir la dirección a mano. Si el puerto está ocupado: `--puerto 8766`. Todo lo mostrado también está como archivos en `reportes/` y `reportes/figuras/`.

---

## 9. Los casos de demostración, medidos con el motor real

| Caso | Remitentes | Tx por remitente | Destinatarios | Largo de ciclo | Días de actividad | Puntaje de la red | Prob. ajustada por prevalencia | Nivel |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| normal | 6 | 1 | 6 | 0 | 136 | 0.1777 | 2.08 % | BAJO |
| sospechoso | 9 | 2 | 1 | 3 | 3 | 0.9994 | 99.44 % | ALTO |
| pitufeo | 12 | 1 | 1 | 0 | 4 | 0.3251 | 4.52 % | BAJO |
| triangulacion | 1 | 1 | 1 | 3 | 5 | 0.6859 | 17.69 % | MEDIO |

*Escenario de fondo: `20K_fanin200`.* El caso **normal** se toma de una cuenta real de bajo puntaje y el **sospechoso** se escala hasta que el motor lo puntúa ALTO (`src/simulador.py:169`); ambos están **verificados**
al construirse (`src/simulador.py:186`). **Pitufeo** y **triangulación** son tipologías de libro de texto con parámetros fijos y **no** se ajustan para llegar a ALTO.
Una cuenta nueva **sin ninguna transacción** recibe puntaje 0.9998 (nivel ALTO) y el motor la marca con `sin_transacciones = sí`:
es un comportamiento fuera de lo que la red vio al entrenar y **no debe leerse como riesgo**.

---

## 10. Preguntas difíciles del profesor (con respuesta)

**1. ¿Por qué el gradiente en la salida es simplemente $p-y$?**
La pérdida por cuenta es $\ell=-[y\ln p+(1-y)\ln(1-p)]$ con $p=\sigma(z)$. Entonces $\partial\ell/\partial p=-y/p+(1-y)/(1-p)$ y $\sigma'(z)=p(1-p)$. Al multiplicar, $p(1-p)$ cancela los denominadores y queda $\partial\ell/\partial z=p-y$.
En el código aparece como **`src/red_densa_numpy.py:111`** `dz = ((a[-1].ravel() - y) * pesos / m).reshape(-1, 1)      # dJ/dz[L]`, con el factor $w_i/m$ del peso de clase y del promedio sobre el lote (derivación completa en 3.5).

**2. ¿Qué pasaría si inicializo todos los pesos en cero?**
Con ReLU y $W=0$, todas las preactivaciones valen $b$ (cero) y las activaciones son 0; los gradientes de todos los pesos son 0 (solo se movería el sesgo de salida) y la red no aprende. Con pesos iguales pero distintos de cero, las neuronas de una capa reciben **el mismo gradiente** y permanecen idénticas (simetría): una capa de 64 neuronas valdría como una sola.
La inicialización aleatoria rompe esa simetría y la varianza $2/n_{\text{entrada}}$ (He) mantiene la escala de las señales (`src/red_densa_numpy.py:66`).

**3. ¿Por qué ReLU en las capas ocultas y no sigmoide?**
La derivada de la sigmoide es como máximo $0{,}25$; en una cadena de capas el gradiente se multiplica por ese factor en cada una (con tres capas, $0{,}25^3\approx 0{,}016$): se **desvanece**. La ReLU tiene derivada 1 donde $z>0$ y no satura. Se comprobó en la práctica: el cociente entre la norma del gradiente de la primera capa y la de la salida es 2.00.

**4. ¿Cómo sabe que su retropropagación es correcta, y no solo que «la pérdida baja»?**
Porque la pérdida puede bajar con un gradiente equivocado. Se compara el gradiente analítico con el numérico de diferencias centrales: error relativo máximo 8.79e-07 en 20 parámetros de la red entrenada (sección 6.2), y la prueba `tests/prueba_retropropagacion.py:22` lo hace sobre todos los parámetros de una red pequeña.

**5. ¿Qué hace exactamente Adam y por qué la corrección de sesgo?**
Mantiene un promedio móvil del gradiente ($m$) y de su cuadrado ($v$). Como arrancan en 0, las primeras estimaciones están sesgadas hacia 0; se corrigen dividiendo por $1-\beta^t$ (`src/red_densa_numpy.py:129`, `src/red_densa_numpy.py:130`). El paso es $\eta\,\hat m/(\sqrt{\hat v}+\varepsilon)$ (`src/red_densa_numpy.py:131`): cada parámetro tiene su propia escala de paso.
*Limitación honesta:* no se comparó contra SGD con momentum; se eligió Adam por su estabilidad con pocos ajustes.

**6. ¿Dónde está la regularización L2 y por qué no es *weight decay*?**
En la pérdida (`src/red_densa_numpy.py:96`) y en el gradiente: $dW=a^{\top}\delta+2\lambda W$ (`src/red_densa_numpy.py:113`). Es L2 clásica **dentro del gradiente**, que con Adam interactúa con la escala adaptativa del paso; AdamW la separaría. No se evaluó AdamW; con $\lambda=10^{-4}$ el efecto es pequeño.

**7. ¿Qué hace el dropout en la predicción?**
Nada: es **dropout invertido**. En entrenamiento, las neuronas activas se multiplican por $1/(1-q)$ (`src/red_densa_numpy.py:82`), así que la escala esperada se conserva y en predicción se usa la red completa sin ningún reescalado (`src/red_densa_numpy.py:81`).

**8. ¿La red es mejor que una regresión logística?**
El resultado es mixto: la red gana con significancia en 4 de las 6 comparaciones (sin fuga) y pierde con significancia en 1. No hay un ganador uniforme. La diferencia de PR-AUC (red − logística) va de 0.001 a 0.031. La conclusión honesta es que la red es una herramienta legítima con ganancia **modesta**, y que sin variables de fuga ambas bajan mucho (secciones 8.2 y 8.7 del Documento 1).

**9. ¿Hay fuga de información?**
Se identificaron 5 variables de fuga (`n_montos_pequenos`, `prop_montos_pequenos`, `min_envio`, `min_recepcion`, `n_duplicados_colapsados`): en estos datos el 100.0 % de las cuentas con montos menores a 100 es fraudulento, y el 100.0 % de las transacciones duplicadas sale de una cuenta fraudulenta. Son artefactos del simulador.
Por eso el modelo desplegado **las excluye** y se reporta la caída: PR-AUC en `20K_cycle200` de 0.936 (con fuga) a 0.222 (sin fuga). Además las variables no usan la etiqueta de otras cuentas ni `paso_fraude`, y el escalador se ajusta solo con entrenamiento.

**10. ¿Por qué PR-AUC y no exactitud o ROC-AUC?**
Con prevalencia de 6.68 % un modelo que dice «nadie es fraude» acierta el 93.3 % de las veces. La PR-AUC mide la calidad del ordenamiento del lado que importa (los fraudes) y su línea base es la prevalencia; por eso se reporta también el *lift* = PR-AUC / prevalencia (8.9 en `20K_fanin200`). La ROC-AUC es optimista con clases muy desbalanceadas, porque la tasa de falsos positivos se diluye en muchos negativos.

**11. ¿El puntaje es una probabilidad?**
No. Se entrenó con pesos de clase (que inflan la probabilidad del fraude), así que el puntaje predice en promedio 33.5 % cuando la frecuencia real es 6.68 % (ECE 0.268). La corrección $\text{odds}_{real}=\text{odds}_{modelo}\times\pi/(1-\pi)$ (`src/motor_riesgo.py:130`, factor 0.0984) baja el ECE a 0.021.
Es una **corrección de escala por prevalencia**, no una calibración (no usa un calibrador ajustado con datos). Mientras no se calibre, el puntaje se usa como **ranking**.

**12. ¿Cómo eligió el umbral?**
El umbral ALTO (0.8114) maximiza el F1 en **validación** (`src/modelo_red_densa.py:127`), nunca en prueba. El umbral MEDIO (0.4928) es el percentil 80 de los puntajes de validación: es operativo (capacidad de revisión), no estadístico. En la pestaña **Umbral y costo** se ve cómo cambia el costo total según cuánto cueste un falso negativo frente a un falso positivo.

**13. ¿La diferencia entre escenarios no invalida los resultados?**
No los invalida, pero obliga a leerlos con cuidado: el umbral se fijó con una prevalencia de entrenamiento de 8.96 % y la precisión cae mecánicamente cuando la prevalencia real es menor (en `20K_cycle200` es 2.28 % y la precisión al umbral es 31.6 %, frente a 84.7 % en `20K_fanin200`). La PR-AUC y el *lift* son comparables entre escenarios; la precisión y el recall al umbral, no.

**14. ¿Por qué el caso «pitufeo» no sale ALTO si es un patrón clásico?**
Porque el modelo no aprende «pitufeo» como concepto: aprende combinaciones de las 28 variables en los datos de entrenamiento, y un caso con 12 remitentes, una transferencia cada uno y un solo giro puede quedar por debajo del umbral (BAJO, 0.325).
Se muestra tal cual: ajustar el caso hasta que salga ALTO sería fabricar la demostración. Es un hallazgo sobre la cobertura de la red, y la razón por la que se supervisa con reglas de negocio.

**15. ¿Qué haría con datos reales de una entidad?**
(1) Calibrar con una muestra reciente y etiquetas de casos reales (ROS), no de simulador. (2) Revisar equidad por segmento. (3) Monitorear la deriva con PSI por variable y por puntaje (ya está en el motor, `src/motor_riesgo.py:232`). (4) Reentrenar con una ventana comparable. (5) Mantener decisión humana sobre toda alerta.
Y no usar las variables de fuga ni tomar el desempeño de AMLSim como estimación del desempeño real.

---

## 11. Lo que NO se debe afirmar (limitaciones, en una frase cada una)

- «El modelo detecta lavado de activos»: **no**; detecta cuentas que participan en patrones inyectados por un simulador.
- «El puntaje es una probabilidad»: **no**; es un ranking (ECE crudo 0.268).
- «La red supera claramente a la logística»: **no**; la ventaja es modesta y depende del escenario (4 de 6 comparaciones significativas a favor de la red, 1 en contra).
- «McNemar prueba la superioridad»: **no**; supone independencia y las cuentas forman una red: es optimista.
- «La oclusión equivale a SHAP»: **no**; es una explicación local simple.
- «El modelo es justo»: **no se evaluó** equidad; solo se evitó usar atributos personales.
- «Funciona con cualquier ventana temporal»: **no**; asume una ventana comparable a la de entrenamiento (149 días).
- «Las tipologías de libro de texto siempre se detectan»: **no**; pitufeo BAJO y triangulación MEDIO en esta corrida.
- «Una cuenta sin transacciones tiene riesgo alto»: **no**; es un caso fuera de distribución que el motor marca aparte.
- «El modelo depende de comportamiento y no de tamaño»: **no está demostrado**. Las variables más importantes por permutación son `ciclos_3` (0.162), `ciclos_4` (0.062), `media_envio` (0.061) en esta corrida y `media_envio` (0.611), `max_envio` (0.518), `diversidad_origen` (0.318) en la corrida del Anexo A; si dominan variables de monto, pueden ser un proxy del tamaño del cliente.

---

## 12. Glosario

| Término | Significado en este proyecto |
|:---|:---|
| **AMLSim** | Simulador de lavado de activos de IBM; produce `nodes.csv` (cuentas) y `transactions.csv` (transferencias). |
| **Arquitectura medallón** | Capas de datos Bronce (crudo), Plata (limpio y validado) y Oro (variables para el modelo). |
| **Cuarentena** | Registros que incumplen una regla de Plata; se guardan con regla y motivo, no se borran. |
| **SHA-256** | Huella de un archivo: cambia si cambia un solo byte; prueba que Bronce y el modelo no se alteraron. |
| **Fan-in / fan-out** | Muchas cuentas que envían a una (fan-in) o una que envía a muchas (fan-out). |
| **Pitufeo (estructuración)** | Fraccionar un monto grande en muchos pequeños desde muchas cuentas para evitar umbrales de reporte. |
| **Neurona / capa densa** | Unidad que calcula $\sigma(a\,w+b)$; en una capa densa cada neurona ve todas las salidas de la capa anterior. |
| **Preactivación $z$ y activación $a$** | $z=aW+b$ (lineal) y $a=f(z)$ (con la no linealidad). |
| **ReLU** | $\max(0,z)$. Su derivada es 1 si $z>0$ y 0 si no. |
| **Sigmoide** | $\sigma(z)=1/(1+e^{-z})$; convierte el logit en un número entre 0 y 1. |
| **Logit** | $z$ de la neurona de salida; $p=\sigma(z)$. |
| **Entropía cruzada (BCE)** | Pérdida de un modelo de Bernoulli: $-[y\ln p+(1-y)\ln(1-p)]$. |
| **Retropropagación** | Regla de la cadena aplicada de la salida a la entrada para obtener $\partial J/\partial W$ de cada capa. |
| **Gradiente** | Vector de derivadas parciales de $J$; indica hacia dónde sube $J$. |
| **Descenso de gradiente / Adam** | Corregir los pesos en sentido contrario al gradiente; Adam adapta el paso de cada parámetro. |
| **Época / mini-lote** | Una pasada por todos los datos / un grupo de 256 cuentas sobre el que se calcula un gradiente. |
| **Desvanecimiento / explosión del gradiente** | El gradiente se hace casi 0 o enorme al atravesar muchas capas. |
| **Neurona muerta** | ReLU con $z\le 0$ para todo ejemplo: no aporta y no recibe gradiente. |
| **Dropout** | Apagar neuronas al azar al entrenar para reducir la co-adaptación. |
| **L2** | Penalización $\lambda\sum\|W\|^2$ que evita pesos grandes. |
| **Parada temprana** | Detener el entrenamiento cuando la métrica de validación deja de mejorar y restaurar el mejor modelo. |
| **Gradient checking** | Comparar el gradiente analítico con el numérico por diferencias centrales. |
| **Prevalencia** | Proporción de cuentas fraudulentas ($\pi$). |
| **PR-AUC / lift** | Área bajo la curva precisión–recall; lift = PR-AUC / prevalencia. |
| **Recall@top 5 %** | Fracción de los fraudes que caen en el 5 % de cuentas con mayor puntaje. |
| **ECE / Brier** | Error de calibración esperado / error cuadrático medio de la probabilidad. |
| **PSI** | Índice de estabilidad de población: mide cuánto cambió una distribución. |
| **δ de Cliff** | Tamaño de efecto entre dos grupos, de −1 a 1. |
| **Benjamini–Hochberg** | Ajuste de p-valores por comparaciones múltiples (tasa de falsos descubrimientos). |
| **McNemar** | Prueba sobre los aciertos de dos modelos en las mismas cuentas. |
| **Oclusión** | Explicación local: reemplazar una variable por su valor típico y medir cuánto cae el logit. |
| **SARLAFT / UIAF / ROS** | Sistema de prevención de lavado de activos de Colombia / unidad de información y análisis financiero / reporte de operación sospechosa. |

---

## 13. Lista de verificación antes de sustentar

1. `python src/pipeline.py --origen AMLSim-master.zip --backend numpy` termina sin errores (Bronce, Plata, Oro, estadísticas, entrenamiento, diagnóstico, pruebas, documentos).
2. `python src/interfaz.py` abre sin errores; las 8 pestañas cargan y el encabezado muestra la versión `2026.11.27-1936`.
3. Los dos documentos de `docs/` se acaban de regenerar (la fecha de la portada coincide con la de hoy).
4. Se sabe explicar, **sin mirar**, las secciones 3.2 (forward), 3.5 (retropropagación) y 4 (traza a mano).
5. Se tienen a mano tres cifras: PR-AUC y *lift* en un escenario de prueba (0.597 y 8.9×), error del *gradient checking* (8.79e-07) y la caída por quitar la fuga (0.936 → 0.222 en `20K_cycle200`).
6. Se tiene claro qué es de la corrida con datos oficiales (Anexo A del Documento 1) y qué es de esta corrida (SINTÉTICOS con el esquema de AMLSim).
7. Se dicen en voz alta las limitaciones de la sección 11 **antes** de que las pregunte el profesor.
