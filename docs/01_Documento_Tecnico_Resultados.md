# Scoring de riesgo SARLAFT con red neuronal densa

## Documento técnico de resultados

| | |
|:---|:---|
| **Proyecto** | Del dato crudo de AMLSim a un motor de puntuación de riesgo por cuenta (arquitectura medallón + red neuronal densa) |
| **Autor** | Pablo Tomás Forero Salazar — Ingeniería de Sistemas, 8.º semestre — Big Data & Machine Learning (grupo 6) |
| **Versión del modelo** | `2026.11.27-1936` (entrenado el 2026-11-27T19:36:32+00:00 UTC, backend `numpy`) |
| **Huella SHA-256 del modelo** | `6ca0478078d2d8b9f7d3b570f1be0c28e9f5e3294408b992604a4b90851b1446` |
| **Datos de esta corrida** | SINTÉTICOS con el esquema de AMLSim |
| **Documento generado** | 2026-11-27 14:37 por `src/generar_documentacion.py` (todas las cifras salen de `reportes/` y `modelos/`) |

> **Lea esto antes de citar cualquier cifra.** Este documento se generó sobre datos **sintéticos** con el mismo esquema de AMLSim (`nodes.csv` / `transactions.csv`, 6 000 cuentas por escenario), porque el entorno donde se construyó el proyecto no pudo descargar el repositorio oficial de IBM. Las cifras de este documento describen esa corrida y **no son resultados de AMLSim oficial**. Con los datos oficiales, la documentación se regenera sola: `python src/pipeline.py --origen AMLSim-master.zip --backend numpy`. El **Anexo A** recoge los resultados de la corrida con datos oficiales que entregó el autor del proyecto.

> **Cómo leer este documento.** Cada cifra se puede rastrear hasta un archivo de `reportes/` y cada afirmación sobre el código apunta a
> `archivo:línea`. El documento hermano, *Guía de sustentación: matemática y código*, explica **cómo** se hizo cada cosa y la
> matemática del entrenamiento; este explica **qué resultó** y **qué tan confiable es**.

---

## 1. Resumen ejecutivo

**Qué se construyó.** Un sistema completo y reproducible que parte de los archivos crudos de AMLSim y termina en un puntaje de
riesgo por cuenta: **Bronce** (copia inmutable con huellas SHA-256) → **Plata** (22 validaciones de calidad, cuarentena
de lo rechazado) → **Oro** (33 variables por cuenta, 28 de ellas usadas por la red) → **red neuronal densa**
28-64-32-16-1 (4 481 parámetros, retropropagación escrita a mano en NumPy y verificada con *gradient checking*) → **motor de
puntuación** integrado en una interfaz web local, un proceso por lotes y una API REST.

**Resultados principales** (modelo desplegado: red densa **sin variables de fuga**, entrenada en `20K_fanin200cycle200`, evaluada en dos
escenarios que no vio):

- **PR-AUC** de 0.597 en `20K_fanin200` (prevalencia 6.68 %: la red es 8.9 veces mejor que el azar) y
  0.222 en `20K_cycle200` (prevalencia 2.28 %; 9.7 veces el azar). La PR-AUC de un clasificador al azar
  es igual a la prevalencia, por eso se reporta también el *lift*.
- **Al umbral operativo** (0.8114, elegido en validación): en `20K_fanin200` la precisión es 84.7 % y el recall
  55.1 % con 261 alertas (4.35 % de las cuentas); en `20K_cycle200` la precisión es 31.6 % y el
  recall 13.1 %. La diferencia entre escenarios es esperable: el umbral se fijó con una prevalencia de entrenamiento de
  8.96 %, y la precisión cae mecánicamente cuando la prevalencia real es menor.
- **Efecto de las variables de fuga.** Con ellas, la PR-AUC de la red en `20K_cycle200` es 0.936; sin ellas, 0.222.
  Las 5 variables de fuga delatan artefactos del simulador (en estos datos el 100.0 % de las cuentas con montos < 100 es fraudulento, y el 100.0 % de los duplicados exactos sale de una cuenta fraudulenta); por
  eso el modelo desplegado **las excluye** y se reporta la caída (sección 8.2).
- **Red frente a regresión logística** (10 semillas, pruebas de Wilcoxon, bootstrap, McNemar): El resultado es mixto: la red gana con significancia en 4 de las 6 comparaciones (sin fuga) y pierde con significancia en 1. No hay un ganador uniforme. La diferencia de
  PR-AUC (red − logística) va de 0.001 a 0.031 (sección 8.7).
- **Calibración.** El puntaje crudo de la red **no es una probabilidad**: en `20K_fanin200` predice en promedio 33.5 % de fraude
  cuando la frecuencia real es 6.68 % (ECE 0.268). Con la corrección de prevalencia (`odds_real = odds_modelo × prev/(1−prev)`,
  factor 0.0984) el ECE baja a 0.021 y el promedio predicho a 8.4 % (sección 8.8).
- **Entrenamiento sano y auditable.** 81 épocas (parada temprana; mejor época 66, PR-AUC de validación 0.5902),
  sin neuronas ReLU muertas al final (0.0 %, 0.0 %, 0.0 % por capa), gradientes que no se desvanecen ni explotan, y *gradient checking* con
  error relativo máximo de 8.79e-07 sobre 20 parámetros reales. Reentrenar con la misma semilla reproduce los pesos
  (coincide exactamente, diferencia máxima 0.0e+00).

**Qué NO debe concluirse.** Que el modelo detecta lavado de activos en una entidad real: AMLSim es un simulador y su etiqueta
(`isFraud`) marca cuentas que participan en patrones inyectados, no delitos confirmados (sección 11).

---

## 2. Problema y contexto

### 2.1 El problema de negocio

El **SARLAFT** (Sistema de Administración del Riesgo de Lavado de Activos y de la Financiación del Terrorismo) obliga a las
entidades vigiladas por la Superintendencia Financiera a **monitorear las operaciones** de sus clientes, generar alertas, analizarlas y,
cuando corresponda, reportar una operación sospechosa a la **UIAF** (Unidad de Información y Análisis Financiero) mediante un **ROS**.
Los monitores tradicionales son reglas fijas («más de N transferencias por encima de X»): generan muchísimas alertas falsas y no ven
estructuras que cruzan varias cuentas. Un equipo de cumplimiento revisa una cantidad limitada de casos por día; por eso importa **ordenar**
las cuentas por riesgo y que lo que quede arriba sea realmente sospechoso. *(Este documento no interpreta la norma; el detalle jurídico debe
confirmarse con el área de cumplimiento.)*

### 2.2 Las tipologías que modelan los datos

AMLSim (IBM) simula una red bancaria con transacciones normales y patrones de lavado inyectados. Los escenarios de este proyecto contienen dos:

- **Fan-in (pitufeo / estructuración):** muchas cuentas distintas envían montos pequeños a una cuenta central, que luego consolida y reenvía.
  Rasgos: muchas contrapartes de origen, cada recepción de una cuenta distinta (`diversidad_origen` ≈ 1), ráfagas concentradas en pocos días.
- **Cycle (ciclo / triangulación):** el dinero recorre un ciclo A → B → C → … → A para ocultar su origen. Rasgos: participación en ciclos de 3 o 4
  cuentas (`ciclos_3`, `ciclos_4`).

### 2.3 Por qué una red neuronal densa, y qué se espera de ella

Las señales de riesgo son **combinaciones** de rasgos del grafo y de la actividad (por ejemplo, «muchas contrapartes **y** ráfaga **y** ciclo»).
Una regresión logística solo combina variables de forma lineal; una red densa puede aprender interacciones. Pero la pregunta honesta es empírica:
**¿cuánto aporta la red sobre la línea base logística?** Este proyecto la responde con pruebas estadísticas (sección 8.7) en lugar de suponerlo.

### 2.4 Qué entrega y qué no

El sistema **prioriza** cuentas para revisión humana; no decide. El nivel **ALTO** sugiere revisión inmediata por el oficial de cumplimiento y
eventuales medidas preventivas; **MEDIO**, revisión analítica y monitoreo reforzado; **BAJO**, operación normal. Ninguna acción es automática.

---

## 3. Datos: arquitectura medallón

La arquitectura **medallón** separa el dato en capas con contratos distintos: lo crudo no se toca (**Bronce**), se limpia y valida con
reglas explícitas (**Plata**) y se transforma en variables para el modelo (**Oro**). Cada capa deja estadísticas y evidencia en `reportes/`.

```
AMLSim (nodes.csv, transactions.csv)
   │  bronce_ingesta.py     copia byte a byte + SHA-256 + conteo de filas      → data/bronce/
   ▼
BRONCE ── plata_limpieza.py   tipado, 10 reglas (C1–C5, T1–T5), cuarentena,
   │                          22 validaciones; si una falla, no publica  → data/plata/
   ▼
PLATA ─── oro_variables.py    33 variables por cuenta (montos, contrapartes, ráfagas, ciclos)  → data/oro/
   ▼
ORO ───── modelo_red_densa.py  partición, normalización, red densa + logística, métricas   → modelos/
   ▼
MODELO ── motor_riesgo.py     reglas de calidad de entrada + variables + red → puntaje, nivel, razones
```

### 3.1 Bronce: lo que entró

Bronce conserva los archivos tal como los entrega AMLSim. La ingesta (`src/bronce_ingesta.py:151`) escribe cada archivo una sola vez, registra su
SHA-256, tamaño y número de filas en un manifiesto, y se detiene si un archivo existente cambió (no se sobrescribe en silencio).

| Escenario | Cuentas | Fraudes | Prevalencia | Transacciones | Días | Autotransf. | Duplicados exactos | Montos < 100 | Monto mediano |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20K_fanin200cycle200 | 6 000 | 538 | 8.97 % | 37 186 | 149 | 15 | 485 | 373 (1.00 %) | 346.77 |
| 20K_fanin200 | 6 000 | 401 | 6.68 % | 36 952 | 149 | 15 | 377 | 318 (0.86 %) | 347.55 |
| 20K_cycle200 | 6 000 | 137 | 2.28 % | 36 266 | 149 | 15 | 131 | 81 (0.22 %) | 346.01 |

*Nota sobre «Duplicados exactos»:* en Bronce se cuentan sobre el archivo crudo, que todavía incluye las autotransferencias (origen = destino) que la regla T4 retira
después; la regla T5 de Plata cuenta los duplicados **después** de aplicar T1–T4 y de redondear los montos al centavo. Por eso las dos cifras pueden no coincidir
y ninguna es un error: miden etapas distintas.

Perfil de calidad por columna del escenario de entrenamiento (`20K_fanin200cycle200`); los **nulos** y **no numéricos** miden qué tan sucio vino el dato, y
la columna `fraudStep` muestra el **centinela −1** que AMLSim usa para «sin paso de fraude»:

| Archivo | Columna | Filas | Nulos | No numéricos | Únicos | Mín. | Mediana | Máx. | Centinela −1 |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| nodes.csv | nodeid | 6 000 | 0 | 0 | 6 000 | 0.00 | 2999.50 | 5999.00 | 0 |
| nodes.csv | isFraud | 6 000 | 0 | 0 | 2 | 0.00 | 0.00 | 1.00 | 0 |
| nodes.csv | init_balance | 6 000 | 0 | 0 | 5 952 | 1000.08 | 2992.43 | 4999.49 | 0 |
| nodes.csv | fraudStep | 6 000 | 0 | 0 | 127 | -1.00 | -1.00 | 149.00 | 5 725 |
| transactions.csv | sourceNodeId | 37 186 | 0 | 0 | 5 985 | 0.00 | 3039.00 | 5999.00 | 0 |
| transactions.csv | targetNodeId | 37 186 | 0 | 0 | 5 986 | 0.00 | 2987.00 | 5999.00 | 0 |
| transactions.csv | value | 37 186 | 0 | 0 | 26 063 | 20.05 | 346.77 | 896.40 | 0 |
| transactions.csv | time | 37 186 | 0 | 0 | 149 | 1.00 | 74.00 | 149.00 | 0 |

![Distribuciones de las variables de Bronce](../reportes/figuras/etapa_bronce_distribuciones.png){width=90%}

### 3.2 Plata: lo que se limpió, y cuánto costó

Plata aplica reglas determinísticas y **nunca borra en silencio**: lo que se rechaza va a `data/plata/cuarentena_*` con la regla y el motivo.
Las reglas de cuentas están en `src/plata_limpieza.py:33`, las de transacciones en `src/plata_limpieza.py:64` y las validaciones en `src/plata_limpieza.py:98`; se prueban sembrando errores en `tests/prueba_reglas_plata.py:17`. Siguen la convención **C** (cuentas) y **T** (transacciones):

| Regla | Qué hace |
|:---|:---|
| C1 / T1 | Nulos o valores no numéricos en columnas obligatorias → cuarentena |
| C2 / T2 | Dominio: `es_fraude` ∈ {0,1}, saldo ≥ 0; monto > 0 y paso ≥ 1 → cuarentena |
| C3 | `cuenta_id` repetido en el escenario → cuarentena |
| C4 | Centinela −1 en `paso_fraude` → se convierte en nulo real (no se pierde la cuenta) |
| C5 | Cuenta no fraudulenta con paso de fraude → se anula el paso (incoherencia) |
| T3 | Integridad referencial: origen o destino inexistente → cuarentena |
| T4 | Autotransferencia (origen = destino) → cuarentena |
| T5 | Duplicado exacto (origen, destino, paso, monto) → se **colapsa** en una fila y se conserva el conteo en `n_registros_origen` |

Registros aislados o transformados por cada regla en el escenario de entrenamiento:

| Tabla | Regla | Qué detecta | Registros | % de Bronce |
|:---|:---|:---|:---|---:|
| cuentas | C1 | Nulo o no numérico en columna obligatoria | 0 | 0.00 % |
| cuentas | C2 | es_fraude fuera de {0,1} o saldo negativo | 0 | 0.00 % |
| cuentas | C3 | cuenta_id repetido en el escenario | 0 | 0.00 % |
| cuentas | C4 | Centinela -1 en paso_fraude convertido a nulo | 5 725 | 95.42 % |
| cuentas | C5 | Cuenta no fraudulenta con paso de fraude: se anula el paso | 0 | 0.00 % |
| transacciones | T1 | Nulo o no numérico | 0 | 0.00 % |
| transacciones | T2 | monto <= 0 o paso < 1 | 0 | 0.00 % |
| transacciones | T3 | Cuenta origen o destino inexistente | 0 | 0.00 % |
| transacciones | T4 | Autotransferencia (origen = destino) | 15 | 0.04 % |
| transacciones | T5 | Duplicado exacto (tras redondear al centavo): se colapsa | 471 | 1.27 % |

Embudo de transacciones por escenario (`Σ n_registros_origen` debe ser igual a *Bronce − cuarentena*: nada desaparece sin explicación):

| Escenario | Bronce | T1–T3 | T4 (autotransf.) | A cuarentena | T5 (colapsadas) | Plata | Σ n_registros_origen | Reducción |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20K_fanin200cycle200 | 37 186 | 0 | 15 | 15 | 471 | 36 700 | 37 171 | 1.31 % |
| 20K_fanin200 | 36 952 | 0 | 15 | 15 | 363 | 36 574 | 36 937 | 1.02 % |
| 20K_cycle200 | 36 266 | 0 | 15 | 15 | 117 | 36 134 | 36 251 | 0.36 % |

Embudo de cuentas:

| Escenario | Bronce | C1 | C2 | C3 | C4 (centinela −1) | C5 | Plata | Cuarentena |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20K_fanin200cycle200 | 6 000 | 0 | 0 | 0 | 5 725 | 0 | 6 000 | 0 |
| 20K_fanin200 | 6 000 | 0 | 0 | 0 | 5 790 | 0 | 6 000 | 0 |
| 20K_cycle200 | 6 000 | 0 | 0 | 0 | 5 924 | 0 | 6 000 | 0 |

![Embudo Bronce → Plata](../reportes/figuras/etapa_embudo.png){width=80%}

![Registros por regla de calidad](../reportes/figuras/etapa_plata_reglas.png){width=80%}

**Contrato de datos.** Después de limpiar, Plata ejecuta 22 verificaciones (16 sobre las tablas, V01–V16, y las conciliaciones R por escenario).
Resultado: **22 de 22 aprobadas**. Si alguna falla, el proceso termina con error y **no publica** una Plata dudosa.

| Validación o conciliación | Resultado |
|:---|:---:|
| V01 cuentas: llave (escenario, cuenta_id) única | Aprobada |
| V02 cuentas: sin nulos en obligatorias | Aprobada |
| V03 cuentas: es_fraude en {0,1} | Aprobada |
| V04 cuentas: saldo_inicial >= 0 | Aprobada |
| V05 cuentas: no fraude sin paso de fraude | Aprobada |
| V06 cuentas: sin centinela -1 | Aprobada |
| V07 tx: tx_id único | Aprobada |
| V08 tx: sin nulos en obligatorias | Aprobada |
| V09 tx: monto > 0 | Aprobada |
| V10 tx: monto con máximo 2 decimales | Aprobada |
| V11 tx: paso >= 1 | Aprobada |
| V12 tx: origen distinto de destino | Aprobada |
| V13 tx: cuenta_origen existe en cuentas (FK) | Aprobada |
| V14 tx: cuenta_destino existe en cuentas (FK) | Aprobada |
| V15 tx: sin duplicados exactos | Aprobada |
| V16 tx: fecha = FECHA_BASE + paso | Aprobada |
| R 20K_fanin200cycle200: cuentas Bronce = Plata + cuarentena | Aprobada |
| R 20K_fanin200cycle200: tx Bronce = suma n_registros_origen + cuarentena | Aprobada |
| R 20K_fanin200: cuentas Bronce = Plata + cuarentena | Aprobada |
| R 20K_fanin200: tx Bronce = suma n_registros_origen + cuarentena | Aprobada |
| R 20K_cycle200: cuentas Bronce = Plata + cuarentena | Aprobada |
| R 20K_cycle200: tx Bronce = suma n_registros_origen + cuarentena | Aprobada |

### 3.3 Oro: las variables que ve la red

Oro es una fila por cuenta con 33 variables (18 000 filas en total, 0 nulos y 0 infinitos tras construirlas).
Se construyen en `src/oro_variables.py:23` con cuatro ideas:

1. **Volumen y contrapartes** de envíos y recepciones (fan-out / fan-in).
2. **Ráfagas normalizadas por la actividad global del día**, porque la actividad total de la red no es estacionaria.
3. **Estructura de grafo con álgebra lineal**: con la matriz de adyacencia binaria $A$, el número de ciclos cortos que pasan por una cuenta sale de la diagonal
   de $A\circ A^{\top}$ (ida y vuelta), $A^{2}\circ A^{\top}$ (3 cuentas) y $A^{2}\circ (A^{2})^{\top}$ (4 cuentas) (`src/oro_variables.py:69`).
4. **Cero fuga de etiqueta:** ninguna variable usa `paso_fraude` ni la etiqueta de otras cuentas.

| Variable | Grupo | Fuga | Qué mide |
|:---|:---|:---:|:---|
| `saldo_inicial` | Cuenta | No | Saldo al inicio de la ventana (`init_balance` de AMLSim). |
| `n_envios` | Envíos | No | Número de transferencias enviadas (tras colapsar duplicados exactos). |
| `suma_envios` | Envíos | No | Monto total enviado. |
| `media_envio` | Envíos | No | Monto promedio de las transferencias enviadas. |
| `max_envio` | Envíos | No | Monto máximo enviado. |
| `min_envio` | Envíos | Sí | Monto mínimo enviado (VARIABLE DE FUGA: en estos datos los montos < 100 delatan al fraude). |
| `contrapartes_destino` | Envíos | No | Cuentas distintas a las que envía (fan-out). |
| `n_recepciones` | Recepciones | No | Número de transferencias recibidas. |
| `suma_recepciones` | Recepciones | No | Monto total recibido. |
| `media_recepcion` | Recepciones | No | Monto promedio recibido. |
| `max_recepcion` | Recepciones | No | Monto máximo recibido. |
| `min_recepcion` | Recepciones | Sí | Monto mínimo recibido (VARIABLE DE FUGA). |
| `contrapartes_origen` | Recepciones | No | Cuentas distintas que le envían (fan-in). |
| `n_tx` | Actividad | No | Transacciones totales de la cuenta (envíos + recepciones). |
| `n_montos_pequenos` | Actividad | Sí | Transacciones con monto < 100 (VARIABLE DE FUGA). |
| `n_duplicados_colapsados` | Actividad | Sí | Registros idénticos que Plata colapsó en una sola fila (VARIABLE DE FUGA). |
| `dias_activos` | Actividad | No | Días distintos con al menos una transacción. |
| `primer_paso` | Actividad | No | Día de la primera transacción, dividido por el último día de la ventana (0–1). |
| `ultimo_paso` | Actividad | No | Día de la última transacción, dividido por el último día de la ventana (0–1). |
| `max_tx_en_un_dia` | Ráfagas | No | Máximo de transacciones de la cuenta en un solo día. |
| `pico_relativo_dia` | Ráfagas | No | Mayor fracción que la cuenta representa del total de transacciones de un día. |
| `intensidad_relativa` | Ráfagas | No | Suma sobre los días de esa fracción: actividad concentrada, relativa al día. |
| `ciclos_2` | Grafo | No | Transferencias de ida y vuelta: diag(A∘Aᵀ). |
| `ciclos_3` | Grafo | No | Ciclos de 3 cuentas que pasan por la cuenta: diag(A²∘Aᵀ). |
| `ciclos_4` | Grafo | No | Ciclos de 4 cuentas que pasan por la cuenta: diag(A²∘(A²)ᵀ). |
| `tiene_transacciones` | Derivadas | No | 1 si n_tx > 0. Es constante (todas 1) cuando todas las cuentas del escenario transan. |
| `prop_montos_pequenos` | Derivadas | Sí | n_montos_pequenos / n_tx (VARIABLE DE FUGA). |
| `flujo_neto` | Derivadas | No | suma_recepciones − suma_envios. |
| `razon_recibido_enviado` | Derivadas | No | suma_recepciones / (suma_envios + 1). |
| `razon_fan_in_out` | Derivadas | No | contrapartes_origen / (contrapartes_destino + 1). |
| `diversidad_origen` | Derivadas | No | contrapartes_origen / n_recepciones: ≈ 1 si cada recepción viene de una cuenta distinta (pitufeo). |
| `diversidad_destino` | Derivadas | No | contrapartes_destino / n_envios. |
| `duracion_actividad` | Derivadas | No | ultimo_paso − primer_paso, en días. |

**Variables de fuga** (5): `n_montos_pequenos`, `prop_montos_pequenos`, `min_envio`, `min_recepcion`, `n_duplicados_colapsados` (`src/config.py:26`). En estos datos, el 100.0 % de las 736 cuentas con montos menores a 100 es fraudulento, y el 100.0 % de las
951 transacciones duplicadas sale de una cuenta fraudulenta (medido sobre Plata y Oro al generar este documento); son artefactos del simulador, no comportamiento que un banco real vería. Por eso cada modelo se evalúa **con y sin** ellas.
Variables constantes en el escenario de entrenamiento: `tiene_transacciones` (una variable constante no aporta información y su desviación es 0).

Prevalencia de la clase positiva por escenario (escenarios distintos = simulaciones distintas, con prevalencias distintas):

| Escenario | Cuentas | Fraudulentas | Prevalencia |
|:---|---:|---:|---:|
| 20K_cycle200 | 6 000 | 137 | 2.28 % |
| 20K_fanin200 | 6 000 | 401 | 6.68 % |
| 20K_fanin200cycle200 | 6 000 | 538 | 8.97 % |

![Prevalencia por escenario](../reportes/figuras/etapa_oro_prevalencia.png){width=70%}

---

## 4. Estadística descriptiva y exploratoria

### 4.1 Distribución de las variables

| Variable | Media | Desv. | Mín. | Mediana | P95 | Máx. | Asimetría | % ceros |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `saldo_inicial` | 2992.82 | 1155.26 | 1000.08 | 2991.54 | 4793.11 | 4999.69 | -0.00 | 0.0 % |
| `n_envios` | 6.08 | 2.48 | 0.00 | 6.00 | 10.00 | 21.00 | 0.39 | 0.2 % |
| `suma_envios` | 2113.26 | 929.04 | 0.00 | 2043.46 | 3760.06 | 7236.33 | 0.47 | 0.2 % |
| `media_envio` | 347.33 | 67.18 | 0.00 | 347.51 | 454.88 | 597.82 | -0.25 | 0.2 % |
| `max_envio` | 517.69 | 82.55 | 0.00 | 542.53 | 595.58 | 896.40 | -1.84 | 0.2 % |
| `min_envio` | 176.43 | 80.46 | 0.00 | 153.52 | 337.14 | 597.82 | 1.52 | 0.2 % |
| `contrapartes_destino` | 6.06 | 2.47 | 0.00 | 6.00 | 10.00 | 21.00 | 0.39 | 0.2 % |
| `n_recepciones` | 6.08 | 2.61 | 0.00 | 6.00 | 10.00 | 30.00 | 0.95 | 0.3 % |
| `suma_recepciones` | 2113.26 | 942.67 | 0.00 | 2034.42 | 3782.44 | 8097.09 | 0.56 | 0.3 % |
| `media_recepcion` | 347.55 | 68.83 | 0.00 | 348.64 | 455.29 | 599.22 | -0.38 | 0.3 % |
| `max_recepcion` | 516.45 | 85.52 | 0.00 | 542.20 | 595.55 | 896.40 | -1.98 | 0.3 % |
| `min_recepcion` | 178.98 | 80.50 | 0.00 | 155.05 | 343.02 | 599.22 | 1.57 | 0.3 % |
| `contrapartes_origen` | 6.06 | 2.52 | 0.00 | 6.00 | 10.00 | 23.00 | 0.56 | 0.3 % |
| `n_tx` | 12.16 | 3.59 | 1.00 | 12.00 | 18.00 | 37.00 | 0.57 | 0.0 % |
| `n_montos_pequenos` | 0.08 | 0.54 | 0.00 | 0.00 | 0.00 | 13.00 | 12.71 | 95.9 % |
| `n_duplicados_colapsados` | 0.11 | 0.42 | 0.00 | 0.00 | 1.00 | 8.00 | 5.69 | 92.2 % |
| `dias_activos` | 11.62 | 3.26 | 1.00 | 11.00 | 17.00 | 24.00 | 0.26 | 0.0 % |
| `primer_paso` | 0.09 | 0.08 | 0.01 | 0.06 | 0.25 | 0.87 | 1.91 | 0.0 % |
| `ultimo_paso` | 0.92 | 0.08 | 0.15 | 0.95 | 1.00 | 1.00 | -1.96 | 0.0 % |
| `max_tx_en_un_dia` | 1.41 | 0.57 | 1.00 | 1.00 | 2.00 | 9.00 | 1.80 | 0.0 % |
| `pico_relativo_dia` | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.04 | 2.04 | 0.0 % |
| `intensidad_relativa` | 0.05 | 0.01 | 0.00 | 0.05 | 0.07 | 0.15 | 0.55 | 0.0 % |
| `ciclos_2` | 0.01 | 0.08 | 0.00 | 0.00 | 0.00 | 1.00 | 12.56 | 99.4 % |
| `ciclos_3` | 0.04 | 0.20 | 0.00 | 0.00 | 0.00 | 2.00 | 4.83 | 96.0 % |
| `ciclos_4` | 0.23 | 0.51 | 0.00 | 0.00 | 1.00 | 5.00 | 2.44 | 80.2 % |
| `tiene_transacciones` | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.0 % |
| `prop_montos_pequenos` | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 | 0.50 | 7.72 | 95.9 % |
| `flujo_neto` | -0.00 | 1329.58 | -5863.23 | 10.78 | 2184.43 | 5455.08 | 0.02 | 0.0 % |
| `razon_recibido_enviado` | 5.84 | 104.87 | 0.00 | 1.01 | 3.33 | 4569.89 | 25.71 | 0.3 % |
| `razon_fan_in_out` | 1.00 | 0.68 | 0.00 | 0.86 | 2.20 | 11.00 | 2.97 | 0.3 % |
| `diversidad_origen` | 1.00 | 0.06 | 0.00 | 1.00 | 1.00 | 1.00 | -15.83 | 0.3 % |
| `diversidad_destino` | 0.99 | 0.05 | 0.00 | 1.00 | 1.00 | 1.00 | -16.83 | 0.2 % |
| `duracion_actividad` | 124.19 | 17.38 | 0.00 | 128.00 | 144.00 | 148.00 | -1.35 | 0.0 % |

Casi todas las variables de conteo y monto son **asimétricas a la derecha** (asimetría positiva, colas largas): por eso el preprocesamiento aplica un
logaritmo con signo antes de estandarizar (sección 5).

![Distribuciones de las variables de Oro por clase](../reportes/figuras/etapa_oro_distribuciones.png){width=95%}

### 4.2 ¿Qué variables separan fraude de no fraude?

Para cada variable se compara la distribución en cuentas fraudulentas y no fraudulentas con la prueba **U de Mann–Whitney** (no asume normalidad), el
**δ de Cliff** como tamaño del efecto (rango −1 a 1; |δ| < 0,147 despreciable, < 0,33 pequeño, < 0,474 mediano, ≥ 0,474 grande) y se corrige por múltiples
comparaciones con **Benjamini–Hochberg**. De las 32 variables, 24 tienen p ajustado < 0,05; **con muestras grandes casi todo es
«significativo»**, así que lo informativo es el tamaño del efecto.

| Variable | Mediana fraude | Mediana no fraude | δ de Cliff | Magnitud | p ajustado (BH) | Fuga |
|:---|---:|---:|---:|:---|---:|:---:|
| `n_montos_pequenos` | 1.000 | 0.000 | 0.686 | grande | < 1e-300 | Sí |
| `prop_montos_pequenos` | 0.071 | 0.000 | 0.686 | grande | < 1e-300 | Sí |
| `n_duplicados_colapsados` | 1.000 | 0.000 | 0.596 | grande | < 1e-300 | Sí |
| `min_envio` | 92.405 | 154.930 | -0.566 | grande | 1.16e-103 | Sí |
| `diversidad_destino` | 1.000 | 1.000 | -0.309 | pequeña | < 1e-300 | No |
| `n_envios` | 7.000 | 6.000 | 0.291 | pequeña | 9.93e-29 | No |
| `n_tx` | 14.000 | 12.000 | 0.286 | pequeña | 1.42e-27 | No |
| `intensidad_relativa` | 0.056 | 0.049 | 0.281 | pequeña | 1.16e-26 | No |
| `dias_activos` | 13.000 | 11.000 | 0.254 | pequeña | 3.08e-22 | No |
| `contrapartes_destino` | 7.000 | 6.000 | 0.223 | pequeña | 2.01e-17 | No |
| `ciclos_4` | 0.000 | 0.000 | 0.207 | pequeña | 2.59e-29 | No |
| `pico_relativo_dia` | 0.007 | 0.005 | 0.206 | pequeña | 5.37e-15 | No |

Las variables de fuga encabezan el ranking (`n_montos_pequenos` (δ = 0.69), `prop_montos_pequenos` (δ = 0.69)): una separación tan limpia con variables tan simples es la huella de un artefacto del simulador y no de un comportamiento que un banco real vería; la sección 8.2 lo comprueba midiendo cuánto cae el desempeño al quitarlas. Entre las variables legítimas, las más
discriminantes son `diversidad_destino` (δ = -0.31), `n_envios` (δ = 0.29), `n_tx` (δ = 0.29).

### 4.3 Redundancia y colinealidad

Hay 13 pares de variables con |ρ de Spearman| > 0,9:

| Variable A | Variable B | ρ de Spearman |
|:---|:---|---:|
| `n_recepciones` | `contrapartes_origen` | 1.000 |
| `n_montos_pequenos` | `prop_montos_pequenos` | 1.000 |
| `n_envios` | `contrapartes_destino` | 0.997 |
| `n_tx` | `intensidad_relativa` | 0.996 |
| `flujo_neto` | `razon_recibido_enviado` | 0.981 |
| `n_tx` | `dias_activos` | 0.976 |
| `dias_activos` | `intensidad_relativa` | 0.973 |
| `n_recepciones` | `suma_recepciones` | 0.919 |
| `suma_recepciones` | `contrapartes_origen` | 0.919 |
| `suma_envios` | `contrapartes_destino` | 0.917 |
| `n_envios` | `suma_envios` | 0.917 |
| `razon_recibido_enviado` | `razon_fan_in_out` | 0.915 |
| `flujo_neto` | `razon_fan_in_out` | 0.904 |

El **VIF** (factor de inflación de la varianza) máximo es 8070 y 24 de 32 variables superan 10; el número de condición de la matriz
estandarizada es 2.51e+05. Variables con mayor VIF:

| Variable | VIF |
|:---|---:|
| `razon_fan_in_out` | 8070 |
| `n_tx` | 7779 |
| `contrapartes_origen` | 7564 |
| `n_recepciones` | 7373 |
| `n_envios` | 4806 |
| `contrapartes_destino` | 4107 |

**Implicación.** La colinealidad severa hace inestables e ininterpretables los *coeficientes* de una regresión, pero **no degrada la predicción** de una
red (que puede repartir el peso entre variables correlacionadas). Consecuencia práctica: los pesos individuales de la red no deben leerse como
«importancia de una variable»; para eso se usan las pruebas de permutación y de oclusión (secciones 8.9 y 9).

![Correlación de Spearman entre variables](../reportes/figuras/etapa_oro_correlacion.png){width=85%}

### 4.4 Estabilidad entre escenarios (PSI)

El **PSI** (índice de estabilidad poblacional) compara la distribución de cada variable entre el escenario de entrenamiento y cada escenario de prueba.
Lectura convencional: PSI < 0,10 estable; 0,10–0,25 vigilar; > 0,25 deriva importante.

| Escenario de prueba | Variable con mayor PSI | PSI | Variables con PSI > 0,25 | Variables con PSI 0,10–0,25 |
|:---|:---|---:|---:|---:|
| 20K_cycle200 | `n_duplicados_colapsados` | 0.115 | 0 | 1 |
| 20K_fanin200 | `pico_relativo_dia` | 0.151 | 0 | 1 |

![PSI por variable y escenario](../reportes/figuras/etapa_oro_psi.png){width=85%}

---

## 5. Preprocesamiento y partición

**Partición honesta** (`src/modelo_red_densa.py:171`). Se entrena en `20K_fanin200cycle200` y se prueba en `20K_fanin200, 20K_cycle200`, que son **simulaciones distintas**, no una
mezcla aleatoria de las mismas cuentas. Dentro del escenario de entrenamiento, un 20 % **estratificado** (misma proporción de fraude) forma la
**validación interna**: sirve solo para parar el entrenamiento y elegir el umbral. Resultado: 4 800 cuentas de entrenamiento (430 fraudulentas, 8.96 %) y 1 200 de validación.

**Transformación** (`src/modelo_red_densa.py:173`): (1) `signed_log` (`src/utils.py:26`), $\operatorname{sign}(x)\,\log(1+|x|)$, comprime colas largas y admite negativos (flujo neto); (2)
`StandardScaler`, $x' = (x-\mu)/\sigma$. **El escalador se ajusta solo con entrenamiento**; las demás particiones solo se transforman con esa media y desviación.
Ajustarlo con todo el conjunto filtraría información del futuro al pasado.

Verificación de la normalización (debe dar media ≈ 0 y desviación ≈ 1 en entrenamiento; en las pruebas no tiene por qué, y su desvío es justamente la deriva):

| Conjunto | máx. \|media\| por variable | desv. mínima | desv. máxima | mínimo | máximo |
|:---|---:|---:|---:|---:|---:|
| entrenamiento | 2.65e-15 | 1.000 | 1.000 | -20.06 | 15.49 |
| validacion interna | 5.84e-02 | 0.776 | 1.341 | -20.06 | 14.85 |
| prueba 20K cycle200 | 7.78e-02 | 0.745 | 1.105 | -20.06 | 14.39 |
| prueba 20K fanin200 | 5.13e-02 | 0.665 | 1.199 | -28.94 | 14.83 |

*Las variables que son constantes en el entrenamiento (`tiene_transacciones`) quedan en 0 tras estandarizar y no se cuentan en la desviación mínima, porque su desviación es 0 por definición y ocultarían si el resto quedó bien normalizado.*

---

## 6. El modelo

### 6.1 Arquitectura

Red densa totalmente conectada de 28 entradas, tres capas ocultas ReLU de 64, 32 y 16 neuronas y una neurona de salida sigmoide:

| Capa | Activación | Forma de W | Parámetros (W + b) | Total |
|:---|:---|:---|:---|---:|
| 1 | ReLU | 28 → 64 | 28×64 + 64 | 1 856 |
| 2 | ReLU | 64 → 32 | 64×32 + 32 | 2 080 |
| 3 | ReLU | 32 → 16 | 32×16 + 16 | 528 |
| 4 | Sigmoide | 16 → 1 | 16×1 + 1 | 17 |
| Total |  |  |  | 4 481 |

**Por qué esta forma:** el embudo 64 → 32 → 16 comprime la información de forma progresiva; con 4 481 parámetros y 4 800 cuentas de entrenamiento el modelo
es lo bastante pequeño para entrenarse en segundos y regularizarse bien, y lo bastante grande para aprender interacciones. Es un punto de partida
razonable, **no un óptimo demostrado**: no se hizo una búsqueda sistemática de arquitectura.

### 6.2 Decisiones de diseño y su justificación

| Decisión | Por qué |
|:---|:---|
| **ReLU** en capas ocultas | No satura para valores positivos (gradiente = 1), evita el desvanecimiento del gradiente de las sigmoides profundas; barata. |
| **Sigmoide** en la salida | Convierte el logit en un número entre 0 y 1 y, combinada con la entropía cruzada, da el gradiente simple $p-y$. |
| **Inicialización He** | Varianza $2/n_{\text{entrada}}$: mantiene la escala de las activaciones ReLU entre capas. |
| **Entropía cruzada ponderada** | Es la log-verosimilitud de un modelo de Bernoulli; los pesos de clase ($w_0$ = 0.5492, $w_1$ = 5.5814) compensan que el fraude es la minoría. |
| **Regularización L2** (λ = 1e-4) | Evita pesos grandes; penaliza $\|W\|^2$. |
| **Dropout** (0,3, invertido) | Apaga neuronas al azar al entrenar; reduce la co-adaptación. |
| **Adam** | Paso adaptativo por parámetro; converge rápido con poco ajuste. |
| **Parada temprana sobre PR-AUC de validación** | La métrica que importa con clases desbalanceadas; se restauran los mejores pesos. |
| **Línea base logística** | Para saber cuánto aporta realmente la red. |

Hiperparámetros efectivos de esta corrida:

| Hiperparámetro | Valor | Para qué sirve |
|:---|---:|:---|
| Tasa de aprendizaje (lr) | 0.001 | Tamaño del paso de Adam. |
| β₁, β₂, ε (Adam) | 0.9, 0.999, 1e-08 | Memoria del promedio del gradiente, de su cuadrado y estabilidad numérica. |
| L2 (λ) | 0.0001 | Penaliza ‖W‖² (no los sesgos). |
| Dropout | 0.3 | Fracción de neuronas ocultas apagadas en cada lote (solo al entrenar). |
| Tamaño de lote | 256 | Cuentas por actualización de pesos. |
| Épocas máximas | 200 | Tope; en la práctica manda la parada temprana. |
| Paciencia | 15 | Épocas sin mejorar PR-AUC de validación antes de parar. |
| Semilla | 42 | Inicialización, partición y mezcla de lotes (reproducible). |

**Backends.** El modelo desplegado en esta corrida usa el backend **numpy**. El proyecto también admite Keras/TensorFlow (que añade
*BatchNormalization* tras las dos primeras capas) y scikit-learn; las cifras de este documento corresponden al backend indicado y la guía
de sustentación explica el código del backend NumPy, que es el que permite ver cada gradiente.

---

## 7. Entrenamiento: la evidencia

Esta sección responde «¿cómo sé que la red realmente aprendió y que el entrenamiento fue correcto?». Todo sale de `reportes/log_entrenamiento.csv`
y `reportes/diagnostico_entrenamiento.json`, producidos por `src/diagnostico_entrenamiento.py` sobre el mismo modelo desplegado.

### 7.1 Curvas de aprendizaje

El entrenamiento duró 81 épocas (1.47 s); la parada temprana se activó tras 15 épocas sin mejorar y se restauró la época 66 (★).
La pérdida de entrenamiento bajó de 0.6713 a 0.4371; la de validación, de 0.6664 a 0.4888 (en la mejor época) y 0.4915 al final.

| Época | J entrenamiento | J validación | Exactitud ent. | Exactitud val. | Exactitud balanc. val. | PR-AUC val. | ‖∇J‖ global |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6713 | 0.6664 | 0.5819 | 0.5633 | 0.6391 | 0.2296 | 1.3204 |
| 2 | 0.6593 | 0.6577 | 0.5288 | 0.5308 | 0.6713 | 0.2688 | 0.8814 |
| 3 | 0.6602 | 0.6591 | 0.5040 | 0.5167 | 0.6802 | 0.2729 | 0.7445 |
| 5 | 0.6456 | 0.6452 | 0.5950 | 0.5917 | 0.7172 | 0.3015 | 0.6055 |
| 10 | 0.5902 | 0.5979 | 0.7152 | 0.6933 | 0.7397 | 0.3935 | 0.5217 |
| 20 | 0.4978 | 0.5196 | 0.8400 | 0.8133 | 0.7473 | 0.5183 | 0.4968 |
| 30 | 0.4773 | 0.5019 | 0.8540 | 0.8275 | 0.7509 | 0.5755 | 0.4498 |
| 40 | 0.4639 | 0.4945 | 0.8500 | 0.8275 | 0.7425 | 0.5797 | 0.4114 |
| 50 | 0.4562 | 0.4949 | 0.8490 | 0.8275 | 0.7592 | 0.5814 | 0.4433 |
| 60 | 0.4511 | 0.4897 | 0.8527 | 0.8383 | 0.7652 | 0.5835 | 0.3810 |
| 66 ★ | 0.4454 | 0.4888 | 0.8567 | 0.8375 | 0.7647 | 0.5902 | 0.3827 |
| 81 | 0.4371 | 0.4915 | 0.8517 | 0.8267 | 0.7546 | 0.5828 | 0.3876 |

*Exactitud con corte 0,5 sobre puntajes entrenados con pesos de clase: no es comparable con la exactitud del umbral operativo; se muestra para evidenciar que la red aprende.*

![Curvas de aprendizaje: pérdida, exactitud y PR-AUC por época](../reportes/figuras/curvas_aprendizaje.png){width=95%}

**Lectura.** (1) La pérdida de entrenamiento y la de validación bajan juntas al inicio: la red aprende señal y no memoriza. (2) La brecha final entre validación y entrenamiento es
de 0.054 (hay sobreajuste leve; la pérdida de entrenamiento se mide con el dropout apagado, así que la comparación es justa); la regularización L2, el dropout y la parada temprana existen para controlar esa brecha. (3) El PR-AUC de validación se estabiliza cerca de la época
66, y seguir entrenando solo mejora la pérdida de entrenamiento.

### 7.2 Gradientes: ¿se desvanecen o explotan?

La retropropagación entrega, para cada capa, el gradiente $\partial J/\partial W^{[l]}$. Su norma por capa y época es la prueba directa de
que las señales de error llegan a las primeras capas.

| Capa | Forma | ‖dW‖ época 1 | ‖dW‖ época 81 | Cociente final/inicial | ‖ΔW‖/‖W‖ final |
|:---|:---|---:|---:|---:|---:|
| 1 | 28→64 | 0.5835 | 0.2564 | 0.44 | 8.22e-04 |
| 2 | 64→32 | 0.9060 | 0.2245 | 0.25 | 1.03e-03 |
| 3 | 32→16 | 0.6284 | 0.1326 | 0.21 | 7.48e-04 |
| 4 | 16→1 | 0.4327 | 0.1282 | 0.30 | 4.53e-04 |

La razón entre la norma del gradiente de la capa 1 y la de la capa de salida al final es 2.00. Un valor del orden de 1 indica que **no hay desvanecimiento** (que sería ≪ 1) ni
**explosión** (≫ 1). La razón $\|\Delta W\|/\|W\|$ (última columna de la tabla) es el tamaño relativo de cada actualización: valores muy por debajo de 1 indican pasos pequeños y estables; valores cercanos a 1 indicarían saltos que desestabilizan el aprendizaje.

![Norma del gradiente y razón de actualización por capa](../reportes/figuras/gradientes_por_capa.png){width=95%}

### 7.3 Neuronas ReLU «muertas»

Una neurona ReLU está muerta si su preactivación es ≤ 0 para todos los ejemplos: no aporta y su gradiente es cero para siempre. Fracción de neuronas muertas
al final por capa oculta: 0.0 %, 0.0 %, 0.0 %; el máximo observado en cualquier época fue 6.2 %.

### 7.4 *Gradient checking*: la retropropagación es correcta

Se comparó el gradiente analítico (retropropagación) con el numérico (diferencias centrales, $\varepsilon = 10^{-6}$) de 20 parámetros de la red **ya entrenada**,
con datos reales (`src/diagnostico_entrenamiento.py:95`). Error relativo máximo: **8.79e-07**; mediana: 4.59e-09. Un valor < 1e-5 se considera una implementación correcta.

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

### 7.5 Pesos y gradientes de un lote real

Estadísticas de los pesos entrenados y del gradiente de un lote real de 256 cuentas (28 fraudulentas, pérdida del lote 0.5562):

| Capa | Forma | Parám. | media W | desv. W | mín. W | máx. W | ‖W‖ | ‖b‖ | ‖dW‖ (lote real) | \|W\| < 0,01 |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28×64 | 1 856 | -0.0068 | 0.2482 | -0.883 | 0.863 | 10.510 | 0.908 | 0.1852 | 3.63 % |
| 2 | 64×32 | 2 080 | -0.0122 | 0.1701 | -0.543 | 0.608 | 7.718 | 0.429 | 0.1634 | 0.63 % |
| 3 | 32×16 | 528 | -0.0022 | 0.2320 | -0.602 | 0.836 | 5.250 | 0.594 | 0.0851 | 0.39 % |
| 4 | 16×1 | 17 | -0.0439 | 0.3018 | -0.638 | 0.568 | 1.220 | 0.102 | 0.0945 | 0.00 % |

*Por qué ‖dW‖ de esta tabla no coincide con la de la sección 7.2:* aquí el gradiente se calcula con el dropout apagado sobre **un solo** lote, mientras que en 7.2 es el promedio de todos los
mini-lotes de la época con el dropout encendido (cada lote con su propia máscara). Son dos mediciones distintas del mismo objeto y no tienen por qué dar el mismo número.

### 7.6 Reproducibilidad

Reentrenar con la misma semilla (42) y partición reproduce los pesos del modelo guardado: coincide exactamente (diferencia máxima 0.0e+00). El motor además **verifica el SHA-256**
del archivo de pesos al cargarlo y se niega a puntuar si no coincide con `modelos/metadatos.json`.

---

## 8. Evaluación

### 8.1 Métricas y por qué estas

Con una clase positiva rara, **la exactitud engaña** (un modelo que dice «nadie es fraude» acierta > 90 %). Se usan: **PR-AUC** (área bajo la curva precisión–recall;
su línea base es la prevalencia), **ROC-AUC** (probabilidad de ordenar un fraude por encima de un no fraude), **precisión** y **recall** al umbral, **F1**,
**especificidad**, y **recall/precisión en el top 5 %** (lo que revisaría cumplimiento con capacidad limitada) (`src/modelo_red_densa.py:133`).

### 8.2 Resultados con y sin variables de fuga

| Variables | Modelo | Conjunto | Prevalencia | PR-AUC | Lift (PR-AUC / prev.) | ROC-AUC | Recall top 5 % | Precisión top 5 % |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| con fuga | logística | validación interna | 9.00 % | 0.912 | 10.1× | 0.955 | 55.6 % | 100.0 % |
| con fuga | logística | prueba 20K_cycle200 | 2.28 % | 0.938 | 41.1× | 0.985 | 94.2 % | 43.0 % |
| con fuga | logística | prueba 20K_fanin200 | 6.68 % | 0.895 | 13.4× | 0.948 | 74.3 % | 99.3 % |
| con fuga | red densa | validación interna | 9.00 % | 0.912 | 10.1× | 0.955 | 55.6 % | 100.0 % |
| con fuga | red densa | prueba 20K_cycle200 | 2.28 % | 0.936 | 41.0× | 0.992 | 94.2 % | 43.0 % |
| con fuga | red densa | prueba 20K_fanin200 | 6.68 % | 0.898 | 13.4× | 0.950 | 74.6 % | 99.7 % |
| sin fuga (desplegado) | logística | validación interna | 9.00 % | 0.553 | 6.1× | 0.855 | 38.9 % | 70.0 % |
| sin fuga (desplegado) | logística | prueba 20K_cycle200 | 2.28 % | 0.209 | 9.1× | 0.935 | 46.7 % | 21.3 % |
| sin fuga (desplegado) | logística | prueba 20K_fanin200 | 6.68 % | 0.573 | 8.6× | 0.832 | 53.4 % | 71.3 % |
| sin fuga (desplegado) | red densa | validación interna | 9.00 % | 0.590 | 6.6× | 0.846 | 44.4 % | 80.0 % |
| sin fuga (desplegado) | red densa | prueba 20K_cycle200 | 2.28 % | 0.222 | 9.7× | 0.942 | 51.1 % | 23.3 % |
| sin fuga (desplegado) | red densa | prueba 20K_fanin200 | 6.68 % | 0.597 | 8.9× | 0.823 | 55.6 % | 74.3 % |

Caída de PR-AUC al quitar las variables de fuga:

| Modelo | Conjunto | PR-AUC con fuga | PR-AUC sin fuga | Caída |
|:---|:---|---:|---:|---:|
| logistica | prueba_20K_cycle200 | 0.938 | 0.209 | 0.730 |
| logistica | prueba_20K_fanin200 | 0.895 | 0.573 | 0.322 |
| logistica | validacion_interna | 0.912 | 0.553 | 0.359 |
| red_densa | prueba_20K_cycle200 | 0.936 | 0.222 | 0.713 |
| red_densa | prueba_20K_fanin200 | 0.898 | 0.597 | 0.300 |
| red_densa | validacion_interna | 0.912 | 0.590 | 0.322 |

**Interpretación.** La caída mide cuánto del desempeño «con fuga» era un artefacto del simulador. El modelo desplegado es el **sin fuga**, porque es el único cuyo desempeño
tendría sentido fuera de AMLSim (donde no hay motivo para que los montos pequeños y los duplicados exactos delaten al fraude).

![Curvas precisión–recall de los dos modelos en los escenarios de prueba](../reportes/figuras/curvas_precision_recall.png){width=95%}

### 8.3 Umbral operativo y matriz de confusión

El umbral **ALTO** (0.8114) es el que maximiza F1 sobre la validación interna (`src/modelo_red_densa.py:127`); el **MEDIO** (0.4928) es el percentil 80 de los puntajes de validación (el 20 % superior),
y debe ajustarse a la capacidad de revisión de cumplimiento (`src/modelo_red_densa.py:234`).

| Conjunto | Umbral | Alertas | % alertas | TP | FP | FN | TN | Precisión | Recall | Especificidad | F1 | Exactitud | Exactitud balanc. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validación interna | 0.811 | 56 | 4.67 % | 48 | 8 | 60 | 1084 | 85.7 % | 44.4 % | 99.27 % | 0.585 | 0.9433 | 0.719 |
| prueba 20K_cycle200 | 0.811 | 57 | 0.95 % | 18 | 39 | 119 | 5824 | 31.6 % | 13.1 % | 99.33 % | 0.186 | 0.9737 | 0.562 |
| prueba 20K_fanin200 | 0.811 | 261 | 4.35 % | 221 | 40 | 180 | 5559 | 84.7 % | 55.1 % | 99.29 % | 0.668 | 0.9633 | 0.772 |

![Matrices de confusión al umbral operativo](../reportes/figuras/matrices_confusion.png){width=95%}

**Lectura.** El umbral se eligió con la prevalencia de validación (9.00 %). En `20K_cycle200` la prevalencia es 2.28 %: al cambiar la proporción de negativos por positivo, los mismos
falsos positivos relativos cambian la precisión (31.6 %), y el recall (13.1 %) dice cuántos fraudes de ese escenario supera el umbral fijado en otro. La diferencia con la validación
es el **traslado entre escenarios** (otra prevalencia y otra mezcla de patrones), no un error de cálculo; una explicación posible, que este documento no demuestra, es que la red entrenada con ambos
patrones no los reconoce igual de bien cuando aparece uno solo. Para comparar sin depender del umbral conviene mirar PR-AUC y ROC-AUC (sección 8.2).

### 8.4 Curvas ROC y precisión–recall

![Curvas ROC y precisión–recall en los escenarios de prueba (red vs logística)](../reportes/figuras/roc_pr_prueba.png){width=95%}

### 8.5 Distribución de los puntajes

![Distribución del puntaje por clase en cada conjunto](../reportes/figuras/distribucion_puntajes.png){width=95%}

Una buena separación se ve como dos masas distintas: no fraude concentrado cerca de 0 y fraude desplazado hacia 1. El traslape entre ambas es la zona de decisión difícil y la razón de que
exista un nivel MEDIO.

### 8.6 Análisis de umbral y costo

Mover el umbral intercambia falsos negativos (fraude no detectado) por falsos positivos (revisión innecesaria). Barrido en `20K_fanin200` (el umbral desplegado es 0.8114; la fila 0,81 es la más cercana):

| Umbral | Alertas | TP | FP | FN | Precisión | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 5 634 | 397 | 5237 | 4 | 7.0 % | 99.0 % | 0.132 |
| 0.20 | 4 410 | 368 | 4042 | 33 | 8.3 % | 91.8 % | 0.153 |
| 0.30 | 2 764 | 329 | 2435 | 72 | 11.9 % | 82.0 % | 0.208 |
| 0.40 | 1 701 | 291 | 1410 | 110 | 17.1 % | 72.6 % | 0.277 |
| 0.50 | 1 057 | 258 | 799 | 143 | 24.4 % | 64.3 % | 0.354 |
| 0.60 | 575 | 234 | 341 | 167 | 40.7 % | 58.4 % | 0.480 |
| 0.70 | 354 | 225 | 129 | 176 | 63.6 % | 56.1 % | 0.596 |
| 0.80 | 269 | 221 | 48 | 180 | 82.2 % | 55.1 % | 0.660 |
| 0.81 | 263 | 221 | 42 | 180 | 84.0 % | 55.1 % | 0.666 |
| 0.90 | 233 | 213 | 20 | 188 | 91.4 % | 53.1 % | 0.672 |

![Curvas de precisión, recall y F1 según el umbral](../reportes/figuras/curvas_umbral.png){width=95%}

**Costo.** Si un falso negativo cuesta $r$ veces un falso positivo, el umbral que minimiza el costo $r\cdot FN + FP$ en `20K_fanin200` es: con $r=1$, 0.90 (233 alertas, recall 53.1 %); con $r=10$,
0.81 (263 alertas, recall 55.1 %, precisión 84.0 %); con $r=50$, 0.14 (5 239 alertas, recall 97.5 %, precisión 7.5 %).
A mayor relación de costos conviene alertar más, y la precisión mínima aceptable para que una alerta valga la pena es $1/(1+r)$ (para $r=10$, 9.1 %). La pestaña *Umbral y costo* de la interfaz permite editar estos costos
y ver el punto óptimo; **los costos reales los debe fijar cumplimiento**, no el modelo.

### 8.7 Red densa frente a regresión logística

Para saber si la complejidad se justifica se comparan ambos modelos con 10 semillas (mismas particiones) y tres herramientas distintas, porque cada una responde algo diferente:

1. **Prueba de Wilcoxon por pares** sobre las 10 semillas (¿la diferencia es consistente?) con el IC 95 % de la diferencia media (t de Student).
2. **Bootstrap por cuentas** (1 000 remuestreos) de la diferencia de PR-AUC y de recall@top 5 % (¿cuánta incertidumbre trae la muestra de prueba?).
3. **McNemar exacto** sobre los aciertos al umbral (¿difieren en las mismas cuentas?).

**Multisemilla (Wilcoxon):**

| Variables | Conjunto | Métrica | Red (media ± sd) | Logística (media ± sd) | Δ red − log | IC 95 % de Δ | p Wilcoxon | Semillas donde gana la red |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| con fuga | 20K_cycle200 | PR-AUC | 0.9360 ± 0.0055 | 0.9408 ± 0.0016 | -0.0048 | [-0.0083; -0.0014] | 0.0195 | 2/10 |
| con fuga | 20K_cycle200 | ROC-AUC | 0.9911 ± 0.0017 | 0.9869 ± 0.0013 | 0.0042 | [0.0027; 0.0057] | 0.0020 | 10/10 |
| con fuga | 20K_cycle200 | Recall@top 5 % | 0.9453 ± 0.0052 | 0.9467 ± 0.0035 | -0.0015 | [-0.0056; 0.0027] | 1.0000 | 2/10 |
| con fuga | 20K_fanin200 | PR-AUC | 0.8956 ± 0.0044 | 0.8947 ± 0.0016 | 0.0009 | [-0.0014; 0.0032] | 0.1934 | 8/10 |
| con fuga | 20K_fanin200 | ROC-AUC | 0.9482 ± 0.0027 | 0.9479 ± 0.0014 | 0.0003 | [-0.0010; 0.0016] | 0.3750 | 6/10 |
| con fuga | 20K_fanin200 | Recall@top 5 % | 0.7439 ± 0.0024 | 0.7431 ± 0.0020 | 0.0007 | [-0.0018; 0.0033] | 0.5469 | 6/10 |
| sin fuga | 20K_cycle200 | PR-AUC | 0.2131 ± 0.0119 | 0.2123 ± 0.0055 | 0.0008 | [-0.0068; 0.0084] | 0.8457 | 3/10 |
| sin fuga | 20K_cycle200 | ROC-AUC | 0.9393 ± 0.0054 | 0.9340 ± 0.0028 | 0.0053 | [0.0019; 0.0087] | 0.0098 | 9/10 |
| sin fuga | 20K_cycle200 | Recall@top 5 % | 0.5066 ± 0.0169 | 0.4891 ± 0.0150 | 0.0175 | [0.0023; 0.0327] | 0.0488 | 8/10 |
| sin fuga | 20K_fanin200 | PR-AUC | 0.6030 ± 0.0037 | 0.5720 ± 0.0067 | 0.0309 | [0.0250; 0.0369] | 0.0020 | 10/10 |
| sin fuga | 20K_fanin200 | ROC-AUC | 0.8238 ± 0.0038 | 0.8319 ± 0.0023 | -0.0081 | [-0.0102; -0.0061] | 0.0020 | 0/10 |
| sin fuga | 20K_fanin200 | Recall@top 5 % | 0.5559 ± 0.0046 | 0.5377 ± 0.0065 | 0.0182 | [0.0115; 0.0249] | 0.0020 | 10/10 |

Resumen sin variables de fuga (el modelo desplegado):

- `20K_cycle200`, PR-AUC: Δ = 0.0008 (IC 95 %: -0.0068 a 0.0084; p de Wilcoxon = 0.8457; la red gana en 3 de 10 semillas) → sin diferencia significativa
- `20K_cycle200`, ROC-AUC: Δ = 0.0053 (IC 95 %: 0.0019 a 0.0087; p de Wilcoxon = 0.0098; la red gana en 9 de 10 semillas) → **la red es mejor, con significancia**
- `20K_cycle200`, Recall@top 5 %: Δ = 0.0175 (IC 95 %: 0.0023 a 0.0327; p de Wilcoxon = 0.0488; la red gana en 8 de 10 semillas) → **la red es mejor, con significancia**
- `20K_fanin200`, PR-AUC: Δ = 0.0309 (IC 95 %: 0.0250 a 0.0369; p de Wilcoxon = 0.0020; la red gana en 10 de 10 semillas) → **la red es mejor, con significancia**
- `20K_fanin200`, ROC-AUC: Δ = -0.0081 (IC 95 %: -0.0102 a -0.0061; p de Wilcoxon = 0.0020; la red gana en 0 de 10 semillas) → **la logística es mejor, con significancia**
- `20K_fanin200`, Recall@top 5 %: Δ = 0.0182 (IC 95 %: 0.0115 a 0.0249; p de Wilcoxon = 0.0020; la red gana en 10 de 10 semillas) → **la red es mejor, con significancia**

**Bootstrap de la diferencia (red − logística):**

| Variables | Conjunto | Cantidad | Estimado | IC 95 % bootstrap | El IC excluye 0 |
|:---|:---|:---|---:|---:|:---:|
| con fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | -0.0028 | [-0.0122; 0.0054] | No |
| con fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.0000 | [0.0000; 0.0000] | No |
| con fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 0.0024 | [-0.0033; 0.0081] | No |
| con fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | 0.0034 | [-0.0001; 0.0131] | No |
| sin fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | 0.0115 | [-0.0189; 0.0400] | No |
| sin fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.0390 | [-0.0331; 0.1128] | No |
| sin fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 0.0248 | [-0.0017; 0.0523] | No |
| sin fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | 0.0220 | [0.0000; 0.0490] | No |

**McNemar:**

| Variables | Conjunto | Red acierta, logística falla | Logística acierta, red falla | p (McNemar exacto) |
|:---|:---|---:|---:|---:|
| con fuga | 20K_cycle200 | 8 | 7 | 1.0000 |
| con fuga | 20K_fanin200 | 12 | 7 | 0.3593 |
| sin fuga | 20K_cycle200 | 108 | 28 | 2.78e-12 |
| sin fuga | 20K_fanin200 | 77 | 11 | 2.40e-13 |

> **Advertencia sobre McNemar.** La prueba supone observaciones independientes; aquí las cuentas pertenecen a una **red** de transacciones y no son independientes, de modo que los p-valores
> de McNemar son **optimistas**. Se reportan por completitud, pero las conclusiones se apoyan en Wilcoxon sobre semillas y en el bootstrap.

**Conclusión honesta.** El resultado es mixto: la red gana con significancia en 4 de las 6 comparaciones (sin fuga) y pierde con significancia en 1. No hay un ganador uniforme. En el mejor de los casos la ganancia de PR-AUC es de unos pocos puntos; si el costo de operar y explicar una red es relevante, la logística sigue siendo una alternativa seria.
No se debe afirmar que «la red es mucho mejor» sin mirar estos intervalos.

### 8.8 Calibración y corrección por prevalencia

Un puntaje es **calibrado** si, entre las cuentas con puntaje ≈ 0,3, aproximadamente el 30 % son fraude. Se mide con el **error de calibración esperado (ECE)** y el **puntaje de Brier**.
El entrenamiento con **pesos de clase «balanced»** equivale a mostrarle a la red un mundo con 50 % de fraude, de modo que sus puntajes están **inflados** frente a la prevalencia real. La corrección de prior
(`src/motor_riesgo.py:130`) deshace ese cambio en las odds:

$$\text{odds}_{\text{real}} = \text{odds}_{\text{modelo}} \times \frac{\pi}{1-\pi}, \qquad \frac{\pi}{1-\pi} = 0.0984 \quad (\pi = 0.0896)$$

| Conjunto | Prevalencia real | Prob. media (puntaje crudo) | ECE crudo | Brier crudo | Prob. media (ajustada) | ECE ajustado | Brier ajustado |
|:---|---:|---:|---:|---:|---:|---:|---:|
| validación interna | 9.00 % | 34.6 % | 0.256 | 0.1310 | 8.7 % | 0.009 | 0.0513 |
| prueba 20K_cycle200 | 2.28 % | 31.6 % | 0.293 | 0.1222 | 5.6 % | 0.033 | 0.0219 |
| prueba 20K_fanin200 | 6.68 % | 33.5 % | 0.268 | 0.1275 | 8.4 % | 0.021 | 0.0345 |

![Curvas de calibración: puntaje crudo vs probabilidad ajustada](../reportes/figuras/calibracion.png){width=95%}

**Lectura.** El puntaje crudo sirve para **ordenar** (ranking) pero no para decir «esta cuenta tiene X % de probabilidad». La **probabilidad ajustada** corrige la escala global con la prevalencia de entrenamiento; **no es una
calibración empírica**, y si la prevalencia real difiere de la de entrenamiento (como en `20K_cycle200`) aún queda un desfase. Para una calibración estricta habría que ajustar una regresión isotónica o de Platt sobre datos reales de la entidad.

### 8.9 Importancia de las variables (permutación)

Se baraja cada variable y se mide cuánto cae la PR-AUC (`src/modelo_red_densa.py:148`), con 5 repeticiones. Variables más influyentes en el modelo desplegado:

| Variable | Caída de PR-AUC al barajarla | Desv. |
|:---|---:|---:|
| `ciclos_3` | 0.1622 | 0.0036 |
| `ciclos_4` | 0.0621 | 0.0059 |
| `media_envio` | 0.0610 | 0.0091 |
| `media_recepcion` | 0.0527 | 0.0080 |
| `max_recepcion` | 0.0431 | 0.0011 |
| `max_envio` | 0.0356 | 0.0014 |
| `intensidad_relativa` | 0.0317 | 0.0055 |
| `contrapartes_destino` | 0.0285 | 0.0078 |
| `diversidad_origen` | 0.0266 | 0.0029 |
| `razon_recibido_enviado` | 0.0159 | 0.0009 |
| `ultimo_paso` | 0.0143 | 0.0030 |
| `n_envios` | 0.0137 | 0.0034 |

![Importancia por permutación](../reportes/figuras/importancia_variables.png){width=80%}

**Cautelas.** (1) Es importancia **predictiva**, no causal. (2) Con variables muy correlacionadas (sección 4.3) la importancia se reparte o se subestima: barajar una variable deja a su «gemela» intacta.
(3) Las variables más influyentes son `ciclos_3` (0.162), `ciclos_4` (0.062), `media_envio` (0.061); si son variables de monto, el modelo depende de **proxies de tamaño de la operación** y conviene revisarlo antes de usarlo con clientes cuyo volumen típico sea muy distinto.

---

## 9. Integración: del modelo al uso

El modelo no queda en un cuaderno: es un **motor** (`src/motor_riesgo.py:56`) que recibe cuentas y transacciones nuevas **sin etiqueta** y devuelve puntaje, nivel y razones.

| Componente | Archivo | Qué hace | Cómo se prueba |
|:---|:---|:---|:---|
| Motor de riesgo | `src/motor_riesgo.py:56` | Valida la entrada con las mismas reglas de Plata (T1–T5) `src/motor_riesgo.py:98`, calcula las variables de Oro, normaliza, puntúa, asigna nivel y razones; verifica el SHA-256 del modelo | `tests/prueba_integracion.py` |
| Auditoría de una cuenta | `src/motor_riesgo.py:178` | Devuelve variables crudas → log → estandarizadas → activaciones de cada capa → neurona de salida | `tests/prueba_simulador.py` |
| Explicación local | `src/motor_riesgo.py:246` | Oclusión: cuánto baja el logit si cada variable se lleva al promedio de entrenamiento (aproximación local, **no es SHAP**) | `tests/prueba_simulador.py` |
| Monitoreo de deriva | `src/motor_riesgo.py:225` | PSI de cada variable y del puntaje frente a la referencia de entrenamiento: ESTABLE / VIGILAR / ALERTA | `tests/prueba_integracion.py` |
| Simulador de cuenta | `src/simulador.py:83` | Convierte parámetros de comportamiento en transacciones explícitas, las inyecta en un fondo real y las puntúa con el motor completo | `tests/prueba_simulador.py` |
| Interfaz web | `src/interfaz.py:56` | Ocho pestañas: simulador, lote, etapas, desempeño, umbral y costo, entrenamiento, laboratorio, documentos | `tests/prueba_interfaz.py` |
| Proceso por lotes | `src/puntuar_lote.py:19` | CSV de cuentas y transacciones → `alertas_<fecha>.csv` + `informe_<fecha>.json` (trazabilidad) | `tests/prueba_integracion.py` |
| API REST | `src/api.py:74` | `POST /puntuar` con clave en cabecera, límites de tamaño y registro solo de conteos | despliegue (`Dockerfile`) |

**Casos de demostración del simulador** (fondo `20K_fanin200`). Se calculan con los datos y se **verifican con el motor real**; esto es lo que el motor devuelve hoy:

| Caso | Remitentes | Tx por remitente | Destinatarios | Largo de ciclo | Días de actividad | Puntaje de la red | Prob. ajustada por prevalencia | Nivel |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| normal | 6 | 1 | 6 | 0 | 136 | 0.1777 | 2.08 % | BAJO |
| sospechoso | 9 | 2 | 1 | 3 | 3 | 0.9994 | 99.44 % | ALTO |
| pitufeo | 12 | 1 | 1 | 0 | 4 | 0.3251 | 4.52 % | BAJO |
| triangulacion | 1 | 1 | 1 | 3 | 5 | 0.6859 | 17.69 % | MEDIO |

Los casos «normal» y «sospechoso» se **escalan hasta caer** en BAJO y ALTO respectivamente. Los otros dos son tipologías «de libro de texto» sin ajuste, y es importante leerlos con honestidad:
un pitufeo de 12 remitentes en 4 días obtiene 0.325 (BAJO) y una triangulación con ciclo de 3 cuentas 0.686 (MEDIO). No es un error de cálculo. Una explicación plausible, que este documento no demuestra, es que el modelo
aprendió de los patrones de ESTE simulador y combina muchas señales a la vez, de modo que una tipología aislada no basta para llegar a ALTO. Es una limitación a comunicar, no a ocultar (sección 11).

---

## 10. Conclusiones

1. **El proceso de datos es verificable de punta a punta.** Bronce conserva el dato crudo con huella SHA-256; Plata aplica reglas explícitas, no borra en silencio y falla si una validación no pasa (22 de 22); Oro no usa la etiqueta.
2. **La red aprende de forma auditable:** la razón entre la norma del gradiente de la capa 1 y la de salida es 2.00 (un valor del orden de 1 indica ni desvanecimiento ni explosión; sección 7.2), la fracción final de neuronas ReLU muertas por capa es 0.0 %, 0.0 %, 0.0 %, la retropropagación coincide con el gradiente numérico (error máximo 8.79e-07) y el entrenamiento se reproduce con la misma semilla.
3. **El desempeño debe leerse con honestidad:** PR-AUC de 0.597 / 0.222 en dos escenarios no vistos, frente a prevalencias de 6.68 % / 2.28 % (lift 8.9× / 9.7×).
   Quitar las variables de fuga baja la PR-AUC de la red en `20K_cycle200` de 0.936 a 0.222: esa diferencia es lo que aportaban los artefactos del simulador y no comportamiento transaccional.
4. **La ventaja de la red sobre la logística es modesta** y depende del escenario y de la métrica. La red es una herramienta legítima, pero su justificación es de tipo «mejor ordenamiento marginal», no «cambio de categoría».
5. **El puntaje no es una probabilidad.** Es un ranking; la probabilidad ajustada por prevalencia es una aproximación de escala, no una calibración.
6. **Uso recomendado:** como **priorizador** de la cola de revisión de cumplimiento, con el umbral y los costos definidos por el área, supervisión humana de toda decisión y monitoreo de deriva (PSI) en producción.

---

## 11. Limitaciones y riesgos

- **Datos simulados.** AMLSim fabrica los patrones que luego el modelo aprende. El desempeño aquí **no** estima el desempeño en una entidad real, donde el lavado es más heterogéneo, la etiqueta es incompleta y el dato viene con otros defectos.
- **Etiqueta de simulador.** `isFraud` marca participación en un patrón inyectado, no un delito confirmado. No hay «verdad de terreno» judicial.
- **Fuga de información.** Las 5 variables de fuga se excluyeron del modelo desplegado, pero pueden existir otros artefactos del simulador no identificados. La caída de desempeño al quitarlas es una cota, no una garantía.
- **Generalización entre escenarios.** El umbral y la mezcla de patrones del entrenamiento no se trasladan igual a un escenario con otra prevalencia o con un solo patrón (sección 8.3).
- **Casos de libro de texto que puntúan por debajo de ALTO.** Por ejemplo, el caso `pitufeo` del simulador obtiene BAJO y `triangulacion`, MEDIO (sección 9).
- **Cuentas sin transacciones.** Una cuenta que no transa queda **fuera de lo que la red vio al entrenar** (en el escenario de entrenamiento hay 0 cuentas sin transacciones). El motor la marca con `sin_transacciones = sí`, pero el puntaje que
  le da la red (0.9998, nivel ALTO) **no tiene significado**: debe tratarse aparte con una regla de negocio y no leerse como riesgo.
- **Calibración.** El puntaje crudo no es probabilidad; la corrección por prevalencia es una aproximación (sección 8.8).
- **Independencia.** Las cuentas forman una red; McNemar y cualquier intervalo que suponga independencia son optimistas.
- **Dependencia de montos.** Las variables más importantes por permutación son `ciclos_3` (0.162), `ciclos_4` (0.062), `media_envio` (0.061) en esta corrida y `media_envio` (0.611), `max_envio` (0.518), `diversidad_origen` (0.318) en la corrida del Anexo A; cuando dominan variables de monto, pueden ser un proxy del tamaño del cliente.
- **Sin análisis de equidad.** El modelo no usa atributos personales ni demográficos (solo comportamiento transaccional), pero no se evaluó impacto desigual entre segmentos de clientes.
- **Explicabilidad aproximada.** La oclusión es una explicación local simple; no cumple las propiedades de SHAP.
- **Deriva temporal.** El modelo asume una ventana comparable a la de entrenamiento (149 días); el motor advierte si la ventana difiere en más de 60 días.

---

## 12. Reproducibilidad

```bash
pip install -r requirements.txt
python src/pipeline.py --origen AMLSim-master.zip --backend numpy    # todo el pipeline + pruebas + documentos
python src/interfaz.py                                              # interfaz en http://127.0.0.1:8765
```

- **Semilla única** (`SEMILLA = 42`) para partición, inicialización y mezcla de lotes.
- **Versión y huella** del modelo en `modelos/metadatos.json`: versión `2026.11.27-1936`, SHA-256 `6ca0478078d2d8b9…`.
- **Pruebas automáticas** en `tests/` (reglas de Plata, retropropagación con *gradient checking*, integración del motor, simulador, interfaz, laboratorio XOR en el navegador y generación de etapas).
- **Los documentos se regeneran solos:** `python src/generar_documentacion.py` lee `reportes/` y `modelos/`; si cambian los datos o el código, cambian las cifras y las referencias `archivo:línea`.

---

## Anexo A. Resultados de la corrida con datos oficiales de AMLSim (entregados por el autor)

Este anexo reproduce, **sin modificar**, las tablas del archivo `docs/anexos/informe_resultados_corrida_oficial.md`: el informe de la corrida del autor con los datos oficiales de AMLSim (backend NumPy, 10 semillas). **Son las cifras de referencia.** Las secciones 1 a 12 de este documento describen la corrida cuyos datos se indican en la portada (datos SINTÉTICOS con el esquema de AMLSim); las dos corridas usan el mismo código, y por eso sus cifras no deben mezclarse.

**Lectura del anexo** (calculada desde las tablas de abajo):

- **Desempeño sin variables de fuga (el modelo desplegado).** `20K_cycle200`: PR-AUC de la red 0.716 frente a 0.704 de la logística (diferencia 0.011, IC 95 % de 0.003 a 0.019, p de Wilcoxon 0.020); la prevalencia es 4.7 %, así que la red es unas 15 veces mejor que el azar; `20K_fanin200`: PR-AUC de la red 0.773 frente a 0.763 de la logística (diferencia 0.010, IC 95 % de 0.007 a 0.013, p de Wilcoxon 0.002); la prevalencia es 4.8 %, así que la red es unas 16 veces mejor que el azar.
- **Efecto de las variables de fuga en la red.** en `20K_cycle200` la PR-AUC pasa de 0.789 a 0.716 (caída de 0.073); en `20K_fanin200` la PR-AUC pasa de 0.782 a 0.773 (caída de 0.010).
- **Calibración.** En `20K_cycle200` el puntaje crudo predice en promedio 26.0 % de fraude cuando la frecuencia real es 4.7 % (unas 5.5 veces más) y el ECE es 0.213: el puntaje **no** es una probabilidad.
- **Variables que más importan (permutación).** `media_envio` (0.611), `max_envio` (0.518), `diversidad_origen` (0.318). Si dominan variables de monto y de contrapartes, la red depende del tamaño de la actividad, lo que puede ser un proxy del tamaño del cliente.

Entrenamiento: `20K_fanin200cycle200`. Prueba: los demás escenarios.

### A.1 Variables más discriminantes (Cliff's delta, escenario de entrenamiento)

| variable | mediana_fraude | mediana_no_fraude | cliffs_delta | magnitud | p_ajustado_BH | es_variable_de_fuga |
|---|---|---|---|---|---|---|
| n_montos_pequenos | 1.000 | 0.000 | 0.681 | grande | 0.000 | True |
| prop_montos_pequenos | 0.074 | 0.000 | 0.681 | grande | 0.000 | True |
| n_tx | 15.000 | 9.000 | 0.556 | grande | 0.000 | False |
| intensidad_relativa | 0.019 | 0.011 | 0.516 | grande | 3.41e-286 | False |
| dias_activos | 14.000 | 9.000 | 0.501 | grande | 1.63e-271 | False |
| n_recepciones | 7.000 | 4.000 | 0.479 | grande | 1.36e-250 | False |
| min_envio | 100.975 | 248.400 | -0.478 | grande | 1.19e-246 | True |
| min_recepcion | 106.510 | 138.300 | -0.458 | mediana | 1.18e-226 | True |
| contrapartes_origen | 7.000 | 4.000 | 0.451 | mediana | 1.16e-222 | False |
| max_tx_en_un_dia | 2.000 | 1.000 | 0.439 | mediana | 5.65e-302 | False |
| n_duplicados_colapsados | 0.000 | 0.000 | 0.412 | mediana | 0.000 | True |
| suma_recepciones | 1907.580 | 1202.890 | 0.408 | mediana | 2.95e-180 | False |
| ciclos_4 | 1.000 | 0.000 | 0.395 | mediana | 0.000 | False |
| n_envios | 7.000 | 5.000 | 0.375 | mediana | 1.59e-154 | False |
| pico_relativo_dia | 0.004 | 0.002 | 0.366 | mediana | 6.93e-145 | False |

### A.2 Red densa vs. regresión logística (media de las semillas)

| experimento | conjunto | red_media | red_sd | log_media | log_sd | dif_media_red_menos_log | dif_IC95_inf | dif_IC95_sup | p_wilcoxon | semillas_donde_red_gana |
|---|---|---|---|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | 0.789 | 0.005 | 0.786 | 0.001 | 0.003 | -2.08e-04 | 0.007 | 0.084 | 9 |
| con_variables_de_fuga | 20K_fanin200 | 0.782 | 0.004 | 0.783 | 5.10e-04 | -4.22e-04 | -0.004 | 0.003 | 0.557 | 6 |
| sin_variables_de_fuga | 20K_cycle200 | 0.716 | 0.010 | 0.704 | 0.003 | 0.011 | 0.003 | 0.019 | 0.020 | 9 |
| sin_variables_de_fuga | 20K_fanin200 | 0.773 | 0.004 | 0.763 | 0.001 | 0.010 | 0.007 | 0.013 | 0.002 | 10 |

### A.3 Caída de PR-AUC al quitar las variables de fuga

| modelo | conjunto | pr_auc_con_fuga | pr_auc_sin_fuga | caida | p_wilcoxon |
|---|---|---|---|---|---|
| logistica | 20K_cycle200 | 0.786 | 0.704 | 0.082 | 0.002 |
| logistica | 20K_fanin200 | 0.783 | 0.763 | 0.020 | 0.002 |
| red_densa | 20K_cycle200 | 0.789 | 0.716 | 0.073 | 0.002 |
| red_densa | 20K_fanin200 | 0.782 | 0.773 | 0.010 | 0.004 |

### A.4 Intervalos bootstrap (95 %)

| experimento | conjunto | cantidad | estimado | IC95_inf | IC95_sup | IC_excluye_cero |
|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | PR-AUC red | 0.792 | 0.769 | 0.817 | False |
| con_variables_de_fuga | 20K_cycle200 | PR-AUC logística | 0.787 | 0.762 | 0.812 | False |
| con_variables_de_fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | 0.006 | -6.89e-05 | 0.011 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% red | 0.733 | 0.706 | 0.760 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% logística | 0.730 | 0.702 | 0.757 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.003 | -0.007 | 0.015 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC red | 0.783 | 0.758 | 0.808 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC logística | 0.782 | 0.757 | 0.807 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 7.91e-04 | -0.003 | 0.005 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% red | 0.733 | 0.705 | 0.762 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% logística | 0.735 | 0.707 | 0.762 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | -0.002 | -0.009 | 0.005 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC red | 0.725 | 0.700 | 0.752 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC logística | 0.704 | 0.676 | 0.731 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | 0.021 | 0.010 | 0.033 | True |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% red | 0.676 | 0.648 | 0.702 | False |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% logística | 0.670 | 0.644 | 0.696 | False |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.006 | -0.010 | 0.022 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC red | 0.772 | 0.746 | 0.797 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC logística | 0.762 | 0.734 | 0.787 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 0.010 | 0.004 | 0.017 | True |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% red | 0.728 | 0.701 | 0.756 | False |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% logística | 0.725 | 0.697 | 0.753 | False |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | 0.003 | -0.007 | 0.012 | False |

### A.5 McNemar

| experimento | conjunto | red_acierta_log_falla | log_acierta_red_falla | p_mcnemar_exacto |
|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | 34 | 11 | 8.24e-04 |
| con_variables_de_fuga | 20K_fanin200 | 45 | 9 | 7.29e-07 |
| sin_variables_de_fuga | 20K_cycle200 | 195 | 102 | 7.40e-08 |
| sin_variables_de_fuga | 20K_fanin200 | 165 | 80 | 5.97e-08 |

### A.6 Calibración

| experimento | conjunto | modelo | brier | ECE | prevalencia | prob_media_predicha |
|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | logistica | 0.062 | 0.191 | 0.047 | 0.238 |
| con_variables_de_fuga | 20K_cycle200 | red_densa | 0.061 | 0.191 | 0.047 | 0.239 |
| con_variables_de_fuga | 20K_fanin200 | logistica | 0.063 | 0.191 | 0.048 | 0.239 |
| con_variables_de_fuga | 20K_fanin200 | red_densa | 0.062 | 0.191 | 0.048 | 0.239 |
| sin_variables_de_fuga | 20K_cycle200 | logistica | 0.079 | 0.211 | 0.047 | 0.258 |
| sin_variables_de_fuga | 20K_cycle200 | red_densa | 0.088 | 0.213 | 0.047 | 0.260 |
| sin_variables_de_fuga | 20K_fanin200 | logistica | 0.080 | 0.214 | 0.048 | 0.262 |
| sin_variables_de_fuga | 20K_fanin200 | red_densa | 0.089 | 0.215 | 0.048 | 0.262 |

### A.7 Importancia por permutación (red densa, sin variables de fuga)

| variable | caida_pr_auc | desv |
|---|---|---|
| media_envio | 0.611 | 0.002 |
| max_envio | 0.518 | 0.006 |
| diversidad_origen | 0.318 | 0.003 |
| saldo_inicial | 0.308 | 0.006 |
| suma_envios | 0.268 | 0.004 |
| media_recepcion | 0.216 | 0.004 |
| razon_fan_in_out | 0.182 | 0.003 |
| max_recepcion | 0.166 | 0.005 |
| diversidad_destino | 0.152 | 0.003 |
| ciclos_2 | 0.123 | 0.002 |
| n_tx | 0.110 | 0.004 |
| tiene_transacciones | 0.073 | 6.87e-04 |
| ciclos_3 | 0.068 | 0.003 |
| contrapartes_origen | 0.055 | 0.001 |
| n_envios | 0.041 | 0.004 |

---

## Anexo B. Archivos de evidencia en `reportes/`

| Archivo | Contenido |
|:---|:---|
| `etapas_resumen.json`, `etapas_*.csv`, `figuras/etapa_*.png` | Estadísticas de Bronce, Plata y Oro |
| `estadistica_univariada.csv`, `correlacion_variables.csv` | Fraude vs no fraude por variable; pares muy correlacionados |
| `resumen_metricas.csv`, `metricas_modelo.json` | PR-AUC, ROC-AUC, recall/precisión, con y sin fuga, por modelo y conjunto |
| `multisemilla.csv`, `resumen_multisemilla.csv`, `bootstrap_ic.csv`, `mcnemar.csv` | Pruebas estadísticas red vs logística |
| `calibracion.csv` | Brier, ECE y tabla de confiabilidad |
| `importancia_variables.csv` | Importancia por permutación |
| `log_entrenamiento.csv` | Una fila por época: pérdidas, exactitud, normas de gradiente por capa, razón de actualización, ReLU muertas |
| `diagnostico_entrenamiento.json`, `pesos_y_gradientes.json`, `ejemplo_didactico.json` | Diagnóstico completo, pesos/gradientes de un lote real y la mini-traza 2→2→1 |
| `informe_resultados.md` | Resumen legible de las pruebas estadísticas de la corrida |
| `puntajes_*.csv` | Puntaje de riesgo por cuenta en los escenarios de prueba |
