"""Plantilla del Documento 1: «Documento técnico de resultados».

Las cifras y tablas son marcas <<V:...>> que genera doc_datos.py a partir de reportes/ y modelos/; las referencias a código son
<<L:...>> (ver doc_comun.py). Lo único «escrito a mano» es el razonamiento, que se redactó para que siga siendo cierto si cambian
los datos: donde una afirmación depende de la corrida, se apoya en una cifra marcada.
"""

ANCLAS = {
    "t_fuga": ("src/config.py", r"^FEATURES_FUGA"),
    "t_signed_log": ("src/utils.py", r"def signed_log"),
    "t_particion": ("src/modelo_red_densa.py", r"train_test_split\(entrenamiento"),
    "t_prep": ("src/modelo_red_densa.py", r"prep = Pipeline"),
    "t_umbral_f1": ("src/modelo_red_densa.py", r"def umbral_f1"),
    "t_metricas": ("src/modelo_red_densa.py", r"def metricas\("),
    "t_perm": ("src/modelo_red_densa.py", r"def importancia_permutacion"),
    "t_meta": ("src/modelo_red_densa.py", r"def guardar_metadatos"),
    "t_factor": ("src/modelo_red_densa.py", r"\"factor_prior\":"),
    "t_fit": ("src/red_densa_numpy.py", r"def fit\("),
    "t_pesos": ("src/red_densa_numpy.py", r"w_clase = "),
    "t_adam": ("src/red_densa_numpy.py", r"def _adam"),
    "t_grad": ("src/red_densa_numpy.py", r"def gradientes"),
    "t_prior": ("src/motor_riesgo.py", r"def probabilidad_ajustada"),
    "t_motor": ("src/motor_riesgo.py", r"^class MotorRiesgo"),
    "t_auditar": ("src/motor_riesgo.py", r"def auditar"),
    "t_caidas": ("src/motor_riesgo.py", r"def _caidas"),
    "t_psi": ("src/motor_riesgo.py", r"def _psi"),
    "t_validar": ("src/motor_riesgo.py", r"def _validar"),
    "t_sim": ("src/simulador.py", r"def construir_caso"),
    "t_presets_src": ("src/simulador.py", r"def presets_desde_oro"),
    "t_srv": ("src/interfaz.py", r"^class Servicio"),
    "t_lote": ("src/puntuar_lote.py", r"def main"),
    "t_api": ("src/api.py", r"def puntuar"),
    "t_gc": ("src/diagnostico_entrenamiento.py", r"def gradient_check_real"),
    "t_ej": ("src/diagnostico_entrenamiento.py", r"def ejemplo_didactico"),
    "t_bronce": ("src/bronce_ingesta.py", r"def escribir_inmutable"),
    "t_plata_src": ("src/plata_limpieza.py", r"def limpiar_cuentas"),
    "t_plata_tx_src": ("src/plata_limpieza.py", r"def limpiar_transacciones"),
    "t_plata_val_src": ("src/plata_limpieza.py", r"def validar"),
    "t_plata_prueba": ("tests/prueba_reglas_plata.py", r"def verificar"),
    "t_oro": ("src/oro_variables.py", r"def variables_escenario"),
    "t_ciclos": ("src/oro_variables.py", r"X\[\"ciclos_2\"\]"),
}

PLANTILLA = r"""
# Scoring de riesgo SARLAFT con red neuronal densa

## Documento técnico de resultados

| | |
|:---|:---|
| **Proyecto** | Del dato crudo de AMLSim a un motor de puntuación de riesgo por cuenta (arquitectura medallón + red neuronal densa) |
| **Autor** | Pablo Tomás Forero Salazar — Ingeniería de Sistemas, 8.º semestre — Big Data & Machine Learning (grupo 6) |
| **Versión del modelo** | `<<V:version>>` (entrenado el <<V:entrenado>> UTC, backend `<<V:backend>>`) |
| **Huella SHA-256 del modelo** | `<<V:sha256>>` |
| **Datos de esta corrida** | <<V:datos_tipo>> |
| **Documento generado** | <<V:fecha_doc>> por `src/generar_documentacion.py` (todas las cifras salen de `reportes/` y `modelos/`) |

<<V:aviso_datos>>

> **Cómo leer este documento.** Cada cifra se puede rastrear hasta un archivo de `reportes/` y cada afirmación sobre el código apunta a
> `archivo:línea`. El documento hermano, *Guía de sustentación: matemática y código*, explica **cómo** se hizo cada cosa y la
> matemática del entrenamiento; este explica **qué resultó** y **qué tan confiable es**.

---

## 1. Resumen ejecutivo

**Qué se construyó.** Un sistema completo y reproducible que parte de los archivos crudos de AMLSim y termina en un puntaje de
riesgo por cuenta: **Bronce** (copia inmutable con huellas SHA-256) → **Plata** (<<V:n_validaciones>> validaciones de calidad, cuarentena
de lo rechazado) → **Oro** (<<V:n_vars_oro>> variables por cuenta, <<V:n_vars>> de ellas usadas por la red) → **red neuronal densa**
<<V:arq>> (<<V:n_param>> parámetros, retropropagación escrita a mano en NumPy y verificada con *gradient checking*) → **motor de
puntuación** integrado en una interfaz web local, un proceso por lotes y una API REST.

**Resultados principales** (modelo desplegado: red densa **sin variables de fuga**, entrenada en `<<V:esc_ent>>`, evaluada en dos
escenarios que no vio):

- **PR-AUC** de <<V:prauc_sf_fan>> en `20K_fanin200` (prevalencia <<V:prev_fan>>: la red es <<V:lift_sf_fan>> veces mejor que el azar) y
  <<V:prauc_sf_cyc>> en `20K_cycle200` (prevalencia <<V:prev_cyc>>; <<V:lift_sf_cyc>> veces el azar). La PR-AUC de un clasificador al azar
  es igual a la prevalencia, por eso se reporta también el *lift*.
- **Al umbral operativo** (<<V:umbral_alto>>, elegido en validación): en `20K_fanin200` la precisión es <<V:u_prec_fan>> y el recall
  <<V:u_rec_fan>> con <<V:u_alertas_fan>> alertas (<<V:u_tasa_fan>> de las cuentas); en `20K_cycle200` la precisión es <<V:u_prec_cyc>> y el
  recall <<V:u_rec_cyc>>. La diferencia entre escenarios es esperable: el umbral se fijó con una prevalencia de entrenamiento de
  <<V:prev_ent>>, y la precisión cae mecánicamente cuando la prevalencia real es menor.
- **Efecto de las variables de fuga.** Con ellas, la PR-AUC de la red en `20K_cycle200` es <<V:prauc_cf_cyc>>; sin ellas, <<V:prauc_sf_cyc>>.
  Las 5 variables de fuga delatan artefactos del simulador (en estos datos el <<V:fuga_peq_fraude>> de las cuentas con montos < 100 es fraudulento, y el <<V:fuga_dup_origen_fraude>> de los duplicados exactos sale de una cuenta fraudulenta); por
  eso el modelo desplegado **las excluye** y se reporta la caída (sección 8.2).
- **Red frente a regresión logística** (10 semillas, pruebas de Wilcoxon, bootstrap, McNemar): <<V:veredicto_red_log>> La diferencia de
  PR-AUC (red − logística) va de <<V:dif_pr_auc_rango>> (sección 8.7).
- **Calibración.** El puntaje crudo de la red **no es una probabilidad**: en `20K_fanin200` predice en promedio <<V:pm_crudo_fan>> de fraude
  cuando la frecuencia real es <<V:prev_fan>> (ECE <<V:ece_crudo_fan>>). Con la corrección de prevalencia (`odds_real = odds_modelo × prev/(1−prev)`,
  factor <<V:factor_prior>>) el ECE baja a <<V:ece_aj_fan>> y el promedio predicho a <<V:pm_aj_fan>> (sección 8.8).
- **Entrenamiento sano y auditable.** <<V:n_epocas>> épocas (parada temprana; mejor época <<V:mejor_epoca>>, PR-AUC de validación <<V:prauc_val_mejor>>),
  sin neuronas ReLU muertas al final (<<V:relu_muertas>> por capa), gradientes que no se desvanecen ni explotan, y *gradient checking* con
  error relativo máximo de <<V:gc_max>> sobre <<V:gc_n>> parámetros reales. Reentrenar con la misma semilla reproduce los pesos
  (<<V:repro_ok>>, diferencia máxima <<V:repro_dif>>).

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
   │                          <<V:n_validaciones>> validaciones; si una falla, no publica  → data/plata/
   ▼
PLATA ─── oro_variables.py    33 variables por cuenta (montos, contrapartes, ráfagas, ciclos)  → data/oro/
   ▼
ORO ───── modelo_red_densa.py  partición, normalización, red densa + logística, métricas   → modelos/
   ▼
MODELO ── motor_riesgo.py     reglas de calidad de entrada + variables + red → puntaje, nivel, razones
```

### 3.1 Bronce: lo que entró

Bronce conserva los archivos tal como los entrega AMLSim. La ingesta (<<L:t_bronce>>) escribe cada archivo una sola vez, registra su
SHA-256, tamaño y número de filas en un manifiesto, y se detiene si un archivo existente cambió (no se sobrescribe en silencio).

<<V:tabla_bronce>>

*Nota sobre «Duplicados exactos»:* en Bronce se cuentan sobre el archivo crudo, que todavía incluye las autotransferencias (origen = destino) que la regla T4 retira
después; la regla T5 de Plata cuenta los duplicados **después** de aplicar T1–T4 y de redondear los montos al centavo. Por eso las dos cifras pueden no coincidir
y ninguna es un error: miden etapas distintas.

Perfil de calidad por columna del escenario de entrenamiento (`<<V:esc_ent>>`); los **nulos** y **no numéricos** miden qué tan sucio vino el dato, y
la columna `fraudStep` muestra el **centinela −1** que AMLSim usa para «sin paso de fraude»:

<<V:tabla_bronce_columnas>>

![Distribuciones de las variables de Bronce](../reportes/figuras/etapa_bronce_distribuciones.png){width=90%}

### 3.2 Plata: lo que se limpió, y cuánto costó

Plata aplica reglas determinísticas y **nunca borra en silencio**: lo que se rechaza va a `data/plata/cuarentena_*` con la regla y el motivo.
Las reglas de cuentas están en <<L:t_plata_src>>, las de transacciones en <<L:t_plata_tx_src>> y las validaciones en <<L:t_plata_val_src>>; se prueban sembrando errores en <<L:t_plata_prueba>>. Siguen la convención **C** (cuentas) y **T** (transacciones):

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

<<V:tabla_reglas>>

Embudo de transacciones por escenario (`Σ n_registros_origen` debe ser igual a *Bronce − cuarentena*: nada desaparece sin explicación):

<<V:tabla_embudo>>

Embudo de cuentas:

<<V:tabla_embudo_cuentas>>

![Embudo Bronce → Plata](../reportes/figuras/etapa_embudo.png){width=80%}

![Registros por regla de calidad](../reportes/figuras/etapa_plata_reglas.png){width=80%}

**Contrato de datos.** Después de limpiar, Plata ejecuta <<V:n_validaciones>> verificaciones (16 sobre las tablas, V01–V16, y las conciliaciones R por escenario).
Resultado: **<<V:validaciones_aprobadas>> aprobadas**. Si alguna falla, el proceso termina con error y **no publica** una Plata dudosa.

<<V:tabla_validaciones>>

### 3.3 Oro: las variables que ve la red

Oro es una fila por cuenta con <<V:n_vars_oro>> variables (<<V:n_cuentas_oro>> filas en total, <<V:oro_nulos>> nulos y <<V:oro_inf>> infinitos tras construirlas).
Se construyen en <<L:t_oro>> con cuatro ideas:

1. **Volumen y contrapartes** de envíos y recepciones (fan-out / fan-in).
2. **Ráfagas normalizadas por la actividad global del día**, porque la actividad total de la red no es estacionaria.
3. **Estructura de grafo con álgebra lineal**: con la matriz de adyacencia binaria $A$, el número de ciclos cortos que pasan por una cuenta sale de la diagonal
   de $A\circ A^{\top}$ (ida y vuelta), $A^{2}\circ A^{\top}$ (3 cuentas) y $A^{2}\circ (A^{2})^{\top}$ (4 cuentas) (<<L:t_ciclos>>).
4. **Cero fuga de etiqueta:** ninguna variable usa `paso_fraude` ni la etiqueta de otras cuentas.

<<V:tabla_catalogo>>

**Variables de fuga** (<<V:n_fuga>>): <<V:lista_fuga>> (<<L:t_fuga>>). En estos datos, el <<V:fuga_peq_fraude>> de las <<V:fuga_n_peq>> cuentas con montos menores a 100 es fraudulento, y el <<V:fuga_dup_origen_fraude>> de las
<<V:fuga_n_dup>> transacciones duplicadas sale de una cuenta fraudulenta (medido sobre Plata y Oro al generar este documento); son artefactos del simulador, no comportamiento que un banco real vería. Por eso cada modelo se evalúa **con y sin** ellas.
Variables constantes en el escenario de entrenamiento: <<V:oro_constantes>> (una variable constante no aporta información y su desviación es 0).

Prevalencia de la clase positiva por escenario (escenarios distintos = simulaciones distintas, con prevalencias distintas):

<<V:tabla_prevalencia>>

![Prevalencia por escenario](../reportes/figuras/etapa_oro_prevalencia.png){width=70%}

---

## 4. Estadística descriptiva y exploratoria

### 4.1 Distribución de las variables

<<V:tabla_descriptivas>>

Casi todas las variables de conteo y monto son **asimétricas a la derecha** (asimetría positiva, colas largas): por eso el preprocesamiento aplica un
logaritmo con signo antes de estandarizar (sección 5).

![Distribuciones de las variables de Oro por clase](../reportes/figuras/etapa_oro_distribuciones.png){width=95%}

### 4.2 ¿Qué variables separan fraude de no fraude?

Para cada variable se compara la distribución en cuentas fraudulentas y no fraudulentas con la prueba **U de Mann–Whitney** (no asume normalidad), el
**δ de Cliff** como tamaño del efecto (rango −1 a 1; |δ| < 0,147 despreciable, < 0,33 pequeño, < 0,474 mediano, ≥ 0,474 grande) y se corrige por múltiples
comparaciones con **Benjamini–Hochberg**. De las <<V:n_univ>> variables, <<V:n_univ_sig>> tienen p ajustado < 0,05; **con muestras grandes casi todo es
«significativo»**, así que lo informativo es el tamaño del efecto.

<<V:tabla_univ>>

<<V:lectura_univ_fuga>> Entre las variables legítimas, las más
discriminantes son <<V:univ_top_sin_fuga>>.

### 4.3 Redundancia y colinealidad

Hay <<V:n_pares_corr>> pares de variables con |ρ de Spearman| > 0,9:

<<V:tabla_correlaciones>>

El **VIF** (factor de inflación de la varianza) máximo es <<V:vif_max>> y <<V:vif_n10>> de <<V:n_vif>> variables superan 10; el número de condición de la matriz
estandarizada es <<V:cond>>. Variables con mayor VIF:

<<V:tabla_vif>>

**Implicación.** La colinealidad severa hace inestables e ininterpretables los *coeficientes* de una regresión, pero **no degrada la predicción** de una
red (que puede repartir el peso entre variables correlacionadas). Consecuencia práctica: los pesos individuales de la red no deben leerse como
«importancia de una variable»; para eso se usan las pruebas de permutación y de oclusión (secciones 8.9 y 9).

![Correlación de Spearman entre variables](../reportes/figuras/etapa_oro_correlacion.png){width=85%}

### 4.4 Estabilidad entre escenarios (PSI)

El **PSI** (índice de estabilidad poblacional) compara la distribución de cada variable entre el escenario de entrenamiento y cada escenario de prueba.
Lectura convencional: PSI < 0,10 estable; 0,10–0,25 vigilar; > 0,25 deriva importante.

<<V:tabla_psi>>

![PSI por variable y escenario](../reportes/figuras/etapa_oro_psi.png){width=85%}

---

## 5. Preprocesamiento y partición

**Partición honesta** (<<L:t_particion>>). Se entrena en `<<V:esc_ent>>` y se prueba en `<<V:esc_pruebas>>`, que son **simulaciones distintas**, no una
mezcla aleatoria de las mismas cuentas. Dentro del escenario de entrenamiento, un 20 % **estratificado** (misma proporción de fraude) forma la
**validación interna**: sirve solo para parar el entrenamiento y elegir el umbral. Resultado: <<V:n_ent>> cuentas de entrenamiento (<<V:n_fraude_ent>> fraudulentas, <<V:prev_ent>>) y <<V:n_val>> de validación.

**Transformación** (<<L:t_prep>>): (1) `signed_log` (<<L:t_signed_log>>), $\operatorname{sign}(x)\,\log(1+|x|)$, comprime colas largas y admite negativos (flujo neto); (2)
`StandardScaler`, $x' = (x-\mu)/\sigma$. **El escalador se ajusta solo con entrenamiento**; las demás particiones solo se transforman con esa media y desviación.
Ajustarlo con todo el conjunto filtraría información del futuro al pasado.

Verificación de la normalización (debe dar media ≈ 0 y desviación ≈ 1 en entrenamiento; en las pruebas no tiene por qué, y su desvío es justamente la deriva):

<<V:tabla_normalizacion>>

<<V:nota_constantes>>

---

## 6. El modelo

### 6.1 Arquitectura

Red densa totalmente conectada de <<V:n_vars>> entradas, tres capas ocultas ReLU de 64, 32 y 16 neuronas y una neurona de salida sigmoide:

<<V:tabla_arquitectura>>

**Por qué esta forma:** el embudo 64 → 32 → 16 comprime la información de forma progresiva; con <<V:n_param>> parámetros y <<V:n_ent>> cuentas de entrenamiento el modelo
es lo bastante pequeño para entrenarse en segundos y regularizarse bien, y lo bastante grande para aprender interacciones. Es un punto de partida
razonable, **no un óptimo demostrado**: no se hizo una búsqueda sistemática de arquitectura.

### 6.2 Decisiones de diseño y su justificación

| Decisión | Por qué |
|:---|:---|
| **ReLU** en capas ocultas | No satura para valores positivos (gradiente = 1), evita el desvanecimiento del gradiente de las sigmoides profundas; barata. |
| **Sigmoide** en la salida | Convierte el logit en un número entre 0 y 1 y, combinada con la entropía cruzada, da el gradiente simple $p-y$. |
| **Inicialización He** | Varianza $2/n_{\text{entrada}}$: mantiene la escala de las activaciones ReLU entre capas. |
| **Entropía cruzada ponderada** | Es la log-verosimilitud de un modelo de Bernoulli; los pesos de clase ($w_0$ = <<V:w0>>, $w_1$ = <<V:w1>>) compensan que el fraude es la minoría. |
| **Regularización L2** (λ = 1e-4) | Evita pesos grandes; penaliza $\|W\|^2$. |
| **Dropout** (0,3, invertido) | Apaga neuronas al azar al entrenar; reduce la co-adaptación. |
| **Adam** | Paso adaptativo por parámetro; converge rápido con poco ajuste. |
| **Parada temprana sobre PR-AUC de validación** | La métrica que importa con clases desbalanceadas; se restauran los mejores pesos. |
| **Línea base logística** | Para saber cuánto aporta realmente la red. |

Hiperparámetros efectivos de esta corrida:

<<V:tabla_hiper>>

**Backends.** El modelo desplegado en esta corrida usa el backend **<<V:backend>>**. El proyecto también admite Keras/TensorFlow (que añade
*BatchNormalization* tras las dos primeras capas) y scikit-learn; las cifras de este documento corresponden al backend indicado y la guía
de sustentación explica el código del backend NumPy, que es el que permite ver cada gradiente.

---

## 7. Entrenamiento: la evidencia

Esta sección responde «¿cómo sé que la red realmente aprendió y que el entrenamiento fue correcto?». Todo sale de `reportes/log_entrenamiento.csv`
y `reportes/diagnostico_entrenamiento.json`, producidos por `src/diagnostico_entrenamiento.py` sobre el mismo modelo desplegado.

### 7.1 Curvas de aprendizaje

El entrenamiento duró <<V:n_epocas>> épocas (<<V:seg_entrenamiento>> s); la parada temprana se activó tras <<V:paciencia>> épocas sin mejorar y se restauró la época <<V:mejor_epoca>> (★).
La pérdida de entrenamiento bajó de <<V:j_ent_ini>> a <<V:j_ent_fin>>; la de validación, de <<V:j_val_ini>> a <<V:j_val_mejor>> (en la mejor época) y <<V:j_val_fin>> al final.

<<V:tabla_epocas>>

*Exactitud con corte 0,5 sobre puntajes entrenados con pesos de clase: no es comparable con la exactitud del umbral operativo; se muestra para evidenciar que la red aprende.*

![Curvas de aprendizaje: pérdida, exactitud y PR-AUC por época](../reportes/figuras/curvas_aprendizaje.png){width=95%}

**Lectura.** (1) La pérdida de entrenamiento y la de validación bajan juntas al inicio: la red aprende señal y no memoriza. (2) La brecha final entre validación y entrenamiento es
de <<V:brecha_J>> (<<V:txt_sobreajuste>>; la pérdida de entrenamiento se mide con el dropout apagado, así que la comparación es justa); la regularización L2, el dropout y la parada temprana existen para controlar esa brecha. (3) El PR-AUC de validación se estabiliza cerca de la época
<<V:mejor_epoca>>, y seguir entrenando solo mejora la pérdida de entrenamiento.

### 7.2 Gradientes: ¿se desvanecen o explotan?

La retropropagación entrega, para cada capa, el gradiente $\partial J/\partial W^{[l]}$. Su norma por capa y época es la prueba directa de
que las señales de error llegan a las primeras capas.

<<V:tabla_grad_capas>>

La razón entre la norma del gradiente de la capa 1 y la de la capa de salida al final es <<V:razon_cap1_cap4>>. Un valor del orden de 1 indica que **no hay desvanecimiento** (que sería ≪ 1) ni
**explosión** (≫ 1). La razón $\|\Delta W\|/\|W\|$ (última columna de la tabla) es el tamaño relativo de cada actualización: valores muy por debajo de 1 indican pasos pequeños y estables; valores cercanos a 1 indicarían saltos que desestabilizan el aprendizaje.

![Norma del gradiente y razón de actualización por capa](../reportes/figuras/gradientes_por_capa.png){width=95%}

### 7.3 Neuronas ReLU «muertas»

Una neurona ReLU está muerta si su preactivación es ≤ 0 para todos los ejemplos: no aporta y su gradiente es cero para siempre. Fracción de neuronas muertas
al final por capa oculta: <<V:relu_muertas>>; el máximo observado en cualquier época fue <<V:relu_muertas_max>>.

### 7.4 *Gradient checking*: la retropropagación es correcta

Se comparó el gradiente analítico (retropropagación) con el numérico (diferencias centrales, $\varepsilon = 10^{-6}$) de <<V:gc_n>> parámetros de la red **ya entrenada**,
con datos reales (<<L:t_gc>>). Error relativo máximo: **<<V:gc_max>>**; mediana: <<V:gc_mediana>>. Un valor < 1e-5 se considera una implementación correcta.

<<V:tabla_gc>>

### 7.5 Pesos y gradientes de un lote real

Estadísticas de los pesos entrenados y del gradiente de un lote real de <<V:lote_n>> cuentas (<<V:lote_fraude>> fraudulentas, pérdida del lote <<V:lote_perdida>>):

<<V:tabla_pesos>>

*Por qué ‖dW‖ de esta tabla no coincide con la de la sección 7.2:* aquí el gradiente se calcula con el dropout apagado sobre **un solo** lote, mientras que en 7.2 es el promedio de todos los
mini-lotes de la época con el dropout encendido (cada lote con su propia máscara). Son dos mediciones distintas del mismo objeto y no tienen por qué dar el mismo número.

### 7.6 Reproducibilidad

Reentrenar con la misma semilla (<<V:semilla>>) y partición reproduce los pesos del modelo guardado: <<V:repro_ok>> (diferencia máxima <<V:repro_dif>>). El motor además **verifica el SHA-256**
del archivo de pesos al cargarlo y se niega a puntuar si no coincide con `modelos/metadatos.json`.

---

## 8. Evaluación

### 8.1 Métricas y por qué estas

Con una clase positiva rara, **la exactitud engaña** (un modelo que dice «nadie es fraude» acierta > 90 %). Se usan: **PR-AUC** (área bajo la curva precisión–recall;
su línea base es la prevalencia), **ROC-AUC** (probabilidad de ordenar un fraude por encima de un no fraude), **precisión** y **recall** al umbral, **F1**,
**especificidad**, y **recall/precisión en el top 5 %** (lo que revisaría cumplimiento con capacidad limitada) (<<L:t_metricas>>).

### 8.2 Resultados con y sin variables de fuga

<<V:tabla_metricas>>

Caída de PR-AUC al quitar las variables de fuga:

<<V:tabla_fuga>>

**Interpretación.** La caída mide cuánto del desempeño «con fuga» era un artefacto del simulador. El modelo desplegado es el **sin fuga**, porque es el único cuyo desempeño
tendría sentido fuera de AMLSim (donde no hay motivo para que los montos pequeños y los duplicados exactos delaten al fraude).

![Curvas precisión–recall de los dos modelos en los escenarios de prueba](../reportes/figuras/curvas_precision_recall.png){width=95%}

### 8.3 Umbral operativo y matriz de confusión

El umbral **ALTO** (<<V:umbral_alto>>) es el que maximiza F1 sobre la validación interna (<<L:t_umbral_f1>>); el **MEDIO** (<<V:umbral_medio>>) es el percentil 80 de los puntajes de validación (el 20 % superior),
y debe ajustarse a la capacidad de revisión de cumplimiento (<<L:t_meta>>).

<<V:tabla_umbral>>

![Matrices de confusión al umbral operativo](../reportes/figuras/matrices_confusion.png){width=95%}

**Lectura.** El umbral se eligió con la prevalencia de validación (<<V:prev_val>>). En `20K_cycle200` la prevalencia es <<V:prev_cyc>>: al cambiar la proporción de negativos por positivo, los mismos
falsos positivos relativos cambian la precisión (<<V:u_prec_cyc>>), y el recall (<<V:u_rec_cyc>>) dice cuántos fraudes de ese escenario supera el umbral fijado en otro. La diferencia con la validación
es el **traslado entre escenarios** (otra prevalencia y otra mezcla de patrones), no un error de cálculo; una explicación posible, que este documento no demuestra, es que la red entrenada con ambos
patrones no los reconoce igual de bien cuando aparece uno solo. Para comparar sin depender del umbral conviene mirar PR-AUC y ROC-AUC (sección 8.2).

### 8.4 Curvas ROC y precisión–recall

![Curvas ROC y precisión–recall en los escenarios de prueba (red vs logística)](../reportes/figuras/roc_pr_prueba.png){width=95%}

### 8.5 Distribución de los puntajes

![Distribución del puntaje por clase en cada conjunto](../reportes/figuras/distribucion_puntajes.png){width=95%}

Una buena separación se ve como dos masas distintas: no fraude concentrado cerca de 0 y fraude desplazado hacia 1. El traslape entre ambas es la zona de decisión difícil y la razón de que
exista un nivel MEDIO.

### 8.6 Análisis de umbral y costo

Mover el umbral intercambia falsos negativos (fraude no detectado) por falsos positivos (revisión innecesaria). Barrido en `20K_fanin200` (el umbral desplegado es <<V:umbral_alto>>; la fila 0,81 es la más cercana):

<<V:tabla_barrido>>

![Curvas de precisión, recall y F1 según el umbral](../reportes/figuras/curvas_umbral.png){width=95%}

**Costo.** Si un falso negativo cuesta $r$ veces un falso positivo, el umbral que minimiza el costo $r\cdot FN + FP$ en `20K_fanin200` es: con $r=1$, <<V:costo_umbral_1>> (<<V:costo_alertas_1>> alertas, recall <<V:costo_recall_1>>); con $r=10$,
<<V:costo_umbral_10>> (<<V:costo_alertas_10>> alertas, recall <<V:costo_recall_10>>, precisión <<V:costo_prec_10>>); con $r=50$, <<V:costo_umbral_50>> (<<V:costo_alertas_50>> alertas, recall <<V:costo_recall_50>>, precisión <<V:costo_prec_50>>).
A mayor relación de costos conviene alertar más, y la precisión mínima aceptable para que una alerta valga la pena es $1/(1+r)$ (para $r=10$, <<V:umbral_equilibrio_10>>). La pestaña *Umbral y costo* de la interfaz permite editar estos costos
y ver el punto óptimo; **los costos reales los debe fijar cumplimiento**, no el modelo.

### 8.7 Red densa frente a regresión logística

Para saber si la complejidad se justifica se comparan ambos modelos con 10 semillas (mismas particiones) y tres herramientas distintas, porque cada una responde algo diferente:

1. **Prueba de Wilcoxon por pares** sobre las 10 semillas (¿la diferencia es consistente?) con el IC 95 % de la diferencia media (t de Student).
2. **Bootstrap por cuentas** (1 000 remuestreos) de la diferencia de PR-AUC y de recall@top 5 % (¿cuánta incertidumbre trae la muestra de prueba?).
3. **McNemar exacto** sobre los aciertos al umbral (¿difieren en las mismas cuentas?).

**Multisemilla (Wilcoxon):**

<<V:tabla_multisemilla>>

Resumen sin variables de fuga (el modelo desplegado):

<<V:lista_red_vs_log>>

**Bootstrap de la diferencia (red − logística):**

<<V:tabla_bootstrap>>

**McNemar:**

<<V:tabla_mcnemar>>

> **Advertencia sobre McNemar.** La prueba supone observaciones independientes; aquí las cuentas pertenecen a una **red** de transacciones y no son independientes, de modo que los p-valores
> de McNemar son **optimistas**. Se reportan por completitud, pero las conclusiones se apoyan en Wilcoxon sobre semillas y en el bootstrap.

**Conclusión honesta.** <<V:veredicto_red_log>> En el mejor de los casos la ganancia de PR-AUC es de unos pocos puntos; si el costo de operar y explicar una red es relevante, la logística sigue siendo una alternativa seria.
No se debe afirmar que «la red es mucho mejor» sin mirar estos intervalos.

### 8.8 Calibración y corrección por prevalencia

Un puntaje es **calibrado** si, entre las cuentas con puntaje ≈ 0,3, aproximadamente el 30 % son fraude. Se mide con el **error de calibración esperado (ECE)** y el **puntaje de Brier**.
El entrenamiento con **pesos de clase «balanced»** equivale a mostrarle a la red un mundo con 50 % de fraude, de modo que sus puntajes están **inflados** frente a la prevalencia real. La corrección de prior
(<<L:t_prior>>) deshace ese cambio en las odds:

$$\text{odds}_{\text{real}} = \text{odds}_{\text{modelo}} \times \frac{\pi}{1-\pi}, \qquad \frac{\pi}{1-\pi} = <<V:factor_prior>> \quad (\pi = <<V:prev_ent_frac>>)$$

<<V:tabla_calibracion>>

![Curvas de calibración: puntaje crudo vs probabilidad ajustada](../reportes/figuras/calibracion.png){width=95%}

**Lectura.** El puntaje crudo sirve para **ordenar** (ranking) pero no para decir «esta cuenta tiene X % de probabilidad». La **probabilidad ajustada** corrige la escala global con la prevalencia de entrenamiento; **no es una
calibración empírica**, y si la prevalencia real difiere de la de entrenamiento (como en `20K_cycle200`) aún queda un desfase. Para una calibración estricta habría que ajustar una regresión isotónica o de Platt sobre datos reales de la entidad.

### 8.9 Importancia de las variables (permutación)

Se baraja cada variable y se mide cuánto cae la PR-AUC (<<L:t_perm>>), con 5 repeticiones. Variables más influyentes en el modelo desplegado:

<<V:tabla_importancia>>

![Importancia por permutación](../reportes/figuras/importancia_variables.png){width=80%}

**Cautelas.** (1) Es importancia **predictiva**, no causal. (2) Con variables muy correlacionadas (sección 4.3) la importancia se reparte o se subestima: barajar una variable deja a su «gemela» intacta.
(3) Las variables más influyentes son <<V:imp_top3>>; si son variables de monto, el modelo depende de **proxies de tamaño de la operación** y conviene revisarlo antes de usarlo con clientes cuyo volumen típico sea muy distinto.

---

## 9. Integración: del modelo al uso

El modelo no queda en un cuaderno: es un **motor** (<<L:t_motor>>) que recibe cuentas y transacciones nuevas **sin etiqueta** y devuelve puntaje, nivel y razones.

| Componente | Archivo | Qué hace | Cómo se prueba |
|:---|:---|:---|:---|
| Motor de riesgo | <<L:t_motor>> | Valida la entrada con las mismas reglas de Plata (T1–T5) <<L:t_validar>>, calcula las variables de Oro, normaliza, puntúa, asigna nivel y razones; verifica el SHA-256 del modelo | `tests/prueba_integracion.py` |
| Auditoría de una cuenta | <<L:t_auditar>> | Devuelve variables crudas → log → estandarizadas → activaciones de cada capa → neurona de salida | `tests/prueba_simulador.py` |
| Explicación local | <<L:t_caidas>> | Oclusión: cuánto baja el logit si cada variable se lleva al promedio de entrenamiento (aproximación local, **no es SHAP**) | `tests/prueba_simulador.py` |
| Monitoreo de deriva | <<L:t_psi>> | PSI de cada variable y del puntaje frente a la referencia de entrenamiento: ESTABLE / VIGILAR / ALERTA | `tests/prueba_integracion.py` |
| Simulador de cuenta | <<L:t_sim>> | Convierte parámetros de comportamiento en transacciones explícitas, las inyecta en un fondo real y las puntúa con el motor completo | `tests/prueba_simulador.py` |
| Interfaz web | <<L:t_srv>> | Ocho pestañas: simulador, lote, etapas, desempeño, umbral y costo, entrenamiento, laboratorio, documentos | `tests/prueba_interfaz.py` |
| Proceso por lotes | <<L:t_lote>> | CSV de cuentas y transacciones → `alertas_<fecha>.csv` + `informe_<fecha>.json` (trazabilidad) | `tests/prueba_integracion.py` |
| API REST | <<L:t_api>> | `POST /puntuar` con clave en cabecera, límites de tamaño y registro solo de conteos | despliegue (`Dockerfile`) |

**Casos de demostración del simulador** (fondo `<<V:preset_fondo>>`). Se calculan con los datos y se **verifican con el motor real**; esto es lo que el motor devuelve hoy:

<<V:tabla_presets>>

Los casos «normal» y «sospechoso» se **escalan hasta caer** en BAJO y ALTO respectivamente. Los otros dos son tipologías «de libro de texto» sin ajuste, y es importante leerlos con honestidad:
un pitufeo de <<V:preset_pitufeo_rem>> remitentes en <<V:preset_pitufeo_dias>> días obtiene <<V:preset_pitufeo_p>> (<<V:preset_pitufeo_n>>) y una triangulación con ciclo de <<V:preset_triangulacion_ciclo>> cuentas <<V:preset_triangulacion_p>> (<<V:preset_triangulacion_n>>). No es un error de cálculo. Una explicación plausible, que este documento no demuestra, es que el modelo
aprendió de los patrones de ESTE simulador y combina muchas señales a la vez, de modo que una tipología aislada no basta para llegar a ALTO. Es una limitación a comunicar, no a ocultar (sección 11).

---

## 10. Conclusiones

1. **El proceso de datos es verificable de punta a punta.** Bronce conserva el dato crudo con huella SHA-256; Plata aplica reglas explícitas, no borra en silencio y falla si una validación no pasa (<<V:validaciones_aprobadas>>); Oro no usa la etiqueta.
2. **La red aprende de forma auditable:** la razón entre la norma del gradiente de la capa 1 y la de salida es <<V:razon_cap1_cap4>> (un valor del orden de 1 indica ni desvanecimiento ni explosión; sección 7.2), la fracción final de neuronas ReLU muertas por capa es <<V:relu_muertas>>, la retropropagación coincide con el gradiente numérico (error máximo <<V:gc_max>>) y el entrenamiento se reproduce con la misma semilla.
3. **El desempeño debe leerse con honestidad:** PR-AUC de <<V:prauc_sf_fan>> / <<V:prauc_sf_cyc>> en dos escenarios no vistos, frente a prevalencias de <<V:prev_fan>> / <<V:prev_cyc>> (lift <<V:lift_sf_fan>>× / <<V:lift_sf_cyc>>×).
   Quitar las variables de fuga baja la PR-AUC de la red en `20K_cycle200` de <<V:prauc_cf_cyc>> a <<V:prauc_sf_cyc>>: esa diferencia es lo que aportaban los artefactos del simulador y no comportamiento transaccional.
4. **La ventaja de la red sobre la logística es modesta** y depende del escenario y de la métrica. La red es una herramienta legítima, pero su justificación es de tipo «mejor ordenamiento marginal», no «cambio de categoría».
5. **El puntaje no es una probabilidad.** Es un ranking; la probabilidad ajustada por prevalencia es una aproximación de escala, no una calibración.
6. **Uso recomendado:** como **priorizador** de la cola de revisión de cumplimiento, con el umbral y los costos definidos por el área, supervisión humana de toda decisión y monitoreo de deriva (PSI) en producción.

---

## 11. Limitaciones y riesgos

- **Datos simulados.** AMLSim fabrica los patrones que luego el modelo aprende. El desempeño aquí **no** estima el desempeño en una entidad real, donde el lavado es más heterogéneo, la etiqueta es incompleta y el dato viene con otros defectos.
- **Etiqueta de simulador.** `isFraud` marca participación en un patrón inyectado, no un delito confirmado. No hay «verdad de terreno» judicial.
- **Fuga de información.** Las <<V:n_fuga>> variables de fuga se excluyeron del modelo desplegado, pero pueden existir otros artefactos del simulador no identificados. La caída de desempeño al quitarlas es una cota, no una garantía.
- **Generalización entre escenarios.** El umbral y la mezcla de patrones del entrenamiento no se trasladan igual a un escenario con otra prevalencia o con un solo patrón (sección 8.3).
- **Casos de libro de texto que puntúan por debajo de ALTO.** Por ejemplo, el caso `pitufeo` del simulador obtiene <<V:preset_pitufeo_n>> y `triangulacion`, <<V:preset_triangulacion_n>> (sección 9).
- **Cuentas sin transacciones.** Una cuenta que no transa queda **fuera de lo que la red vio al entrenar** (en el escenario de entrenamiento hay <<V:n_sin_tx_ent>> cuentas sin transacciones). El motor la marca con `sin_transacciones = <<V:sin_tx_marcada>>`, pero el puntaje que
  le da la red (<<V:sin_tx_puntaje>>, nivel <<V:sin_tx_nivel>>) **no tiene significado**: debe tratarse aparte con una regla de negocio y no leerse como riesgo.
- **Calibración.** El puntaje crudo no es probabilidad; la corrección por prevalencia es una aproximación (sección 8.8).
- **Independencia.** Las cuentas forman una red; McNemar y cualquier intervalo que suponga independencia son optimistas.
- **Dependencia de montos.** Las variables más importantes por permutación son <<V:imp_top3>> en esta corrida y <<V:anexo_imp_top3>> en la corrida del Anexo A; cuando dominan variables de monto, pueden ser un proxy del tamaño del cliente.
- **Sin análisis de equidad.** El modelo no usa atributos personales ni demográficos (solo comportamiento transaccional), pero no se evaluó impacto desigual entre segmentos de clientes.
- **Explicabilidad aproximada.** La oclusión es una explicación local simple; no cumple las propiedades de SHAP.
- **Deriva temporal.** El modelo asume una ventana comparable a la de entrenamiento (<<V:ventana_ent>> días); el motor advierte si la ventana difiere en más de 60 días.

---

## 12. Reproducibilidad

```bash
pip install -r requirements.txt
python src/pipeline.py --origen AMLSim-master.zip --backend numpy    # todo el pipeline + pruebas + documentos
python src/interfaz.py                                              # interfaz en http://127.0.0.1:8765
```

- **Semilla única** (`SEMILLA = <<V:semilla>>`) para partición, inicialización y mezcla de lotes.
- **Versión y huella** del modelo en `modelos/metadatos.json`: versión `<<V:version>>`, SHA-256 `<<V:sha256_corto>>`.
- **Pruebas automáticas** en `tests/` (reglas de Plata, retropropagación con *gradient checking*, integración del motor, simulador, interfaz, laboratorio XOR en el navegador y generación de etapas).
- **Los documentos se regeneran solos:** `python src/generar_documentacion.py` lee `reportes/` y `modelos/`; si cambian los datos o el código, cambian las cifras y las referencias `archivo:línea`.

---

## Anexo A. Resultados de la corrida con datos oficiales de AMLSim (entregados por el autor)

<<V:anexo_a>>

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
"""
