"""Plantilla del Documento 2 (parte C): evidencia, trazabilidad, guion de demostración, preguntas del profesor y glosario."""

ANCLAS = {
    "t_gcheck": ("tests/prueba_retropropagacion.py", r"def gradient_check"),
    "t_xor": ("tests/prueba_retropropagacion.py", r"def aprende_xor"),
    "t_plata": ("tests/prueba_reglas_plata.py", r"def verificar"),
    "t_plata_t5": ("tests/prueba_reglas_plata.py", r"verificar\(\"T5:"),
    "t_pipeline": ("tests/prueba_integracion.py", r"puntajes del motor = puntajes del pipeline"),
    "t_sucios": ("tests/prueba_integracion.py", r"ok\(f\"datos sucios"),
    "t_alterado": ("tests/prueba_integracion.py", r"un modelo alterado se rechaza"),
    "t_deriva": ("tests/prueba_integracion.py", r"deriva: normal"),
    "t_audit": ("tests/prueba_simulador.py", r"auditoría: las"),
    "t_ocl": ("tests/prueba_simulador.py", r"explicabilidad: la caída de logit"),
    "t_caso": ("tests/prueba_simulador.py", r"construir_caso: "),
    "t_presets": ("tests/prueba_simulador.py", r"casos de demostración: normal"),
    "t_et_psi": ("tests/prueba_etapas.py", r"ok\(\"psi\(\)"),
    "t_et_conc": ("tests/prueba_etapas.py", r"conciliación Bronce"),
    "t_ui_404": ("tests/prueba_interfaz.py", r"lista blanca: 10 intentos"),
    "t_ui_csp": ("tests/prueba_interfaz.py", r"Content-Security-Policy"),
    "t_lab_gc": ("tests/prueba_laboratorio.js", r"gradient check \(\$\{act\}, inicial\)"),
    "t_lab_uno": ("tests/prueba_laboratorio.js", r"traza de un ejemplo = gradiente de un lote de tamaño 1"),
    "t_datos": ("tests/datos_sinteticos.py", r"def generar"),
    "ui_fan": ("src/simulador.py", r"\"n_remitentes\", \"Cuentas distintas que le envían\""),
    "ui_preset_n": ("src/web/app.js", r"bPreset\(\"normal\", \"Cargar caso normal\""),
    "ui_preset_s": ("src/web/app.js", r"bPreset\(\"sospechoso\", \"Cargar caso sospechoso\""),
    "ui_eval": ("src/web/app.js", r"\"Evaluar cuenta\"\)\)"),
    "ui_lote": ("src/web/app.js", r"\"Puntuar el lote\""),
    "ui_tabs": ("src/web/app.js", r"^const TABS = "),
    "ui_nivel": ("src/web/app.js", r"^const NIVEL = "),
    "ui_pesos": ("src/web/paneles.js", r"tarjeta\(\"Pesos y gradientes de la red entrenada\""),
    "ui_gc": ("src/web/paneles.js", r"Verificación del gradiente"),
    "ui_mano": ("src/web/paneles.js", r"Un paso de entrenamiento a mano"),
}

PLANTILLA = r"""
---

## 6. La evidencia del entrenamiento: qué mirar y qué decir

Esta sección es un **mapa para defender el entrenamiento**: para cada afirmación («la red aprendió», «la retropropagación es correcta», «no hay gradientes que se desvanezcan»)
dice dónde está la prueba, cuánto vale en esta corrida y cómo comprobarla en vivo. El detalle completo, con todas las tablas y figuras, está en el Documento 1, sección 7.

| Afirmación | Prueba | Valor en esta corrida | Dónde verla |
|:---|:---|:---|:---|
| **La red aprende** | La pérdida $J$ baja en entrenamiento y validación | $J$ de entrenamiento de <<V:j_ent_ini>> a <<V:j_ent_fin>>; de validación, de <<V:j_val_ini>> a <<V:j_val_mejor>> (mejor época) | `reportes/log_entrenamiento.csv`; pestaña **Entrenamiento**, «Pérdida J por época» |
| **No memoriza** | Brecha pequeña entre $J$ de validación y de entrenamiento | <<V:brecha_J>> al final | Misma gráfica |
| **La parada temprana funciona** | Se detiene tras <<V:paciencia>> épocas sin mejorar la PR-AUC de validación y restaura los mejores pesos | <<V:n_epocas>> épocas entrenadas; mejor época <<V:mejor_epoca>> (PR-AUC de validación <<V:prauc_val_mejor>>) | «PR-AUC de validación (criterio de parada)» |
| **Los gradientes no se desvanecen ni explotan** | Norma del gradiente por capa y cociente capa 1 / capa de salida | cociente <<V:razon_cap1_cap4>> (del orden de 1: sano) | «Norma del gradiente ‖∇J‖ por capa»; `gradientes_por_capa.png` |
| **No hay neuronas ReLU muertas** | Fracción que vale 0 para todo ejemplo de validación | <<V:relu_muertas>> por capa al final (máximo en cualquier época: <<V:relu_muertas_max>>) | «Fracción de neuronas ReLU muertas» |
| **La retropropagación es correcta** | Gradiente analítico = gradiente numérico (diferencias centrales) | error relativo máximo <<V:gc_max>> en <<V:gc_n>> parámetros de la red entrenada | «Verificación del gradiente»; <<L:gc_f>>; <<L:t_gcheck>> |
| **El entrenamiento es reproducible** | Reentrenar con la misma semilla da los mismos pesos | <<V:repro_ok>> (diferencia máxima <<V:repro_dif>>) | `reportes/diagnostico_entrenamiento.json`; <<L:d_repro>> |
| **Los datos entran bien normalizados** | Media ≈ 0 y desviación ≈ 1 en entrenamiento (en las pruebas pueden desviarse: es la deriva entre escenarios). Las variables constantes en el entrenamiento no cuentan en la desviación mínima (su desviación es 0 por definición): <<V:oro_constantes>> | tabla de abajo | <<L:d_norm>> |

<<V:tabla_normalizacion>>

<<V:nota_constantes>>

### 6.1 Cómo leer la tabla de gradientes por capa

<<V:tabla_grad_capas>>

- **‖dW‖** es la norma de Frobenius del gradiente $\partial J/\partial W^{[l]}$ promediada sobre los mini-lotes de la época. Si la capa 1 (la más lejana de la salida) tuviera una norma miles de veces menor que la de la salida, habría **desvanecimiento**; si fuera miles de veces mayor, **explosión**.
- **‖ΔW‖/‖W‖** es el tamaño relativo del paso que dio Adam. Un valor del orden de $10^{-3}$ por paso es habitual; valores cercanos a 1 indicarían saltos que desestabilizan el aprendizaje.
- **Cociente final/inicial**: cómo cambia la norma del gradiente entre la primera y la última época. Suele bajar porque, al acercarse a un mínimo (o al punto de parada), el gradiente se hace pequeño: es una señal de convergencia.

### 6.2 Cómo se hace el *gradient checking* y cómo explicarlo en un minuto

<<V:tabla_gc>>

1. Se toma un parámetro $\theta_k$ (un peso o un sesgo) de la red ya entrenada.
2. Se calcula $J(\theta_k+\varepsilon)$ y $J(\theta_k-\varepsilon)$ con $\varepsilon=10^{-6}$ y se estima $\dfrac{J(\theta_k+\varepsilon)-J(\theta_k-\varepsilon)}{2\varepsilon}$ (**diferencias centrales**, error $O(\varepsilon^2)$).
3. Se compara con el gradiente que entregó la retropropagación (<<L:r_grad>>): error relativo $\dfrac{|g_a-g_n|}{\max(|g_a|+|g_n|,10^{-12})}$.
4. Debe ser menor que $10^{-5}$ con `float64`. Aquí el máximo fue <<V:gc_max>> y la mediana <<V:gc_mediana>>.

*Por qué desactiva el dropout:* con máscaras aleatorias $J$ cambiaría entre las dos evaluaciones y la derivada numérica no tendría sentido (por eso la prueba usa `dropout=0` y la misma semilla).
*Por qué no se repite en cada entrenamiento:* es costoso (dos evaluaciones de $J$ por parámetro); se hace en las pruebas (<<L:t_gcheck>>, sobre una red pequeña) y una vez sobre la red real (<<L:gc_f>>).

---

## 7. Matriz de trazabilidad

Cada fila es una cadena completa: **concepto → fórmula (sección de esta guía) → código (archivo:línea) → prueba automática → evidencia generada → pantalla de la interfaz.**
Si el profesor señala cualquier pieza, esta tabla dice dónde está todo lo demás.

| Concepto | Fórmula | Código | Prueba | Evidencia | Pantalla |
|:---|:---|:---|:---|:---|:---|
| Copia inmutable y huella | — | <<L:b_br_inm>>, <<L:b_br_sha>> | conciliación de etapas (<<L:t_et_conc>>) | `data/bronce/_manifiesto_bronce.json` | Etapas de datos › Bronce |
| Reglas de calidad, cuarentena | — | <<L:b_pl_aislar>>, <<L:b_pl_tx>> | <<L:t_plata>> (siembra errores); T5: <<L:t_plata_t5>> | `etapas_plata_reglas.csv`, `etapa_embudo.png` | Etapas de datos › Plata |
| Variables de cada cuenta | — | <<L:b_or_fn>>, ciclos: <<L:b_or_c3>> | integración (<<L:t_pipeline>>) | `etapas_oro_descriptivas.csv` | Etapas de datos › Oro |
| Normalización | 3.11 | <<L:esc_fit>> | normalización verificada (<<L:d_norm>>) | tabla de la sección 6 | Entrenamiento |
| Inicialización He | 3.7 | <<L:ini_w>> | <<L:t_gcheck>> | `diagnostico_entrenamiento.json` | Entrenamiento › Hiperparámetros |
| Propagación hacia adelante | 3.2 | <<L:r_forward>> | <<L:t_audit>> (se recalcula a mano) | `pesos_y_gradientes.json` | Simulador › Auditoría interna de la red |
| Pérdida BCE ponderada + L2 | 3.4 | <<L:r_perdida>> | <<L:t_gcheck>> | `log_entrenamiento.csv` | Entrenamiento › Pérdida J por época |
| Retropropagación | 3.5 | <<L:r_grad>> | <<L:t_gcheck>>; <<L:t_lab_gc>> (laboratorio) | `diagnostico_entrenamiento.json` (gradient check) | Entrenamiento › Verificación del gradiente |
| Corrección de pesos (Adam) | 3.6 | <<L:r_adam>> | <<L:t_xor>> | `razon_actualizacion` en el log | Entrenamiento › Razón de actualización |
| Mini-lotes y mezcla | — | <<L:r_perm>>, <<L:r_batch>> | reproducibilidad (<<L:d_repro>>) | `log_entrenamiento.csv` | Entrenamiento |
| Parada temprana | — | <<L:r_paciencia>>, <<L:r_restaurar>> | <<L:t_xor>> | `curvas_aprendizaje.png` | Entrenamiento › PR-AUC de validación |
| Pesos de clase | 3.10 | <<L:pesos_clase>> | <<L:t_gcheck>> (usa pesos de clase) | `pesos_clase` en `diagnostico_entrenamiento.json` | Entrenamiento › Hiperparámetros |
| Umbral del nivel ALTO | 3.13 | <<L:m_umbral>>, <<L:m_umb_calc>> | sin prueba unitaria propia; se evalúa en <<L:d_umbral>> | `metadatos.json`, `curvas_umbral.png` | Umbral y costo |
| Corrección de prevalencia | 3.10 | <<L:mo_prior>> | <<L:t_audit>> (odds × prevalencia/(1−prevalencia)) | `calibracion.csv` | Desempeño › Calibración |
| Explicación por oclusión | 3.16 | <<L:mo_caidas>> | <<L:t_ocl>> | — | Simulador › ¿Por qué esta puntuación? |
| Deriva (PSI) | 3.15 | <<L:mo_psi>>, <<L:e_psi>> | <<L:t_deriva>>; <<L:t_et_psi>> | `etapas_oro_psi_escenarios.csv` | Etapas de datos › Oro (PSI) |
| Pruebas estadísticas | 3.17 | <<L:p_multi>>, <<L:p_boot>>, <<L:p_mc>> | — | `multisemilla.csv`, `bootstrap_ic.csv`, `mcnemar.csv` | Desempeño › Pruebas estadísticas |
| Integridad del modelo | — | <<L:mo_sha_cmp>> | <<L:t_alterado>> | `modelos/metadatos.json` | Encabezado de la interfaz |
| Entrada sucia rechazada | — | <<L:mo_validar>> | <<L:t_sucios>> | informe del lote | Lote de cuentas |
| Simulador de cuentas | — | <<L:s_caso>>, <<L:s_presets>> | <<L:t_caso>>; <<L:t_presets>> | tabla de casos de la sección 9 | Simulador en vivo |
| Seguridad de la interfaz | — | <<L:i_lista>>, <<L:i_csp>> | <<L:t_ui_404>>; <<L:t_ui_csp>> | — | — |
| Laboratorio XOR | 3.5 (mismo método) | `src/web/laboratorio.js` | <<L:t_lab_gc>>; <<L:t_lab_uno>> | — | Laboratorio XOR |

---

## 8. Guion de demostración en vivo (unos 10 minutos)

**Antes de empezar** (en la terminal, una sola vez): `python src/interfaz.py` abre `http://127.0.0.1:8765`. Los nombres de pestañas y botones de abajo son exactamente los de la pantalla (<<L:ui_tabs>>).
Si va a mostrar los resultados con datos oficiales, ejecute antes `python src/pipeline.py --origen AMLSim-master.zip --backend numpy` (la interfaz y los documentos se actualizan solos).

| # | Dónde | Qué hacer | Qué decir |
|:--:|:---|:---|:---|
| 1 | Encabezado | Señalar las insignias (versión, backend, tipo de datos y los primeros caracteres del SHA-256). | «El modelo es el de la versión `<<V:version>>`; el motor verificó su huella SHA-256 al cargarlo, y los datos de esta corrida son <<V:datos_tipo>>.» |
| 2 | **Etapas de datos** › Bronce, Plata, Oro | Mostrar el embudo Bronce → Plata y las 22 validaciones. | «Bronce es la copia inmutable; Plata aplica C1–C5 y T1–T5 sin borrar en silencio (lo rechazado va a cuarentena); Oro entrega las <<V:n_vars_oro>> variables por cuenta, de las que la red usa <<V:n_vars>>.» |
| 3 | **Simulador en vivo** | Pulsar **Cargar caso normal** (<<L:ui_preset_n>>) y luego **Evaluar cuenta** (<<L:ui_eval>>). | «Se crearon transacciones explícitas para una cuenta nueva, se inyectaron en un escenario real y el motor completo las puntuó: puntaje <<V:preset_normal_p>>, nivel <<V:preset_normal_n>>.» |
| 4 | Simulador | Pulsar **Cargar caso sospechoso** (<<L:ui_preset_s>>). | «Estructuración con ciclo de 3 cuentas: puntaje <<V:preset_sospechoso_p>>, nivel <<V:preset_sospechoso_n>>: acción «Bloqueo preventivo y revisión inmediata por el oficial de cumplimiento (posible ROS ante la UIAF)».» |
| 5 | Simulador › «¿Por qué esta puntuación?» | Leer las razones y las caídas de logit por oclusión. | «Cada variable se reemplaza por su valor típico y se mide cuánto cae el logit: es una explicación local aproximada, no SHAP.» |
| 6 | Simulador › «La señal viajando por la red» y «Auditoría interna de la red» | Abrir la tabla de una neurona. | «Aquí está $z=\sum a_iw_i+b$ de cada neurona, la ReLU, y finalmente la sigmoide: es el forward de la sección 3.2 con los números reales de esta cuenta.» |
| 7 | Simulador | Mover **Cuentas distintas que le envían** (<<L:ui_fan>>) y ver cómo cambian puntaje y nivel. | «Más contrapartes distintas aumentan `contrapartes_origen` y `diversidad_origen`. El puntaje tiende a subir, pero no tiene por qué hacerlo de forma estrictamente monótona: la red combina las <<V:n_vars>> variables a la vez, así que un tramo que baje no es un error.» |
| 8 | Simulador | Pulsar **Pitufeo (fan-in)** y **Triangulación (ciclo)**. | «Son las tipologías de libro de texto **sin ajustar**: puntúan <<V:preset_pitufeo_n>> (<<V:preset_pitufeo_p>>) y <<V:preset_triangulacion_n>> (<<V:preset_triangulacion_p>>). Lo muestro porque es una limitación real, no un error de la interfaz (sección 11).» |
| 9 | **Lote de cuentas** | Elegir un escenario de prueba y pulsar **Puntuar el lote** (<<L:ui_lote>>); ordenar la tabla; filtrar. | «En un escenario que la red no vio, con las etiquetas conocidas, ¿cuántos fraudes hay en el 1 %, 5 % y 10 % de mayor puntaje?» |
| 10 | **Entrenamiento** | «Pérdida J por época», «Norma del gradiente por capa», «Fracción de neuronas ReLU muertas». | «La pérdida baja, el gradiente llega a la primera capa (cociente <<V:razon_cap1_cap4>>) y no hay neuronas muertas.» |
| 11 | Entrenamiento › «Pesos y gradientes de la red entrenada» | Alternar entre W y el gradiente de un lote; cambiar de capa. | «Cada celda es un peso o su gradiente: rojo/azul es el signo, la intensidad es la magnitud. Este es el gradiente que corrige los pesos en el paso Adam.» |
| 12 | Entrenamiento › «Verificación del gradiente» (<<L:ui_gc>>) | Mostrar la tabla analítico vs numérico. | «Error relativo máximo <<V:gc_max>>: la retropropagación está bien implementada.» |
| 13 | Entrenamiento › «Un paso de entrenamiento a mano» (<<L:ui_mano>>) | Recorrer forward, retropropagación y corrección. | «La misma red pequeña de la sección 4: antes de la corrección la probabilidad es <<V:ej_p_pct>> y, tras un paso, la pérdida baja en <<V:ej_baja_J>>.» |
| 14 | **Laboratorio XOR** | Entrenar la red pequeña en el navegador. | «Es el mismo método (He, ReLU, BCE, Adam, gradient checking) corriendo en vivo para que se vea la frontera de decisión formarse.» |
| 15 | **Desempeño** y **Umbral y costo** | Curvas ROC y PR, matriz de confusión, calibración; mover el umbral. | «Se reportan PR-AUC y *lift*, no solo exactitud: con prevalencia de <<V:prev_fan>> una exactitud alta no significa nada.» |
| 16 | **Documentos** | Abrir los dos documentos. | «Toda cifra y toda referencia `archivo:línea` se regeneran desde los reportes y el código.» |

**Plan B si algo falla.** Si la interfaz no abre: `python src/interfaz.py --no-abrir` y abrir la dirección a mano. Si el puerto está ocupado: `--puerto 8766`. Todo lo mostrado también está como archivos en `reportes/` y `reportes/figuras/`.

---

## 9. Los casos de demostración, medidos con el motor real

<<V:tabla_presets>>

*Escenario de fondo: `<<V:preset_fondo>>`.* El caso **normal** se toma de una cuenta real de bajo puntaje y el **sospechoso** se escala hasta que el motor lo puntúa ALTO (<<L:s_estruct>>); ambos están **verificados**
al construirse (<<L:s_presets>>). **Pitufeo** y **triangulación** son tipologías de libro de texto con parámetros fijos y **no** se ajustan para llegar a ALTO.
Una cuenta nueva **sin ninguna transacción** recibe puntaje <<V:sin_tx_puntaje>> (nivel <<V:sin_tx_nivel>>) y el motor la marca con `sin_transacciones = <<V:sin_tx_marcada>>`:
es un comportamiento fuera de lo que la red vio al entrenar y **no debe leerse como riesgo**.

---

## 10. Preguntas difíciles del profesor (con respuesta)

**1. ¿Por qué el gradiente en la salida es simplemente $p-y$?**
La pérdida por cuenta es $\ell=-[y\ln p+(1-y)\ln(1-p)]$ con $p=\sigma(z)$. Entonces $\partial\ell/\partial p=-y/p+(1-y)/(1-p)$ y $\sigma'(z)=p(1-p)$. Al multiplicar, $p(1-p)$ cancela los denominadores y queda $\partial\ell/\partial z=p-y$.
En el código aparece como <<K:bp_dz>>, con el factor $w_i/m$ del peso de clase y del promedio sobre el lote (derivación completa en 3.5).

**2. ¿Qué pasaría si inicializo todos los pesos en cero?**
Con ReLU y $W=0$, todas las preactivaciones valen $b$ (cero) y las activaciones son 0; los gradientes de todos los pesos son 0 (solo se movería el sesgo de salida) y la red no aprende. Con pesos iguales pero distintos de cero, las neuronas de una capa reciben **el mismo gradiente** y permanecen idénticas (simetría): una capa de 64 neuronas valdría como una sola.
La inicialización aleatoria rompe esa simetría y la varianza $2/n_{\text{entrada}}$ (He) mantiene la escala de las señales (<<L:ini_w>>).

**3. ¿Por qué ReLU en las capas ocultas y no sigmoide?**
La derivada de la sigmoide es como máximo $0{,}25$; en una cadena de capas el gradiente se multiplica por ese factor en cada una (con tres capas, $0{,}25^3\approx 0{,}016$): se **desvanece**. La ReLU tiene derivada 1 donde $z>0$ y no satura. Se comprobó en la práctica: el cociente entre la norma del gradiente de la primera capa y la de la salida es <<V:razon_cap1_cap4>>.

**4. ¿Cómo sabe que su retropropagación es correcta, y no solo que «la pérdida baja»?**
Porque la pérdida puede bajar con un gradiente equivocado. Se compara el gradiente analítico con el numérico de diferencias centrales: error relativo máximo <<V:gc_max>> en <<V:gc_n>> parámetros de la red entrenada (sección 6.2), y la prueba <<L:t_gcheck>> lo hace sobre todos los parámetros de una red pequeña.

**5. ¿Qué hace exactamente Adam y por qué la corrección de sesgo?**
Mantiene un promedio móvil del gradiente ($m$) y de su cuadrado ($v$). Como arrancan en 0, las primeras estimaciones están sesgadas hacia 0; se corrigen dividiendo por $1-\beta^t$ (<<L:ad_mh>>, <<L:ad_vh>>). El paso es $\eta\,\hat m/(\sqrt{\hat v}+\varepsilon)$ (<<L:ad_p>>): cada parámetro tiene su propia escala de paso.
*Limitación honesta:* no se comparó contra SGD con momentum; se eligió Adam por su estabilidad con pocos ajustes.

**6. ¿Dónde está la regularización L2 y por qué no es *weight decay*?**
En la pérdida (<<L:los_l2>>) y en el gradiente: $dW=a^{\top}\delta+2\lambda W$ (<<L:bp_dW>>). Es L2 clásica **dentro del gradiente**, que con Adam interactúa con la escala adaptativa del paso; AdamW la separaría. No se evaluó AdamW; con $\lambda=10^{-4}$ el efecto es pequeño.

**7. ¿Qué hace el dropout en la predicción?**
Nada: es **dropout invertido**. En entrenamiento, las neuronas activas se multiplican por $1/(1-q)$ (<<L:fwd_mask>>), así que la escala esperada se conserva y en predicción se usa la red completa sin ningún reescalado (<<L:r_drop_if>>).

**8. ¿La red es mejor que una regresión logística?**
<<V:veredicto_red_log>> La diferencia de PR-AUC (red − logística) va de <<V:dif_pr_auc_rango>>. La conclusión honesta es que la red es una herramienta legítima con ganancia **modesta**, y que sin variables de fuga ambas bajan mucho (secciones 8.2 y 8.7 del Documento 1).

**9. ¿Hay fuga de información?**
Se identificaron <<V:n_fuga>> variables de fuga (<<V:lista_fuga>>): en estos datos el <<V:fuga_peq_fraude>> de las cuentas con montos menores a 100 es fraudulento, y el <<V:fuga_dup_origen_fraude>> de las transacciones duplicadas sale de una cuenta fraudulenta. Son artefactos del simulador.
Por eso el modelo desplegado **las excluye** y se reporta la caída: PR-AUC en `20K_cycle200` de <<V:prauc_cf_cyc>> (con fuga) a <<V:prauc_sf_cyc>> (sin fuga). Además las variables no usan la etiqueta de otras cuentas ni `paso_fraude`, y el escalador se ajusta solo con entrenamiento.

**10. ¿Por qué PR-AUC y no exactitud o ROC-AUC?**
Con prevalencia de <<V:prev_fan>> un modelo que dice «nadie es fraude» acierta el <<V:prev_inv_fan>> de las veces. La PR-AUC mide la calidad del ordenamiento del lado que importa (los fraudes) y su línea base es la prevalencia; por eso se reporta también el *lift* = PR-AUC / prevalencia (<<V:lift_sf_fan>> en `20K_fanin200`). La ROC-AUC es optimista con clases muy desbalanceadas, porque la tasa de falsos positivos se diluye en muchos negativos.

**11. ¿El puntaje es una probabilidad?**
No. Se entrenó con pesos de clase (que inflan la probabilidad del fraude), así que el puntaje predice en promedio <<V:pm_crudo_fan>> cuando la frecuencia real es <<V:prev_fan>> (ECE <<V:ece_crudo_fan>>). La corrección $\text{odds}_{real}=\text{odds}_{modelo}\times\pi/(1-\pi)$ (<<L:mo_prior>>, factor <<V:factor_prior>>) baja el ECE a <<V:ece_aj_fan>>.
Es una **corrección de escala por prevalencia**, no una calibración (no usa un calibrador ajustado con datos). Mientras no se calibre, el puntaje se usa como **ranking**.

**12. ¿Cómo eligió el umbral?**
El umbral ALTO (<<V:umbral_alto>>) maximiza el F1 en **validación** (<<L:m_umbral>>), nunca en prueba. El umbral MEDIO (<<V:umbral_medio>>) es el percentil 80 de los puntajes de validación: es operativo (capacidad de revisión), no estadístico. En la pestaña **Umbral y costo** se ve cómo cambia el costo total según cuánto cueste un falso negativo frente a un falso positivo.

**13. ¿La diferencia entre escenarios no invalida los resultados?**
No los invalida, pero obliga a leerlos con cuidado: el umbral se fijó con una prevalencia de entrenamiento de <<V:prev_ent>> y la precisión cae mecánicamente cuando la prevalencia real es menor (en `20K_cycle200` es <<V:prev_cyc>> y la precisión al umbral es <<V:u_prec_cyc>>, frente a <<V:u_prec_fan>> en `20K_fanin200`). La PR-AUC y el *lift* son comparables entre escenarios; la precisión y el recall al umbral, no.

**14. ¿Por qué el caso «pitufeo» no sale ALTO si es un patrón clásico?**
Porque el modelo no aprende «pitufeo» como concepto: aprende combinaciones de las <<V:n_vars>> variables en los datos de entrenamiento, y un caso con 12 remitentes, una transferencia cada uno y un solo giro puede quedar por debajo del umbral (<<V:preset_pitufeo_n>>, <<V:preset_pitufeo_p>>).
Se muestra tal cual: ajustar el caso hasta que salga ALTO sería fabricar la demostración. Es un hallazgo sobre la cobertura de la red, y la razón por la que se supervisa con reglas de negocio.

**15. ¿Qué haría con datos reales de una entidad?**
(1) Calibrar con una muestra reciente y etiquetas de casos reales (ROS), no de simulador. (2) Revisar equidad por segmento. (3) Monitorear la deriva con PSI por variable y por puntaje (ya está en el motor, <<L:mo_deriva>>). (4) Reentrenar con una ventana comparable. (5) Mantener decisión humana sobre toda alerta.
Y no usar las variables de fuga ni tomar el desempeño de AMLSim como estimación del desempeño real.

---

## 11. Lo que NO se debe afirmar (limitaciones, en una frase cada una)

- «El modelo detecta lavado de activos»: **no**; detecta cuentas que participan en patrones inyectados por un simulador.
- «El puntaje es una probabilidad»: **no**; es un ranking (ECE crudo <<V:ece_crudo_fan>>).
- «La red supera claramente a la logística»: **no**; la ventaja es modesta y depende del escenario (<<V:n_gana>> de <<V:n_comp>> comparaciones significativas a favor de la red, <<V:n_pierde>> en contra).
- «McNemar prueba la superioridad»: **no**; supone independencia y las cuentas forman una red: es optimista.
- «La oclusión equivale a SHAP»: **no**; es una explicación local simple.
- «El modelo es justo»: **no se evaluó** equidad; solo se evitó usar atributos personales.
- «Funciona con cualquier ventana temporal»: **no**; asume una ventana comparable a la de entrenamiento (<<V:ventana_ent>> días).
- «Las tipologías de libro de texto siempre se detectan»: **no**; pitufeo <<V:preset_pitufeo_n>> y triangulación <<V:preset_triangulacion_n>> en esta corrida.
- «Una cuenta sin transacciones tiene riesgo alto»: **no**; es un caso fuera de distribución que el motor marca aparte.
- «El modelo depende de comportamiento y no de tamaño»: **no está demostrado**. Las variables más importantes por permutación son <<V:imp_top3>> en esta corrida y <<V:anexo_imp_top3>> en la corrida del Anexo A; si dominan variables de monto, pueden ser un proxy del tamaño del cliente.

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
| **Época / mini-lote** | Una pasada por todos los datos / un grupo de <<V:lote_n>> cuentas sobre el que se calcula un gradiente. |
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
2. `python src/interfaz.py` abre sin errores; las 8 pestañas cargan y el encabezado muestra la versión `<<V:version>>`.
3. Los dos documentos de `docs/` se acaban de regenerar (la fecha de la portada coincide con la de hoy).
4. Se sabe explicar, **sin mirar**, las secciones 3.2 (forward), 3.5 (retropropagación) y 4 (traza a mano).
5. Se tienen a mano tres cifras: PR-AUC y *lift* en un escenario de prueba (<<V:prauc_sf_fan>> y <<V:lift_sf_fan>>×), error del *gradient checking* (<<V:gc_max>>) y la caída por quitar la fuga (<<V:prauc_cf_cyc>> → <<V:prauc_sf_cyc>> en `20K_cycle200`).
6. Se tiene claro qué es de la corrida con datos oficiales (Anexo A del Documento 1) y qué es de esta corrida (<<V:datos_tipo>>).
7. Se dicen en voz alta las limitaciones de la sección 11 **antes** de que las pregunte el profesor.
"""
