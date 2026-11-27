# AMLSim → red neuronal densa (SARLAFT)

Sistema completo de detección de cuentas sospechosas de lavado de activos: **Bronce → Plata → Oro → red neuronal → motor de riesgo → interfaz**,
con la retropropagación escrita a mano en NumPy, evidencia del entrenamiento, estadísticas de cada etapa de datos y dos documentos
(informe técnico y guía de sustentación) que se generan solos a partir de los resultados y del código.

> **Estado de esta entrega.** Los resultados, gráficos y documentos incluidos se generaron con datos **sintéticos** que tienen el formato crudo de
> AMLSim (la descarga del repositorio de IBM no estuvo disponible al construirla). La interfaz lo declara en la insignia «datos» y el informe en su portada.
> Para obtener las cifras con los datos oficiales, ejecute la corrida de la sección 2. Las cifras de la corrida oficial del autor están
> en `docs/anexos/informe_resultados_corrida_oficial.md` y en el Anexo A del informe técnico.

## 1. Instalar y ver la interfaz (2 comandos)

```bash
pip install -r requirements.txt
python src/interfaz.py            # abre http://127.0.0.1:8765  (opciones: --puerto 9000, --no-abrir)
```

Se probó con Python 3.13. La interfaz usa únicamente la biblioteca estándar y el motor de riesgo (sin Streamlit, sin Plotly, sin internet).

## 2. Reproducir todo con los datos oficiales de AMLSim

```bash
python src/pipeline.py --origen AMLSim-master.zip --interfaz
```

`AMLSim-master.zip` es el repositorio descargado de GitHub (*Code → Download ZIP* en https://github.com/IBM/AMLSim). Sin `--origen`, el pipeline intenta descargarlo solo.
Sin internet y solo para probar: `python src/pipeline.py --sintetico`. El pipeline reemplaza automáticamente un Bronce sintético anterior; en cambio **no** sobrescribe
datos reales con sintéticos sin `--forzar`.

El pipeline ejecuta, en este orden, y se detiene en el primer paso que falle:

| # | Paso | Qué deja |
|---|---|---|
| 1 | `bronce_ingesta.py` | Copia cruda inmutable de cada escenario + `data/bronce/_manifiesto_bronce.json` (SHA-256, bytes, filas) |
| 2 | `tests/prueba_reglas_plata.py` | Prueba cada regla de Plata con errores sembrados |
| 3 | `plata_limpieza.py` | `data/plata/` (cuentas y transacciones limpias, cuarentena con regla y motivo, reporte de calidad, 22 validaciones) |
| 4 | `oro_variables.py` | `data/oro/oro_cuentas` (33 variables por cuenta) |
| 5 | `estadisticas_etapas.py` | Estadísticas de Bronce, Plata y Oro: `reportes/etapas_*.csv`, `etapas_resumen.json`, `figuras/etapa_*.png` |
| 6 | `tests/prueba_retropropagacion.py` | *Gradient checking* y aprendizaje de XOR |
| 7 | `modelo_red_densa.py` | Línea base logística + red densa, con y sin variables de fuga → `modelos/`, `reportes/` |
| 8 | `diagnostico_entrenamiento.py` | Evidencia del entrenamiento: log por época, normas de gradiente, pesos, mini-traza a mano |
| 9 | `pruebas_estadisticas.py` | 10 semillas, Wilcoxon, bootstrap, McNemar, calibración → `reportes/informe_resultados.md` |
| 10 | pruebas de integración | Motor, simulador, etapas, interfaz y laboratorio XOR (este último necesita `node`) |
| 11 | `generar_documentacion.py` | `docs/01_…` y `docs/02_…` en `.md` y `.docx` (el `.docx` necesita `pandoc`) |

Opciones: `--backend numpy|keras|sklearn` (por defecto `numpy`, que es el que se explica en la guía), `--semillas`, `--epocas`, `--solo-oro`, `--sin-pruebas`, `--sin-docs`, `--forzar`.
Todos los documentos y cifras se regeneran con `python src/generar_documentacion.py`; el generador **falla** si una cifra, una referencia `archivo:línea` o una fórmula no se puede resolver.

## 3. Qué hay en la interfaz

| Pestaña | Para qué sirve |
|---|---|
| Simulador en vivo | Se arma el comportamiento de una cuenta (botones *Cargar caso normal*, *Cargar caso sospechoso*, *Pitufeo (fan-in)*, *Triangulación (ciclo)*), se evalúa con el motor completo y se ve el puntaje, el nivel (BAJO / MEDIO / ALTO), las razones (*Explicabilidad local*) y la *Auditoría interna de la red* capa por capa |
| Lote de cuentas | Puntúa un escenario de prueba o dos CSV propios y lista las alertas, con filtros |
| Etapas de datos | Estadísticas de Bronce (lo que llegó), Plata (lo que se limpió y cuánto costó) y Oro (variables, PSI, correlación) |
| Desempeño | Matriz de confusión, ROC, precisión–recall, distribución de puntajes, calibración, pruebas estadísticas |
| Umbral y costo | Cambio de umbral y costos editables de falsos negativos / falsos positivos |
| Entrenamiento | Pérdida y exactitud por época, normas de gradiente por capa, pesos y gradientes de un lote real, verificación del gradiente, un paso de entrenamiento a mano |
| Laboratorio XOR | Una red pequeña aprende XOR en el navegador mostrando cada gradiente |
| Documentos | Descarga de los dos documentos |

## 4. Correspondencia con la estructura de proyecto solicitada

La estructura original del proyecto (`src/`, `tests/`, `modelos/`, `reportes/`) se conservó; esta tabla dice dónde está cada pieza pedida.

| Se pidió | Está en |
|---|---|
| `data/` | `data/bronce`, `data/plata`, `data/oro` (y `data/origen_sintetico` solo para la corrida sintética) |
| `model/neural_network.py` | `src/red_densa_numpy.py` (red, retropropagación, Adam) |
| `model/train.py` | `src/modelo_red_densa.py` (experimento completo) y `src/diagnostico_entrenamiento.py` (evidencia del entrenamiento) |
| `app/dashboard.py` | `src/interfaz.py` (servidor) y `src/web/` (pantallas) |
| `docs/01_Documento_Tecnico_Resultados.md` | `docs/01_Documento_Tecnico_Resultados.md` y `.docx` |
| `docs/02_Guia_Sustentacion_Matematica_y_Codigo.md` | `docs/02_Guia_Sustentacion_Matematica_y_Codigo.md` y `.docx` |
| `requirements.txt` | `requirements.txt` |

**Streamlit y Plotly no se usaron.** Al construir esta entrega no se podían instalar paquetes, así que la interfaz es un servidor de la biblioteca estándar con HTML y
JavaScript (gráficos SVG propios), que no necesita instalar nada. El motor (`MotorRiesgo`) está separado de la interfaz, de modo que una pantalla en Streamlit
se agrega como un archivo nuevo que lo importe, sin tocar el resto.

## 5. Estructura

| Ruta | Contenido |
|---|---|
| `src/config.py` | Rutas, escenarios, semilla, grupo de variables de fuga |
| `src/bronce_ingesta.py` | Copia cruda inmutable + manifiesto (origen, SHA-256, bytes, filas) |
| `src/plata_limpieza.py` | Reglas C1–C5 y T1–T5, cuarentena, 22 validaciones, reporte de calidad |
| `src/oro_variables.py` | 33 variables por cuenta (fan-in/out, ráfagas normalizadas, ciclos, flujos) |
| `src/estadisticas_etapas.py` | Estadísticas y figuras de Bronce, Plata y Oro |
| `src/red_densa_numpy.py` | Red densa con retropropagación explícita, Adam, L2, dropout y registro por época |
| `src/modelo_red_densa.py` | Línea base logística + red densa (NumPy / Keras / sklearn), evaluación, importancia por permutación |
| `src/diagnostico_entrenamiento.py` | Curvas, gradientes por capa, neuronas muertas, *gradient checking*, mini-traza 2→2→1 |
| `src/pruebas_estadisticas.py` | Mann-Whitney, δ de Cliff, multisemilla, bootstrap, Wilcoxon, McNemar, calibración |
| `src/motor_riesgo.py` | Motor de puntuación: valida entrada, calcula variables, puntúa, explica, mide deriva |
| `src/simulador.py` | Convierte parámetros de comportamiento en transacciones reales y las puntúa |
| `src/interfaz.py`, `src/web/` | Servidor local y pantallas |
| `src/puntuar_lote.py`, `src/api.py` | Proceso por lotes y API REST |
| `src/generar_documentacion.py`, `src/doc_*.py` | Generador de los dos documentos (cifras y referencias al código verificadas al generar) |
| `tests/` | Pruebas: reglas de Plata, retropropagación, integración, simulador, etapas, interfaz, laboratorio XOR, y generador de datos sintéticos |
| `modelos/`, `reportes/` | Modelo entrenado con `metadatos.json` (versión, umbral, SHA-256) y toda la evidencia generada |

## 6. Límites que conviene decir en voz alta

* AMLSim es un **simulador**: el desempeño no estima el de una entidad real. Las 5 variables de fuga (`config.FEATURES_FUGA`) son artefactos del simulador; el modelo desplegado no las usa y se evalúa con y sin ellas.
* La ventaja de la red sobre la regresión logística es **modesta y mixta** (informe técnico, sección 8.7).
* El puntaje crudo **no es una probabilidad**; la «probabilidad ajustada» solo corrige la escala global con la prevalencia de entrenamiento (sección 8.8).
* Las tipologías de libro de texto (*pitufeo*, *triangulación*) no llegan siempre a ALTO, y una cuenta sin transacciones queda fuera de lo que la red vio al entrenar (secciones 9 y 11).
* La explicación local es por oclusión: es una aproximación, no SHAP.

## 7. Integración en un ambiente real

El entrenamiento deja en `modelos/` el modelo, el preprocesador y `metadatos.json` (versión, umbral, columnas, huella SHA-256 y distribución de referencia).
`src/motor_riesgo.py` los carga, verifica la huella y puntúa.

| Pieza | Archivo | Uso |
|---|---|---|
| Motor | `src/motor_riesgo.py` | `MotorRiesgo().puntuar(cuentas, transacciones)` → puntaje, nivel, ranking, razones, informe y deriva |
| Lote | `src/puntuar_lote.py` | `python src/puntuar_lote.py --cuentas c.csv --transacciones t.csv --salida salida/` (CSV de alertas + JSON de auditoría) |
| API | `src/api.py` | `pip install -r requirements-servicio.txt` y `API_KEY=... uvicorn api:app --app-dir src` → `/salud`, `/modelo`, `/puntuar` |
| Contenedor | `Dockerfile` | `docker build -t amlsim-riesgo .` y `docker run -e API_KEY=... -p 8000:8000 amlsim-riesgo` |
| Prueba | `tests/prueba_integracion.py` | El motor reproduce el pipeline, rechaza datos sucios, detecta modelo alterado y deriva |

Ejemplo de llamada: `curl -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d @solicitud.json localhost:8000/puntuar`

**Contrato de entrada.** `cuentas`: `cuenta_id`, `saldo_inicial`. `transacciones`: `cuenta_origen`, `cuenta_destino`, `monto`, `fecha` (o `paso`). Se aplican las reglas T1–T5 de Plata;
lo inválido no se puntúa y queda contado en el informe. El modelo se entrenó con una ventana de ~149 días: puntúe sobre ventanas comparables (el motor advierte si difieren mucho).

**Operación y gobierno (lo decide la entidad).**
* **Umbrales:** ALTO = umbral que maximiza F1 en validación; MEDIO = 20 % superior de la validación. Deben ajustarse a la capacidad real de revisión de cumplimiento.
* **Monitoreo:** PSI del puntaje y de las variables contra la referencia (ESTABLE / VIGILAR / ALERTA). ALERTA ⇒ revisar y reentrenar.
* **Versionado y auditoría:** cada ejecución registra versión del modelo, conteos y rechazos. El modelo no carga si su SHA-256 no coincide con `metadatos.json`.
* **Persona en el circuito:** el puntaje prioriza revisiones; la decisión y el reporte a la UIAF son del oficial de cumplimiento.
* **Datos:** la API no registra cuentas ni montos, solo conteos. Despliéguela detrás del gateway y TLS de la entidad y rote `API_KEY`.
* **Antes de producción:** reentrenar y validar con datos reales de la entidad.
