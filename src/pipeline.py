"""Ejecuta TODO el proyecto de punta a punta: Bronce → Plata → Oro → estadísticas → red → pruebas → documentos.

    python src/pipeline.py --origen AMLSim-master.zip   # datos oficiales de IBM/AMLSim (ZIP descargado de GitHub)
    python src/pipeline.py                              # igual, pero descargando el ZIP de GitHub (necesita internet)
    python src/pipeline.py --sintetico                  # sin internet: genera datos SINTÉTICOS con el formato de AMLSim
    python src/pipeline.py --origen X --interfaz        # al terminar abre la interfaz en http://127.0.0.1:8765

Opciones útiles:
    --backend numpy|keras|sklearn   motor de la red (por defecto numpy: retropropagación escrita a mano, la que se explica en la guía)
    --semillas 10                   semillas de las pruebas estadísticas (Wilcoxon necesita ≥ 6 para poder dar p < 0,05)
    --epocas 200                    tope de épocas (manda la parada temprana)
    --solo-oro                      se detiene después de las estadísticas de Bronce, Plata y Oro (sin entrenar)
    --sin-pruebas                   omite las pruebas de integración (no recomendado)
    --sin-docs                      omite la generación de los documentos
    --forzar                        permite reemplazar Bronce si su contenido cambió

Cada paso imprime un encabezado y, si falla, el pipeline se detiene en ese paso con su código de salida: no sigue con datos o
modelos a medias. Cada paso también se puede correr solo (el mapa de archivos está en docs/02_Guia_Sustentacion_Matematica_y_Codigo.md, §1).
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
RAIZ = SRC.parent
TESTS = RAIZ / "tests"
ORIGEN_SINTETICO = RAIZ / "data" / "origen_sintetico"
MANIFIESTO = RAIZ / "data" / "bronce" / "_manifiesto_bronce.json"
CUENTAS_SINTETICAS = 6000                                    # cuentas por escenario en los datos sintéticos (como en la corrida entregada)


def correr(paso, total, titulo, *cmd, interprete=None):
    """Ejecuta un paso; si termina con error, detiene todo el pipeline (no se sigue con resultados a medias)."""
    print(f"\n{'=' * 78}\n{paso}/{total}  {titulo}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run([interprete or sys.executable, *map(str, cmd)], cwd=RAIZ)
    if r.returncode != 0:
        sys.exit(f"\nEl paso {paso}/{total} «{titulo}» falló (código {r.returncode}). Pipeline detenido.")
    print(f"[{paso}/{total}] terminado en {time.perf_counter() - t0:.1f} s", flush=True)


def bronce_previo_es_sintetico():
    """True si el Bronce que ya está en disco se creó con datos sintéticos (el manifiesto lo declara)."""
    try:
        return bool(json.loads(MANIFIESTO.read_text(encoding="utf-8")).get("sintetico", False))
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", help="ZIP o carpeta de AMLSim (por defecto se descarga de GitHub)")
    ap.add_argument("--sintetico", action="store_true", help="genera y usa datos sintéticos con el formato crudo de AMLSim")
    ap.add_argument("--backend", choices=["keras", "numpy", "sklearn"], default="numpy")
    ap.add_argument("--semillas", default="10")
    ap.add_argument("--epocas", default="200")
    ap.add_argument("--solo-oro", action="store_true")
    ap.add_argument("--sin-pruebas", action="store_true")
    ap.add_argument("--sin-docs", action="store_true")
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--interfaz", action="store_true", help="al terminar, abre la interfaz")
    a = ap.parse_args()
    if a.sintetico and a.origen:
        sys.exit("Use --sintetico o --origen, no ambos.")

    forzar = a.forzar
    if not a.sintetico and bronce_previo_es_sintetico():
        # Los datos sintéticos de una corrida anterior no deben bloquear la corrida con datos reales: se reemplazan, y se avisa.
        print("Aviso: el Bronce existente es SINTÉTICO; se reemplaza por los datos indicados (se usa --forzar automáticamente).")
        forzar = True

    pruebas = [("prueba de integración del motor", TESTS / "prueba_integracion.py"),
               ("prueba del simulador", TESTS / "prueba_simulador.py"),
               ("prueba de las estadísticas de etapas", TESTS / "prueba_etapas.py"),
               ("prueba de la interfaz (servidor, API y front-end)", TESTS / "prueba_interfaz.py")]
    usa_node = shutil.which("node") is not None
    if usa_node:
        pruebas.append(("prueba del laboratorio XOR (JavaScript)", TESTS / "prueba_laboratorio.js"))
    pasos_datos = 5 + (1 if a.sintetico else 0)
    total = pasos_datos if a.solo_oro else pasos_datos + 4 + (0 if a.sin_pruebas else len(pruebas)) + (0 if a.sin_docs else 1)
    n = 0

    def siguiente():
        nonlocal n
        n += 1
        return n

    if a.sintetico:
        correr(siguiente(), total, "DATOS SINTÉTICOS con el formato crudo de AMLSim", TESTS / "datos_sinteticos.py", CUENTAS_SINTETICAS)
    origen = ["--origen", str(ORIGEN_SINTETICO)] if a.sintetico else (["--origen", a.origen] if a.origen else [])
    correr(siguiente(), total, "BRONCE: ingesta con linaje (SHA-256)", SRC / "bronce_ingesta.py", *origen, *(["--forzar"] if forzar else []))
    correr(siguiente(), total, "PRUEBA de las reglas de Plata (errores sembrados)", TESTS / "prueba_reglas_plata.py")
    correr(siguiente(), total, "PLATA: limpieza, cuarentena y validación", SRC / "plata_limpieza.py")
    correr(siguiente(), total, "ORO: variables por cuenta", SRC / "oro_variables.py")
    correr(siguiente(), total, "ESTADÍSTICAS de Bronce, Plata y Oro", SRC / "estadisticas_etapas.py")
    if a.solo_oro:
        print("\nListo (solo datos). Estadísticas en reportes/etapas_resumen.json y reportes/figuras/etapa_*.png.")
        return

    correr(siguiente(), total, "PRUEBA de la retropropagación (gradient checking y XOR)", TESTS / "prueba_retropropagacion.py")
    correr(siguiente(), total, "MODELO: línea base logística + red densa", SRC / "modelo_red_densa.py", "--backend", a.backend, "--epocas", a.epocas)
    correr(siguiente(), total, "ENTRENAMIENTO: evidencia (log por época, gradientes, mini-traza)", SRC / "diagnostico_entrenamiento.py",
           "--backend", a.backend, "--epocas", a.epocas)
    correr(siguiente(), total, "PRUEBAS ESTADÍSTICAS (multisemilla, bootstrap, McNemar, calibración)", SRC / "pruebas_estadisticas.py",
           "--backend", a.backend, "--semillas", a.semillas, "--epocas", a.epocas)
    if not a.sin_pruebas:
        for titulo, ruta in pruebas:
            correr(siguiente(), total, titulo.upper(), ruta, interprete="node" if ruta.suffix == ".js" else None)
    if not a.sin_docs:
        correr(siguiente(), total, "DOCUMENTOS: informe técnico y guía de sustentación (.md y .docx)", SRC / "generar_documentacion.py")
    if not usa_node and not a.sin_pruebas:
        print("\nAviso: node no está instalado, así que no se ejecutó tests/prueba_laboratorio.js (el laboratorio XOR sí funciona en el navegador).")
    print("\nListo. Interfaz: python src/interfaz.py   |   Documentos: docs/   |   Evidencia: reportes/")
    if a.interfaz:
        subprocess.run([sys.executable, SRC / "interfaz.py"], cwd=RAIZ)


if __name__ == "__main__":
    main()
