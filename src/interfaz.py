"""Interfaz web local del sistema de scoring (solo biblioteca estándar + el motor de riesgo; no instala nada más).

    python src/interfaz.py                 # abre http://127.0.0.1:8765
    python src/interfaz.py --puerto 9000 --no-abrir

Pestañas (ver src/web/):
  Simulador en vivo   arma el comportamiento de una cuenta (o carga un caso normal / sospechoso), la puntúa con el motor
                      completo y muestra la AUDITORÍA INTERNA: variables, activaciones capa por capa y la neurona de salida
  Lote                sube cuentas.csv + transacciones.csv (o usa un escenario de prueba) y lista las alertas
  Etapas              estadísticas de Bronce, Plata y Oro
  Desempeño           métricas, ROC, precisión-recall, matriz de confusión, calibración, pruebas estadísticas
  Umbral y costo      trade-off falsos positivos / falsos negativos con costos editables
  Entrenamiento       curvas, gradientes por capa, pesos W y b, gradient checking, verificaciones
  Laboratorio         una red pequeña aprende XOR en el navegador mostrando cada gradiente
  Documentos          descarga de la documentación generada
Archivos del front-end (src/web/): index.html, estilo.css, graficos.js (gráficos SVG propios), app.js (núcleo, simulador y
lote), paneles.js (etapas, desempeño, umbral, entrenamiento, documentos) y laboratorio.js (XOR en el navegador).

Seguridad: escucha solo en 127.0.0.1 por defecto; no guarda cuentas ni montos; límite de tamaño por solicitud; solo sirve
archivos de una lista (web/, reportes/ y docs/) sin permitir salir de esas carpetas. Para exponerla a otros equipos use la
API (src/api.py) detrás del gateway de la entidad, no este servidor.
"""
import argparse
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from config import ESCENARIO_ENTRENAMIENTO, ESCENARIOS, RAIZ, RUTA_BRONCE, RUTA_ORO, RUTA_REPORTES
from utils import leer_tabla, limpiar_json

WEB = Path(__file__).resolve().parent / "web"
DOCS = RAIZ / "docs"
MAX_BYTES = 80 * 1024 * 1024
MAX_FILAS_RESPUESTA = 1000
TIPOS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".json": "application/json; charset=utf-8", ".csv": "text/csv; charset=utf-8", ".png": "image/png",
         ".md": "text/markdown; charset=utf-8",
         ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
CSV_REPORTES = ["resumen_metricas", "importancia_variables", "estadistica_univariada", "resumen_multisemilla", "bootstrap_ic",
                "mcnemar", "calibracion", "correlacion_variables", "etapas_plata_reglas", "etapas_oro_descriptivas",
                "etapas_oro_vif", "etapas_oro_psi_escenarios", "etapas_bronce_columnas"]
JSON_REPORTES = {"diagnostico": "diagnostico_entrenamiento", "ejemplo_didactico": "ejemplo_didactico", "etapas": "etapas_resumen"}


def _leer_json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


class Servicio:
    def __init__(self, carpeta_modelos=None):
        self.error_motor, self.motor = None, None
        self.bloqueo = threading.Lock()
        self._fondos, self._presets, self._oro = {}, {}, None
        try:
            from motor_riesgo import MotorRiesgo
            self.motor = MotorRiesgo() if carpeta_modelos is None else MotorRiesgo(carpeta_modelos)
        except Exception as e:                           # sin modelo entrenado, la interfaz igual abre
            self.error_motor = f"{type(e).__name__}: {e}"
        pruebas = [e for e in ESCENARIOS if e != ESCENARIO_ENTRENAMIENTO]
        self.fondo_defecto = pruebas[0] if pruebas else ESCENARIOS[0]

    # ------------------------------------------------------------------ información
    @staticmethod
    def _datos_reales():
        """Datos oficiales = Bronce tiene manifiesto y este no declara que el origen es sintético."""
        ruta = RUTA_BRONCE / "_manifiesto_bronce.json"
        try:
            return bool(ruta.exists() and not json.loads(ruta.read_text(encoding="utf-8")).get("sintetico", False))
        except (OSError, ValueError):
            return False

    def estado(self):
        from simulador import PARAMETROS
        m = self.motor
        return {"motor_listo": m is not None, "error_motor": self.error_motor,
                "datos_reales": self._datos_reales(),
                "auditoria_disponible": bool(m is not None and hasattr(m.modelo, "traza")),
                "modelo": None if m is None else {k: m.meta.get(k) for k in (
                    "version", "entrenado_utc", "backend", "umbral_alto", "umbral_medio", "ventana_dias_entrenamiento",
                    "sha256_modelo", "metricas_prueba", "prevalencia_entrenamiento", "factor_prior")},
                "columnas": None if m is None else list(m.columnas), "escenarios_demo": ESCENARIOS,
                "escenario_entrenamiento": ESCENARIO_ENTRENAMIENTO, "fondo_defecto": self.fondo_defecto,
                "parametros": [{"nombre": n, "etiqueta": e, "grupo": g, "min": lo, "max": hi, "paso": st, "ayuda": ay}
                               for n, e, g, lo, hi, st, ay in PARAMETROS],
                "documentos": sorted(p.name for p in DOCS.glob("*") if p.suffix in (".md", ".docx")) if DOCS.exists() else []}

    def reportes(self):
        out = {}
        for nombre in CSV_REPORTES:
            ruta = RUTA_REPORTES / f"{nombre}.csv"
            out[nombre] = pd.read_csv(ruta).to_dict("records") if ruta.exists() else None
        for clave, archivo in JSON_REPORTES.items():
            out[clave] = _leer_json(RUTA_REPORTES / f"{archivo}.json")
        fig = RUTA_REPORTES / "figuras"
        out["figuras"] = sorted(p.name for p in fig.glob("*.png")) if fig.exists() else []
        return out

    # ------------------------------------------------------------------ simulador
    def _oro_tabla(self):
        if self._oro is None:
            self._oro = leer_tabla(RUTA_ORO / "oro_cuentas")
        return self._oro

    def fondo(self, escenario):
        from simulador import cargar_fondo
        if escenario not in self._fondos:
            self._fondos[escenario] = cargar_fondo(escenario)
        return self._fondos[escenario]

    def presets(self, escenario):
        from simulador import presets_desde_oro
        if self.motor is None:
            raise RuntimeError(f"El motor no está disponible ({self.error_motor}).")
        if escenario not in self._presets:
            cuentas, tx, _ = self.fondo(escenario)
            with self.bloqueo:
                self._presets[escenario] = presets_desde_oro(self._oro_tabla(), int(tx["paso"].max()), motor=self.motor,
                                                             fondo=(cuentas, tx))
        return {"escenario": escenario, "presets": self._presets[escenario]}

    def simular(self, cuerpo):
        from simulador import construir_caso
        if self.motor is None:
            raise RuntimeError(f"El motor no está disponible ({self.error_motor}). Entrene el modelo primero.")
        if not hasattr(self.motor.modelo, "traza"):
            raise RuntimeError("La auditoría capa por capa requiere el modelo NumPy (entrene con --backend numpy).")
        esc = cuerpo.get("fondo") or self.fondo_defecto
        cuentas, tx, _ = self.fondo(esc)
        c, t, id_obj, parametros = construir_caso(cuerpo.get("parametros"), cuentas, tx)
        with self.bloqueo:
            detalle = self.motor.auditar(c, t, id_obj)
        nuevas = t.iloc[len(tx):]
        return {"parametros": parametros, "detalle": detalle,
                "caso": {"transacciones_simuladas": int(len(nuevas)),
                         "recepciones": int((nuevas["cuenta_destino"] == id_obj).sum()),
                         "envios": int((nuevas["cuenta_origen"] == id_obj).sum()),
                         "contrapartes_creadas": int(len(c) - len(cuentas) - 1),
                         "tabla": nuevas.head(300).assign(
                             origen=lambda d: np.where(d["cuenta_origen"] == id_obj, "CUENTA-SIM", d["cuenta_origen"].astype(str)),
                             destino=lambda d: np.where(d["cuenta_destino"] == id_obj, "CUENTA-SIM", d["cuenta_destino"].astype(str))
                         )[["origen", "destino", "monto", "paso"]].to_dict("records")},
                "fondo": {"escenario": esc, "cuentas": int(len(cuentas)), "transacciones": int(len(tx)),
                          "ventana": int(tx["paso"].max())}}

    # ------------------------------------------------------------------ lote
    def puntuar(self, cuerpo):
        from simulador import cargar_fondo
        if self.motor is None:
            raise RuntimeError(f"El motor no está disponible ({self.error_motor}). Entrene el modelo primero.")
        etiqueta = None
        if cuerpo.get("demo"):
            cuentas, trans, etiqueta = cargar_fondo(cuerpo["demo"])
        else:
            if not cuerpo.get("cuentas_csv") or not cuerpo.get("transacciones_csv"):
                raise ValueError("Suba cuentas.csv y transacciones.csv, o use el escenario de prueba.")
            cuentas = pd.read_csv(io.StringIO(cuerpo["cuentas_csv"]))
            trans = pd.read_csv(io.StringIO(cuerpo["transacciones_csv"]))
            for col, tabla, nom in (("cuenta_id", cuentas, "cuentas"), ("cuenta_origen", trans, "transacciones")):
                if col not in tabla.columns:
                    raise ValueError(f"El archivo de {nom} no tiene la columna «{col}». Revise el contrato de datos.")
        with self.bloqueo:
            alertas, informe = self.motor.puntuar(cuentas, trans, cuerpo.get("inicio_ventana") or None)
        resumen_real = None
        if etiqueta is not None:
            alertas["es_fraude_real"] = alertas["cuenta_id"].map(etiqueta).fillna(0).astype(int)   # solo demo
            y = alertas["es_fraude_real"].to_numpy()
            resumen_real = {"fraudes_reales": int(y.sum()), "prevalencia": float(y.mean())}
            for frac in (0.01, 0.05, 0.10):
                k = max(1, int(round(frac * len(y))))
                resumen_real[f"aciertos_top{int(frac * 100)}pct"] = int(y[:k].sum())
                resumen_real[f"revisadas_top{int(frac * 100)}pct"] = k
        return {"informe": informe, "resumen_real": resumen_real, "total": int(len(alertas)),
                "mostrando": int(min(len(alertas), MAX_FILAS_RESPUESTA)),
                "alertas": alertas.head(MAX_FILAS_RESPUESTA).fillna("").to_dict("records")}


def _archivo_permitido(carpeta: Path, nombre: str, sufijos):
    """Ruta de `nombre` dentro de `carpeta` solo si es un archivo directo con sufijo permitido (sin '..' ni subcarpetas)."""
    nombre = Path(nombre).name
    f = carpeta / nombre
    return f if f.suffix in sufijos and f.is_file() else None


def crear_manejador(servicio: Servicio):
    class Manejador(BaseHTTPRequestHandler):
        server_version = "InterfazRiesgo/2.0"

        def _enviar(self, codigo, tipo, datos: bytes, extra=None):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(datos)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                                                        "style-src 'self' 'unsafe-inline'; script-src 'self'")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(datos)

        def _json(self, codigo, obj):
            self._enviar(codigo, "application/json; charset=utf-8", json.dumps(limpiar_json(obj), ensure_ascii=False).encode("utf-8"))

        def _archivo(self, f: Path, descarga=False):
            extra = {"Content-Disposition": f'attachment; filename="{f.name}"'} if descarga else None
            self._enviar(200, TIPOS[f.suffix], f.read_bytes(), extra)

        def log_message(self, formato, *args):            # nunca registrar contenido; solo método y ruta
            print(f"[{self.log_date_time_string()}] {self.command} {urlparse(self.path).path}")

        def do_GET(self):
            url = urlparse(self.path)
            ruta, q = url.path, parse_qs(url.query)
            try:
                if ruta in ("/", "/index.html"):
                    return self._archivo(WEB / "index.html")
                if ruta == "/api/estado":
                    return self._json(200, servicio.estado())
                if ruta == "/api/reportes":
                    return self._json(200, servicio.reportes())
                if ruta == "/api/presets":
                    return self._json(200, servicio.presets((q.get("fondo") or [servicio.fondo_defecto])[0]))
                if ruta == "/api/pesos":
                    d = _leer_json(RUTA_REPORTES / "pesos_y_gradientes.json")
                    return self._json(200 if d else 404, d or {"error": "Aún no hay pesos: corra diagnostico_entrenamiento.py"})
                if ruta.startswith("/figuras/"):
                    f = _archivo_permitido(RUTA_REPORTES / "figuras", ruta[len("/figuras/"):], {".png"})
                    if f:
                        return self._archivo(f)
                elif ruta.startswith("/reportes/"):
                    f = _archivo_permitido(RUTA_REPORTES, ruta[len("/reportes/"):], {".csv", ".json"})
                    if f:
                        return self._archivo(f, descarga=True)
                elif ruta.startswith("/docs/"):
                    f = _archivo_permitido(DOCS, ruta[len("/docs/"):], {".md", ".docx"})
                    if f:
                        return self._archivo(f, descarga=True)
                else:
                    f = _archivo_permitido(WEB, ruta.lstrip("/"), {".css", ".js"})
                    if f:
                        return self._archivo(f)
                return self._json(404, {"error": "No encontrado"})
            except (ValueError, FileNotFoundError) as e:
                return self._json(422, {"error": str(e)})
            except RuntimeError as e:
                return self._json(503, {"error": str(e)})
            except Exception as e:
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})

        def do_POST(self):
            ruta = urlparse(self.path).path
            if ruta not in ("/api/puntuar", "/api/simular"):
                return self._json(404, {"error": "No encontrado"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n <= 0 or n > MAX_BYTES:
                    return self._json(413, {"error": f"Solicitud vacía o mayor a {MAX_BYTES // 2**20} MB."})
                cuerpo = json.loads(self.rfile.read(n))
                if not isinstance(cuerpo, dict):
                    raise ValueError("El cuerpo debe ser un objeto JSON.")
                return self._json(200, servicio.puntuar(cuerpo) if ruta == "/api/puntuar" else servicio.simular(cuerpo))
            except (ValueError, FileNotFoundError, KeyError, NotImplementedError,
                    pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                return self._json(422, {"error": str(e)})
            except RuntimeError as e:
                return self._json(503, {"error": str(e)})
            except Exception as e:
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})

    return Manejador


def crear_servidor(host="127.0.0.1", puerto=8765, servicio=None):
    servicio = servicio or Servicio()
    return ThreadingHTTPServer((host, puerto), crear_manejador(servicio)), servicio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--no-abrir", action="store_true")
    a = ap.parse_args()
    servidor, servicio = crear_servidor(a.host, a.puerto)
    if servicio.error_motor:
        print(f"AVISO: motor no disponible ({servicio.error_motor}). Se podrán ver reportes, no puntuar.")
    url = f"http://{a.host}:{a.puerto}"
    print(f"Interfaz en {url}   (Ctrl+C para cerrar)")
    if not a.no_abrir:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrado.")


if __name__ == "__main__":
    main()
