"""Pruebas del servidor de la interfaz (src/interfaz.py), levantándolo en un puerto libre dentro de la propia prueba.

  1. Páginas y recursos: index, CSS, JS, figuras, reportes y documentos se sirven con el tipo correcto y cabeceras de seguridad.
  2. Lista blanca: nada fuera de src/web, reportes/figuras, reportes y docs; intentos de salir de la carpeta dan 404.
  3. /api/estado, /api/reportes, /api/presets, /api/pesos devuelven la estructura que usa el front-end.
  4. /api/simular: caso sospechoso → ALTO con auditoría completa; recorte de parámetros; errores 422 legibles.
  5. /api/puntuar: escenario de prueba, archivos subidos (CSV) y errores (sin columnas, sin archivos, cuerpo vacío o gigante).
  6. Concurrencia: 8 solicitudes simultáneas devuelven el mismo resultado (el motor se protege con un candado).
  7. Los archivos JS del front-end pasan `node --check` (si hay node) y no hay HTML/JS en línea (política CSP).
"""
import http.client
import json
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import interfaz                                                               # noqa: E402
from simulador import cargar_fondo                                            # noqa: E402

ok = lambda msg: print(f"[OK] {msg}")
servidor, servicio = interfaz.crear_servidor("127.0.0.1", 0)
BASE = f"http://127.0.0.1:{servidor.server_address[1]}"
threading.Thread(target=servidor.serve_forever, daemon=True).start()


def pedir(ruta, cuerpo=None, crudo=None, cabeceras=None):
    datos = crudo if crudo is not None else (json.dumps(cuerpo).encode() if cuerpo is not None else None)
    req = urllib.request.Request(BASE + ruta, datos, {"Content-Type": "application/json", **(cabeceras or {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def jpedir(*a, **k):
    s, h, b = pedir(*a, **k)
    return s, json.loads(b)


# 1) recursos y cabeceras
s, h, b = pedir("/")
assert s == 200 and h["Content-Type"].startswith("text/html") and b"<title>" in b
assert "script-src 'self'" in h["Content-Security-Policy"] and h["X-Content-Type-Options"] == "nosniff" and h["Cache-Control"] == "no-store"
for ruta, tipo in [("/estilo.css", "text/css"), ("/app.js", "text/javascript"), ("/graficos.js", "text/javascript"), ("/paneles.js", "text/javascript"),
                   ("/laboratorio.js", "text/javascript"), ("/figuras/etapa_embudo.png", "image/png"), ("/reportes/resumen_metricas.csv", "text/csv")]:
    s, h, b = pedir(ruta)
    assert s == 200 and h["Content-Type"].startswith(tipo) and len(b) > 100, ruta
ok("index, CSS, JS, figuras y reportes se sirven con su tipo y cabeceras CSP / nosniff / no-store")

# 2) lista blanca
for ruta in ["/../src/config.py", "/figuras/..%2f..%2fsrc%2fconfig.py", "/docs/..%2fREADME.md", "/reportes/..%2fmodelos%2fmetadatos.json",
             "/src/config.py", "/config.py", "/%2e%2e/%2e%2e/etc/passwd", "/figuras/etapa_embudo.png/../../src/config.py", "/reportes/pesos.exe", "/nada"]:
    s, _, b = pedir(ruta)
    assert s == 404 and b"import" not in b, f"{ruta} → {s}"
ok("lista blanca: 10 intentos de recorrido de rutas o archivos no permitidos devuelven 404 sin contenido")

# 3) API de información
s, E = jpedir("/api/estado")
assert s == 200 and E["motor_listo"] and E["auditoria_disponible"] and len(E["columnas"]) == 28 and len(E["parametros"]) == 11
assert {"nombre", "etiqueta", "grupo", "min", "max", "paso", "ayuda"} <= set(E["parametros"][0])
s, R = jpedir("/api/reportes")
assert s == 200 and R["diagnostico"]["n_parametros"] == 4481 and "figuras" in R and R["etapas"]["plata"]["validaciones"]
s, P = jpedir(f"/api/presets?fondo={E['fondo_defecto']}")
assert s == 200 and set(P["presets"]) == {"normal", "sospechoso", "pitufeo", "triangulacion"}
s, W = jpedir("/api/pesos")
assert s == 200 and len(W["W"]) == 4 and len(W["W"][0]) == 28 and len(W["W"][0][0]) == 64 and len(W["dW_lote"][3]) == 16
s, _ = jpedir("/api/presets?fondo=no_existe")
assert s == 422
ok("/api/estado, /api/reportes, /api/presets y /api/pesos devuelven lo que consume el front-end (28 variables, 11 parámetros, 4 capas)")

# 4) simulador
s, r = jpedir("/api/simular", {"fondo": E["fondo_defecto"], "parametros": P["presets"]["sospechoso"]})
d = r["detalle"]
assert s == 200 and d["nivel"] == "ALTO" and len(d["variables"]) == 28 and len(d["capas"]) == 4 and len(d["salida"]["contribuciones"]) == 16
assert len(r["caso"]["tabla"]) == min(r["caso"]["transacciones_simuladas"], 300)
s, r2 = jpedir("/api/simular", {"fondo": E["fondo_defecto"], "parametros": {"monto_enviado": -5, "n_remitentes": 10 ** 6}})
assert s == 200 and r2["parametros"]["monto_enviado"] >= 1 and r2["parametros"]["n_remitentes"] <= 200
s, e = jpedir("/api/simular", {"parametros": {"monto_enviado": "abc"}})
assert s == 422 and "numérico" in e["error"]
s, e = jpedir("/api/simular", {"fondo": "no_existe"})
assert s == 422 and "desconocido" in e["error"]
s, e = jpedir("/api/simular", crudo=b"[1,2,3]")
assert s == 422 and "objeto JSON" in e["error"]
s, e = jpedir("/api/simular", crudo=b"{no es json")
assert s == 422
ok(f"/api/simular: caso sospechoso = ALTO ({d['puntaje']:.3f}); recorta fuera de rango; 422 con mensaje claro para texto, escenario y JSON inválidos")

# 5) lote
s, L = jpedir("/api/puntuar", {"demo": E["fondo_defecto"]})
assert s == 200 and L["total"] == len(cargar_fondo(E["fondo_defecto"])[0])
assert L["resumen_real"]["aciertos_top5pct"] > L["resumen_real"]["prevalencia"] * L["resumen_real"]["revisadas_top5pct"], "debe ordenar mejor que el azar"
assert L["alertas"][0]["ranking"] == 1 and L["alertas"][0]["puntaje_riesgo"] >= L["alertas"][-1]["puntaje_riesgo"]
cuentas, trans, _ = cargar_fondo(E["fondo_defecto"])
s, L2 = jpedir("/api/puntuar", {"cuentas_csv": cuentas.to_csv(index=False), "transacciones_csv": trans.to_csv(index=False)})
assert s == 200 and L2["resumen_real"] is None and L2["informe"]["cuentas_puntuadas"] == len(cuentas)
a1 = {x["cuenta_id"]: x["puntaje_riesgo"] for x in L["alertas"]}
assert all(abs(a1[x["cuenta_id"]] - x["puntaje_riesgo"]) < 1e-9 for x in L2["alertas"] if x["cuenta_id"] in a1)
s, e = jpedir("/api/puntuar", {"cuentas_csv": "a,b\n1,2\n", "transacciones_csv": "x,y\n1,2\n"})
assert s == 422 and "cuenta_id" in e["error"]
s, e = jpedir("/api/puntuar", {})
assert s == 422 and "Suba" in e["error"]
s, _, _ = pedir("/api/puntuar", crudo=b"")
assert s == 413, "cuerpo vacío"
con = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1])          # declara un cuerpo gigante sin enviarlo
con.putrequest("POST", "/api/puntuar"); con.putheader("Content-Length", str(interfaz.MAX_BYTES + 1)); con.endheaders()
resp = con.getresponse()
assert resp.status == 413 and "MB" in json.loads(resp.read())["error"]
con.close()
ok(f"/api/puntuar: demo y CSV subidos dan los mismos puntajes ({L['total']} cuentas); ordena mejor que el azar; 422 con mensajes claros")

# 6) concurrencia
cuerpo = {"fondo": E["fondo_defecto"], "parametros": P["presets"]["normal"]}
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(lambda _: jpedir("/api/simular", cuerpo), range(8)))
assert all(s == 200 for s, _ in res) and len({round(r["detalle"]["puntaje"], 12) for _, r in res}) == 1
ok("8 solicitudes simultáneas a /api/simular → mismo puntaje (sin condiciones de carrera)")

# 7) front-end estático
html = (RAIZ / "src" / "web" / "index.html").read_text(encoding="utf-8")
assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html) and not re.search(r"\son\w+\s*=", html), "HTML/JS en línea viola la CSP"
js = sorted((RAIZ / "src" / "web").glob("*.js"))
assert {p.name for p in js} == {"app.js", "graficos.js", "laboratorio.js", "paneles.js"}
if shutil.which("node"):
    for p in js:
        r = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True)
        assert r.returncode == 0, f"{p.name}: {r.stderr}"
    ok(f"front-end: {len(js)} archivos JS con sintaxis válida (node --check) y sin código en línea (CSP)")
else:
    ok("front-end: sin código en línea (node no disponible: no se revisó la sintaxis)")
servidor.shutdown()
print("Todas las pruebas de la interfaz pasaron.")
