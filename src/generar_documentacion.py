"""Genera los dos documentos del proyecto desde los reportes y el código REAL.

    python src/generar_documentacion.py              # escribe docs/*.md y, si hay pandoc, docs/*.docx
    python src/generar_documentacion.py --sin-docx   # solo Markdown

Salida:
    docs/01_Documento_Tecnico_Resultados.md      informe técnico: qué se hizo y qué resultados dio
    docs/02_Guia_Sustentacion_Matematica_y_Codigo.md   guía de sustentación: matemática, código bloque por bloque, preguntas

Cómo se evita que la documentación mienta:
  * Las cifras no se escriben a mano: salen de reportes/ y modelos/ (src/doc_datos.py).
  * Las referencias `archivo:línea` se buscan con expresiones regulares en el código actual (src/doc_comun.py).
  * Al terminar se verifica que no quede ninguna marca sin resolver, que cada `archivo:línea` exista, que cada figura exista y
    que los archivos citados existan. Si algo falla, el proceso termina con error y NO deja un documento a medias.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import doc_guia_a
import doc_guia_b
import doc_guia_c
import doc_tecnico
from config import RAIZ
from doc_comun import ErrorDocumentacion, Fuente, f, miles, pct, resolver, tabla
from doc_datos import Datos

DOCS = RAIZ / "docs"
ANEXO = DOCS / "anexos" / "informe_resultados_corrida_oficial.md"
SALIDAS = {"tecnico": "01_Documento_Tecnico_Resultados", "guia": "02_Guia_Sustentacion_Matematica_y_Codigo"}

# archivos que existen en el proyecto pero que no tienen entrada propia en la guía A
INVENTARIO_EXTRA = [
    ("src/doc_comun.py, src/doc_datos.py, src/doc_tecnico.py, src/doc_guia_a.py, src/doc_guia_b.py, src/doc_guia_c.py",
     "Plantillas y datos de los documentos: cada cifra y cada `archivo:línea` se calcula al generar.", "`reportes/`, `modelos/`, código", "texto"),
    ("tests/datos_sinteticos.py", "Genera datos sintéticos con el esquema de AMLSim para probar el pipeline sin descargar nada.", "—", "`data/bronce/`"),
]


# ----------------------------------------------------------------------------- inventario con conteo real de líneas
def contar_lineas(fuente, ruta):
    p = RAIZ / ruta
    if p.is_dir():
        return sum(len(q.read_text(encoding="utf-8").splitlines()) for q in sorted(p.rglob("*"))
                   if q.is_file() and q.suffix in (".py", ".js", ".html", ".css"))
    return fuente.total(ruta)


def tabla_inventario(fuente):
    """Una fila por archivo (o grupo de archivos) con el conteo REAL de líneas, en el orden del flujo de trabajo."""
    filas = []

    def fila(etiqueta, que, entra, sale, n):
        filas.append([etiqueta, que, entra, sale, miles(n)])

    for ruta, que, entra, sale in doc_guia_a.INVENTARIO:
        if ruta == "tests/":                                    # las pruebas se cuentan aparte de los datos sintéticos
            fila(f"`tests/prueba_*` ({len(list((RAIZ / 'tests').glob('prueba_*')))} archivos)", que, entra, sale,
                 sum(fuente.total(f"tests/{q.name}") for q in sorted((RAIZ / "tests").glob("prueba_*"))))
            continue
        fila(f"`{ruta}`", que, entra, sale, contar_lineas(fuente, ruta))
    for rutas, que, entra, sale in INVENTARIO_EXTRA:
        lista = [r.strip() for r in rutas.split(",")]
        etiqueta = f"`src/doc_*.py` ({len(lista)} archivos)" if len(lista) > 1 else f"`{lista[0]}`"
        fila(etiqueta, que, entra, sale, sum(contar_lineas(fuente, r) for r in lista))
    return tabla(["Archivo", "Qué hace", "Entra", "Sale", "Líneas"], filas, "llllr")


# ----------------------------------------------------------------------------- Anexo A: informe real del autor
def tablas_md(texto):
    """[(titulo de la sección ##, DataFrame)] con cada tabla de barras verticales de un Markdown."""
    out, titulo, bloque = [], "", []

    def cerrar():
        nonlocal bloque
        if len(bloque) >= 3:
            filas = [[c.strip() for c in l.strip().strip("|").split("|")] for l in bloque]
            out.append((titulo, pd.DataFrame(filas[2:], columns=filas[0])))
        bloque = []

    for l in texto.splitlines():
        if l.startswith("|"):
            bloque.append(l)
            continue
        cerrar()
        if l.startswith("## "):
            titulo = l[3:].strip()
    cerrar()
    return out


def _num(x):
    return float(str(x).replace(",", "."))


def anexo_a(registro):
    registro["anexo_imp_top3"] = "n/d"
    if not ANEXO.exists():
        return ("*No se encontró `docs/anexos/informe_resultados_corrida_oficial.md`. Cópielo allí (es el `informe_resultados.md` de la "
                "corrida con datos oficiales) y vuelva a generar este documento.*")
    texto = ANEXO.read_text(encoding="utf-8")
    tabs = tablas_md(texto)
    por = {t.split(".")[0].strip(): d for t, d in tabs}          # '1', '2', ... -> tabla
    partes = ["Este anexo reproduce, **sin modificar**, las tablas del archivo `docs/anexos/informe_resultados_corrida_oficial.md`: el informe de la corrida del autor "
              "con los datos oficiales de AMLSim (backend NumPy, 10 semillas). **Son las cifras de referencia.** Las secciones 1 a 12 de este documento describen "
              f"la corrida cuyos datos se indican en la portada (datos {registro['datos_tipo']}); las dos corridas usan el mismo código, y por eso sus cifras "
              "no deben mezclarse.", ""]
    lectura = []
    try:                                                        # lectura automática: todo sale de las tablas del anexo
        cal = por["6"]
        s = cal[(cal["experimento"] == "sin_variables_de_fuga") & (cal["modelo"] == "red_densa")]
        prev = {r["conjunto"]: _num(r["prevalencia"]) for _, r in s.iterrows()}
        media = {r["conjunto"]: _num(r["prob_media_predicha"]) for _, r in s.iterrows()}
        ece = {r["conjunto"]: _num(r["ECE"]) for _, r in s.iterrows()}
        m2 = por["2"]
        m2 = m2[m2["experimento"] == "sin_variables_de_fuga"]
        fr = []
        for _, r in m2.iterrows():
            c = r["conjunto"]
            fr.append(f"`{c}`: PR-AUC de la red {r['red_media']} frente a {r['log_media']} de la logística (diferencia {r['dif_media_red_menos_log']}, "
                      f"IC 95 % de {r['dif_IC95_inf']} a {r['dif_IC95_sup']}, p de Wilcoxon {r['p_wilcoxon']}); la prevalencia es {pct(prev[c], 1)}, "
                      f"así que la red es unas {_num(r['red_media']) / prev[c]:.0f} veces mejor que el azar")
        lectura.append("**Desempeño sin variables de fuga (el modelo desplegado).** " + "; ".join(fr) + ".")
        c3 = por["3"]
        c3 = c3[c3["modelo"] == "red_densa"]
        lectura.append("**Efecto de las variables de fuga en la red.** " + "; ".join(
            f"en `{r['conjunto']}` la PR-AUC pasa de {r['pr_auc_con_fuga']} a {r['pr_auc_sin_fuga']} (caída de {r['caida']})" for _, r in c3.iterrows()) + ".")
        c = next(iter(prev))
        lectura.append(f"**Calibración.** En `{c}` el puntaje crudo predice en promedio {pct(media[c], 1)} de fraude cuando la frecuencia real es {pct(prev[c], 1)} "
                       f"(unas {media[c] / prev[c]:.1f} veces más) y el ECE es {f(ece[c], 3)}: el puntaje **no** es una probabilidad.")
        imp = por["7"]
        registro["anexo_imp_top3"] = ", ".join(f"`{r['variable']}` ({r['caida_pr_auc']})" for _, r in imp.head(3).iterrows())
        lectura.append(f"**Variables que más importan (permutación).** {registro['anexo_imp_top3']}. Si dominan variables de monto y de contrapartes, "
                       "la red depende del tamaño de la actividad, lo que puede ser un proxy del tamaño del cliente.")
    except (KeyError, ValueError, StopIteration, ZeroDivisionError) as ex:
        lectura = [f"*No se pudo generar la lectura automática del anexo ({type(ex).__name__}: {ex}). Las tablas de abajo son las originales.*"]
    partes += ["**Lectura del anexo** (calculada desde las tablas de abajo):", ""] + [f"- {x}" for x in lectura] + [""]
    cuerpo = []
    for l in texto.splitlines():
        if l.startswith("# "):
            continue                                            # el título original no se repite
        m = re.match(r"## (\d+)\.\s*(.*)", l)
        cuerpo.append(f"### A.{m.group(1)} {m.group(2)}" if m else l)
    return "\n".join(partes + ["\n".join(cuerpo).strip()])


# ----------------------------------------------------------------------------- verificación del resultado
def verificar(nombre, md, fuente):
    errores = []
    sobrantes = re.findall(r"<<[A-Z]+:[^>]*>>", md)
    if sobrantes:
        errores.append(f"marcas sin resolver: {sobrantes[:5]}")
    # `archivo:línea` que existan y caigan dentro del archivo
    n_ref = 0
    for ruta, ln in re.findall(r"`((?:src|tests)/[\w./\-]+\.(?:py|js|html|css)):(\d+)`", md):
        n_ref += 1
        try:
            total = fuente.total(ruta)
        except ErrorDocumentacion as ex:
            errores.append(str(ex))
            continue
        if not 1 <= int(ln) <= total:
            errores.append(f"{ruta}:{ln} fuera del archivo ({total} líneas)")
    # figuras
    for fig in re.findall(r"\]\((\.\./reportes/figuras/[\w.\-]+)\)", md):
        if not (DOCS / fig).resolve().exists():
            errores.append(f"figura inexistente: {fig}")
    # archivos citados entre comillas invertidas (sin comodines ni marcadores)
    for ruta in sorted(set(re.findall(r"`((?:src|tests|modelos|reportes|data|docs)/[\w./\-]+\.(?:py|js|html|css|csv|json|md|npz|png|docx))`", md))):
        propios = {f"docs/{n}.{e}" for n in SALIDAS.values() for e in ("md", "docx")}      # los genera este mismo proceso
        if not (RAIZ / ruta).exists() and ruta not in propios:
            errores.append(f"archivo citado que no existe: {ruta}")
    if errores:
        raise ErrorDocumentacion(f"{nombre}: " + "; ".join(errores[:12]))
    return n_ref


def a_docx(md_ruta):
    pandoc = shutil.which("pandoc")
    if not pandoc:
        print("  [aviso] pandoc no está instalado: se generó solo Markdown (para Word: pandoc archivo.md -o archivo.docx).")
        return None
    salida = md_ruta.with_suffix(".docx")
    cmd = [pandoc, str(md_ruta), "-o", str(salida), "--from", "markdown+tex_math_dollars+pipe_tables+link_attributes+implicit_figures",
           f"--resource-path={DOCS}", "--toc", "--toc-depth=3", "-V", "lang=es"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  [aviso] pandoc no pudo convertir {md_ruta.name}: {r.stderr.strip()[:300]}")
        return None
    # Una fórmula que pandoc no entiende no hace fallar la conversión: la deja como texto LaTeX crudo («$$...$$») en el Word.
    # Se detecta por dos vías (aviso de pandoc y búsqueda de delimitadores en el XML) para que no pase en silencio.
    problemas = [l for l in r.stderr.splitlines() if "TeX math" in l or "math" in l.lower() and "WARNING" in l]
    import re, zipfile
    with zipfile.ZipFile(salida) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    texto = re.sub(r"<[^>]+>", "", xml)
    crudos = len(re.findall(r"\$\$", texto))
    n_formulas = xml.count("<m:oMath>")
    if problemas or crudos:
        raise SystemExit(f"{md_ruta.name}: hay fórmulas que pandoc no pudo convertir (delimitadores «$$» sueltos: {crudos}; avisos: {problemas[:2]}). "
                         "Cambie el comando LaTeX no soportado por uno equivalente.")
    print(f"  {salida.name}: {n_formulas} fórmulas convertidas a ecuaciones de Word")
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sin-docx", action="store_true", help="no convertir a Word")
    a = ap.parse_args()

    fuente = Fuente(RAIZ)
    registro = Datos().registro()
    registro["tabla_inventario"] = tabla_inventario(fuente)
    registro["anexo_a"] = anexo_a(registro)

    anclas, bloques = {}, {}
    for m in (doc_tecnico, doc_guia_a, doc_guia_b, doc_guia_c):
        # Un ancla con el mismo nombre en dos módulos apuntaría en silencio al último que se cargue:
        # se detiene la generación para que la cita no cambie de archivo sin que nadie lo note.
        for clave, destino in getattr(m, "ANCLAS", {}).items():
            if clave in anclas and anclas[clave] != destino:
                raise SystemExit(f"Ancla duplicada con destinos distintos: {clave!r} -> {anclas[clave]} y {destino} ({m.__name__})")
        anclas.update(getattr(m, "ANCLAS", {}))
        bloques.update(getattr(m, "BLOQUES", {}))
    plantillas = {"tecnico": doc_tecnico.PLANTILLA,
                  "guia": doc_guia_a.PLANTILLA + doc_guia_b.PLANTILLA + doc_guia_c.PLANTILLA}

    DOCS.mkdir(exist_ok=True)
    resultados = {}
    for clave, plantilla in plantillas.items():                  # primero se genera y verifica TODO; después se escribe
        md = resolver(plantilla.strip() + "\n", registro, anclas, bloques, fuente)
        n_ref = verificar(SALIDAS[clave], md, fuente)
        resultados[clave] = (md, n_ref)

    for clave, (md, n_ref) in resultados.items():
        ruta = DOCS / f"{SALIDAS[clave]}.md"
        ruta.write_text(md, encoding="utf-8")
        palabras = len(re.findall(r"\w+", md))
        print(f"  {ruta.relative_to(RAIZ)}: {md.count(chr(10)) + 1:,} líneas, {palabras:,} palabras, {n_ref} referencias archivo:línea verificadas")
        if not a.sin_docx:
            d = a_docx(ruta)
            if d:
                print(f"  {d.relative_to(RAIZ)}: {d.stat().st_size / 1024:.0f} KB")
    print("Documentación generada y verificada.")


if __name__ == "__main__":
    try:
        main()
    except ErrorDocumentacion as e:
        sys.exit(f"ERROR de documentación: {e}")
