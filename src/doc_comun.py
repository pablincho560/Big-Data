"""Utilidades de la generación de documentación (usadas por generar_documentacion.py).

Idea central: la documentación NO se escribe «a mano» con números y líneas de código copiados. Las plantillas contienen
marcas que se resuelven al generar:

    <<V:clave>>   valor ya formateado (número, tabla Markdown...) calculado desde reportes/ y modelos/
    <<L:ancla>>   referencia `archivo:línea` buscada con una expresión regular en el código REAL
    <<N:ancla>>   solo el número de línea
    <<K:ancla>>   referencia en negrita seguida de la línea de código real (para comentar línea por línea)
    <<C:bloque>>  extracto de código real con sus números de línea

Si un número cambia (otro dataset, otra semilla) o una línea se mueve (se edita el código), el documento se regenera y sigue
siendo coherente. Si un ancla ya no existe, la generación se detiene con un error claro: es mejor eso que un documento que
apunte a una línea equivocada.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
TOKEN = re.compile(r"<<([A-Z]+):([A-Za-z0-9_.\-]+)>>")


class ErrorDocumentacion(Exception):
    pass


# ----------------------------------------------------------------------------- código fuente
class Fuente:
    """Lee archivos del proyecto una sola vez y localiza líneas por expresión regular."""

    def __init__(self, raiz=RAIZ):
        self.raiz = Path(raiz)
        self._cache = {}

    def lineas(self, rel):
        if rel not in self._cache:
            ruta = self.raiz / rel
            if not ruta.exists():
                raise ErrorDocumentacion(f"El archivo citado no existe: {rel}")
            self._cache[rel] = ruta.read_text(encoding="utf-8").splitlines()
        return self._cache[rel]

    def total(self, rel):
        return len(self.lineas(rel))

    def buscar(self, rel, patron, desde=1):
        """Número de línea (desde 1) de la primera línea >= `desde` que cumple la expresión regular."""
        rx = re.compile(patron)
        for i, linea in enumerate(self.lineas(rel)[desde - 1:], start=desde):
            if rx.search(linea):
                return i
        raise ErrorDocumentacion(f"Ancla no encontrada en {rel}: /{patron}/ (desde la línea {desde})")

    def ref(self, rel, patron, desde=1):
        return f"`{rel}:{self.buscar(rel, patron, desde)}`"

    def bloque(self, rel, ini, fin=None, n=None, desde=1, lenguaje="python"):
        """Código real entre la línea que cumple `ini` y la primera posterior que cumple `fin` (o `n` líneas)."""
        a = self.buscar(rel, ini, desde)
        if fin is not None:
            b = self.buscar(rel, fin, a)
        else:
            b = min(a + (n or 1) - 1, self.total(rel))
        lineas = self.lineas(rel)[a - 1:b]
        # quitar sangría común para que el extracto sea legible, conservando los números de línea reales
        sangria = min((len(l) - len(l.lstrip()) for l in lineas if l.strip()), default=0)
        cuerpo = "\n".join(f"{a + i:>4}  {l[sangria:]}" for i, l in enumerate(lineas))
        return f"*{rel}, líneas {a}–{b}*\n\n```{lenguaje}\n{cuerpo}\n```"


def resolver(texto, registro, ancla, bloques, fuente):
    """Reemplaza las marcas <<TIPO:clave>> en una sola pasada (el texto insertado no se vuelve a analizar)."""

    def sustituir(m):
        tipo, clave = m.groups()
        if tipo == "V":
            if clave not in registro:
                raise ErrorDocumentacion(f"Valor sin definir: <<V:{clave}>>")
            return str(registro[clave])
        if tipo in ("L", "N", "K"):
            if clave not in ancla:
                raise ErrorDocumentacion(f"Ancla sin definir: <<{tipo}:{clave}>>")
            rel, patron = ancla[clave][:2]
            desde = ancla[clave][2] if len(ancla[clave]) > 2 else 1
            if isinstance(desde, str):                       # «desde» puede ser otra ancla (la búsqueda sigue a esa línea)
                rel_d, pat_d = ancla[desde][:2]
                desde = fuente.buscar(rel_d, pat_d)
            n = fuente.buscar(rel, patron, desde)
            if tipo == "K":
                texto = fuente.lineas(rel)[n - 1].strip()
                texto = texto if len(texto) <= 118 else texto[:117] + "…"
                return f"**`{rel}:{n}`** {codigo_inline(texto)}"
            return f"`{rel}:{n}`" if tipo == "L" else str(n)
        if tipo == "C":
            if clave not in bloques:
                raise ErrorDocumentacion(f"Bloque de código sin definir: <<C:{clave}>>")
            return fuente.bloque(*bloques[clave][:3], **(bloques[clave][3] if len(bloques[clave]) > 3 else {}))
        raise ErrorDocumentacion(f"Tipo de marca desconocido: <<{tipo}:{clave}>>")

    return TOKEN.sub(sustituir, texto)


# ----------------------------------------------------------------------------- formato
def f(x, d=3):
    """Número con d decimales (punto decimal, como en los reportes del proyecto)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/d"
    return f"{x:.{d}f}"


def pct(x, d=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/d"
    return f"{100 * x:.{d}f} %"


def miles(x):
    return f"{int(round(x)):,}".replace(",", " ")


def cient(x, d=2):
    """Notación científica corta para p-valores muy pequeños."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/d"
    if x == 0:
        return "< 1e-300"
    return f"{x:.{d}e}" if abs(x) < 1e-3 else f"{x:.4f}"


def esc_celda(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def tabla(cabeceras, filas, alineacion=None):
    """Tabla Markdown (pipe table). `alineacion`: cadena con 'l', 'r' o 'c' por columna."""
    alineacion = alineacion or "l" * len(cabeceras)
    marca = {"l": ":---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(esc_celda(c) for c in cabeceras) + " |",
           "|" + "|".join(marca[a] for a in alineacion) + "|"]
    for fila in filas:
        out.append("| " + " | ".join(esc_celda(c) for c in fila) + " |")
    return "\n".join(out)


def tabla_df(df, columnas=None, nombres=None, formatos=None, alineacion=None):
    """Convierte un DataFrame en tabla Markdown aplicando un formato por columna (función o cadena de formato)."""
    columnas = columnas or list(df.columns)
    nombres = nombres or columnas
    formatos = formatos or {}
    filas = []
    for _, r in df.iterrows():
        fila = []
        for c in columnas:
            v = r[c]
            fm = formatos.get(c)
            if fm is None:
                fila.append(f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v))
            elif callable(fm):
                fila.append(fm(v))
            else:
                fila.append(fm.format(v))
        filas.append(fila)
    if alineacion is None:
        alineacion = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in columnas)
    return tabla(nombres, filas, alineacion)


def figura(nombre, pie, ancho="90%"):
    """Imagen Markdown con pie de figura. Las rutas son relativas a docs/ (donde viven los documentos)."""
    return f"![{pie}](../reportes/figuras/{nombre}){{width={ancho}}}"


def codigo_inline(s):
    s = s.strip()
    return f"``{s}``" if "`" in s else f"`{s}`"
