"""Capa BRONCE: copia cruda e inmutable de los datos del repositorio oficial IBM/AMLSim.

Fuente  : https://github.com/IBM/AMLSim  (carpeta sample/: salidas publicadas del simulador)
Salida  : data/bronce/<escenario>/nodes.csv y transactions.csv   (sin modificar un solo byte)
          data/bronce/_manifiesto_bronce.json                    (linaje: origen, SHA-256, bytes, filas, fecha)

Cómo localiza los archivos:
  No depende de una ruta fija dentro del repositorio. Busca, por NOMBRE DE ESCENARIO, una carpeta (o un .zip
  anidado) que contenga nodes.csv y transactions.csv. Así funciona aunque IBM reorganice sample/.

Modos de uso:
  python src/bronce_ingesta.py                       # descarga el ZIP del repo (rama master) desde GitHub
  python src/bronce_ingesta.py --origen RUTA         # RUTA = carpeta del repo clonado, carpeta con los
                                                     #   escenarios, o un .zip descargado a mano
  python src/bronce_ingesta.py --forzar              # sobrescribe Bronce si el contenido cambió

Bronce nunca se edita: si un archivo ya existe con el mismo SHA-256 se omite; si existe y es distinto, se
detiene (hay que decidir conscientemente con --forzar).
"""
import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from config import ESCENARIOS, RUTA_BRONCE

URL_ZIP_REPO = "https://github.com/IBM/AMLSim/archive/refs/heads/master.zip"
ARCHIVOS = ("nodes.csv", "transactions.csv")


def sha256_bytes(contenido: bytes) -> str:
    return hashlib.sha256(contenido).hexdigest()


def contar_filas(contenido: bytes) -> int:
    """Filas de datos = líneas no vacías menos el encabezado (los CSV de AMLSim no tienen saltos dentro de campos)."""
    return max(sum(1 for linea in contenido.splitlines() if linea.strip()) - 1, 0)


def _partes(ruta: str):
    return [p for p in ruta.replace("\\", "/").split("/") if p]


EXT_TAR = (".tgz", ".tar.gz", ".tar")


def _es_tar(nombre: str) -> bool:
    return nombre.lower().endswith(EXT_TAR)


def _buscar_en_tar(datos: bytes, origen: str):
    """Dentro de un .tgz/.tar.gz del escenario: nodes.csv y transactions.csv a cualquier profundidad."""
    hallados = {}
    with tarfile.open(fileobj=io.BytesIO(datos), mode="r:*") as tf:
        miembros = [m for m in tf.getmembers() if m.isfile()]
        for arch in ARCHIVOS:
            c = [m for m in miembros if _partes(m.name)[-1] == arch]
            if c:
                m = sorted(c, key=lambda x: len(x.name))[0]
                hallados[arch] = (f"{origen}::{m.name}", tf.extractfile(m).read())
    return hallados if len(hallados) == len(ARCHIVOS) else None


# ----------------------------------------------------------------------------- búsqueda
def buscar_en_zip(zf: zipfile.ZipFile, escenario: str, profundidad: int = 0):
    """Devuelve {archivo: (origen, bytes)} si encuentra ambos archivos del escenario; si no, None."""
    nombres = [n for n in zf.namelist() if not n.endswith("/")]
    # Caso 1: una carpeta con el nombre del escenario que contiene los dos CSV
    hallados = {}
    for arch in ARCHIVOS:
        candidatos = [n for n in nombres if _partes(n)[-1] == arch and escenario in _partes(n)[:-1]]
        if candidatos:
            n = sorted(candidatos, key=len)[0]
            hallados[arch] = (f"{zf.filename or 'zip'}::{n}", zf.read(n))
    if len(hallados) == len(ARCHIVOS):
        return hallados
    # Caso 2: un .zip anidado cuyo nombre contiene el escenario (o, ya dentro de él, los CSV sueltos)
    if profundidad < 3:
        for n in nombres:
            if _es_tar(n) and escenario in _partes(n)[-1]:          # .tgz anidado (formato real de AMLSim/sample)
                r = _buscar_en_tar(zf.read(n), f"{zf.filename or 'zip'}::{n}")
                if r:
                    return r
            if n.lower().endswith(".zip") and escenario in _partes(n)[-1]:
                with zipfile.ZipFile(io.BytesIO(zf.read(n))) as interno:
                    r = _buscar_archivos_planos(interno, f"{zf.filename or 'zip'}::{n}") or \
                        buscar_en_zip(interno, escenario, profundidad + 1)
                    if r:
                        return r
    return None


def _buscar_archivos_planos(zf: zipfile.ZipFile, origen: str):
    """Dentro de un zip que ya es del escenario: nodes.csv y transactions.csv a cualquier profundidad."""
    nombres = [n for n in zf.namelist() if not n.endswith("/")]
    hallados = {}
    for arch in ARCHIVOS:
        c = [n for n in nombres if _partes(n)[-1] == arch]
        if c:
            hallados[arch] = (f"{origen}::{sorted(c, key=len)[0]}", zf.read(sorted(c, key=len)[0]))
    return hallados if len(hallados) == len(ARCHIVOS) else None


def buscar_en_directorio(raiz: Path, escenario: str):
    hallados = {}
    for arch in ARCHIVOS:
        candidatos = [p for p in raiz.rglob(arch) if escenario in p.parent.parts[len(raiz.parts):] or escenario == p.parent.name]
        if candidatos:
            p = sorted(candidatos, key=lambda x: len(str(x)))[0]
            hallados[arch] = (str(p), p.read_bytes())
    if len(hallados) == len(ARCHIVOS):
        return hallados
    for t in sorted(p for p in raiz.rglob("*") if p.is_file() and _es_tar(p.name)):   # .tgz en el directorio
        if escenario in t.name or t.parent.name == escenario:
            r = _buscar_en_tar(t.read_bytes(), str(t))
            if r:
                return r
    for z in sorted(raiz.rglob("*.zip")):                          # zips (anidados) en el directorio
        if escenario in z.name or z.parent.name == escenario:
            with zipfile.ZipFile(z) as zf:
                r = _buscar_archivos_planos(zf, str(z)) or buscar_en_zip(zf, escenario)
                if r:
                    return r
    return None


def localizar(fuente, escenario: str):
    if isinstance(fuente, zipfile.ZipFile):
        return buscar_en_zip(fuente, escenario)
    return buscar_en_directorio(fuente, escenario)


def descargar_zip_repo(url: str) -> zipfile.ZipFile:
    print(f"Descargando {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "amlsim-bronce/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        contenido = r.read()
    print(f"  {len(contenido) / 1e6:.1f} MB descargados")
    zf = zipfile.ZipFile(io.BytesIO(contenido))
    zf.filename = url
    return zf


# ----------------------------------------------------------------------------- escritura inmutable
def escribir_inmutable(destino: Path, contenido: bytes, forzar: bool) -> str:
    if destino.exists():
        if sha256_bytes(destino.read_bytes()) == sha256_bytes(contenido):
            return "sin_cambios"
        if not forzar:
            sys.exit(f"ERROR: {destino} ya existe y su contenido es distinto. Bronce es inmutable; "
                     f"use --forzar solo si es una decisión consciente (se perderá el linaje anterior).")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(contenido)
    return "escrito"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", help="carpeta o .zip local (por defecto: se descarga de GitHub)")
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--escenarios", nargs="*", default=ESCENARIOS)
    args = ap.parse_args()

    if args.origen:
        ruta = Path(args.origen)
        fuente = zipfile.ZipFile(ruta) if ruta.suffix.lower() == ".zip" else ruta
        if isinstance(fuente, zipfile.ZipFile):
            fuente.filename = str(ruta)
        origen_txt = str(ruta)
    else:
        try:
            fuente = descargar_zip_repo(URL_ZIP_REPO)
        except Exception as e:                                    # sin internet, proxy, etc.
            sys.exit(f"No se pudo descargar ({e}).\nDescargue el repositorio manualmente (GitHub > Code > Download ZIP) "
                     f"y ejecute:  python src/bronce_ingesta.py --origen ruta/AMLSim-master.zip")
        origen_txt = URL_ZIP_REPO

    sintetico = isinstance(fuente, Path) and (fuente / "SINTETICO.txt").exists()      # carpeta creada por tests/datos_sinteticos.py
    manifiesto = {"fuente": "https://github.com/IBM/AMLSim", "origen_usado": origen_txt, "sintetico": bool(sintetico),
                  "fecha_ingesta_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "escenarios": {}}
    faltantes = []
    for esc in args.escenarios:
        hallado = localizar(fuente, esc)
        if not hallado:
            faltantes.append(esc)
            continue
        info = {}
        for arch, (origen, contenido) in hallado.items():
            estado = escribir_inmutable(RUTA_BRONCE / esc / arch, contenido, args.forzar)
            info[arch] = {"origen": origen, "bytes": len(contenido), "sha256": sha256_bytes(contenido),
                          "filas": contar_filas(contenido), "estado": estado}
            print(f"  {esc}/{arch}: {info[arch]['filas']:,} filas, sha256={info[arch]['sha256'][:12]}... ({estado})")
        manifiesto["escenarios"][esc] = info

    if faltantes:
        print(f"\nNo se encontraron los escenarios: {faltantes}", file=sys.stderr)
        print("Revise la carpeta sample/ del repositorio: los nombres de escenario deben aparecer en la ruta de la "
              "carpeta o del .zip. Puede cambiar los nombres en config.ESCENARIOS.", file=sys.stderr)
    RUTA_BRONCE.mkdir(parents=True, exist_ok=True)
    with open(RUTA_BRONCE / "_manifiesto_bronce.json", "w", encoding="utf-8") as f:
        json.dump(manifiesto, f, indent=2, ensure_ascii=False)
    if faltantes:
        sys.exit(1)
    print(f"\nBronce OK: manifiesto en {RUTA_BRONCE / '_manifiesto_bronce.json'}")


if __name__ == "__main__":
    main()
