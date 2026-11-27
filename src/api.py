"""API REST del motor de riesgo (FastAPI). Capa delgada: toda la lógica vive en motor_riesgo.py.

    API_KEY=<clave> uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000

Endpoints:
    GET  /salud     estado del servicio (para el balanceador / Kubernetes)
    GET  /modelo    versión, umbral y métricas del modelo cargado (no expone pesos)
    POST /puntuar   cuentas + transacciones -> puntaje, nivel y razones por cuenta   (requiere X-API-Key)

Seguridad: clave en la cabecera X-API-Key (variable de entorno API_KEY; sin ella el servicio no arranca),
límite de tamaño por solicitud y registro SOLO de conteos (nunca de cuentas ni montos).
Pensado para ir detrás del API gateway / TLS de la entidad.
"""
import hmac
import logging
import os
from typing import List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from motor_riesgo import MotorRiesgo

MAX_CUENTAS = int(os.getenv("MAX_CUENTAS", "50000"))
MAX_TRANSACCIONES = int(os.getenv("MAX_TRANSACCIONES", "1000000"))
API_KEY = os.getenv("API_KEY")
if not API_KEY:
    raise RuntimeError("Defina la variable de entorno API_KEY antes de iniciar el servicio.")

log = logging.getLogger("motor_riesgo")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
motor = MotorRiesgo()                                # falla al arrancar si el modelo fue alterado
app = FastAPI(title="Puntaje de riesgo SARLAFT (AMLSim)", version=motor.version)


class Cuenta(BaseModel):
    cuenta_id: int
    saldo_inicial: float


class Transaccion(BaseModel):
    cuenta_origen: int
    cuenta_destino: int
    monto: float
    fecha: Optional[str] = Field(None, description="AAAA-MM-DD (o use 'paso')")
    paso: Optional[int] = Field(None, description="día de la ventana, desde 1 (o use 'fecha')")


class Solicitud(BaseModel):
    cuentas: List[Cuenta]
    transacciones: List[Transaccion]
    inicio_ventana: Optional[str] = Field(None, description="AAAA-MM-DD; por defecto la fecha mínima")


def autorizar(x_api_key: str = Header(default="")):
    if not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Clave inválida")


@app.get("/salud")
def salud():
    return {"estado": "ok", "version_modelo": motor.version}


@app.get("/modelo", dependencies=[Depends(autorizar)])
def modelo():
    m = motor.meta
    return {k: m[k] for k in ("version", "entrenado_utc", "backend", "umbral_alto", "umbral_medio",
                              "ventana_dias_entrenamiento", "metricas_prueba")}


@app.post("/puntuar", dependencies=[Depends(autorizar)])
def puntuar(s: Solicitud):
    if len(s.cuentas) > MAX_CUENTAS or len(s.transacciones) > MAX_TRANSACCIONES:
        raise HTTPException(status_code=413, detail="Solicitud demasiado grande; use el proceso por lote.")
    if not s.cuentas:
        raise HTTPException(status_code=422, detail="Se requiere al menos una cuenta.")
    cuentas = pd.DataFrame([c.model_dump() for c in s.cuentas])
    tx = pd.DataFrame([t.model_dump() for t in s.transacciones],
                      columns=["cuenta_origen", "cuenta_destino", "monto", "fecha", "paso"])
    tx = tx.drop(columns=[c for c in ("fecha", "paso") if tx[c].isna().all()])
    if "fecha" not in tx.columns and "paso" not in tx.columns:
        raise HTTPException(status_code=422, detail="Cada transacción requiere 'fecha' o 'paso'.")
    try:
        alertas, informe = motor.puntuar(cuentas, tx, s.inicio_ventana)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    log.info("puntuar: %s cuentas, %s transacciones, deriva=%s", informe["cuentas_puntuadas"],
             informe["transacciones_recibidas"], informe["deriva"]["estado"])
    return {"informe": informe, "alertas": alertas.fillna("").to_dict(orient="records")}
