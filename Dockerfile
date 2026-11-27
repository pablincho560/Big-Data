FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements-servicio.txt .
RUN pip install --no-cache-dir -r requirements-servicio.txt
# Solo el código de servicio y los artefactos del modelo (no los datos ni los reportes)
COPY src/ ./src/
COPY modelos/ ./modelos/
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/salud')" || exit 1
# API_KEY se inyecta al ejecutar:  docker run -e API_KEY=... -p 8000:8000 amlsim-riesgo
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
