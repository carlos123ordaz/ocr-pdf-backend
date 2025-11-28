from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import google.generativeai as genai
from google.generativeai import GenerativeModel
import time
import os
import pdfplumber
import tempfile
import json
import uvicorn
from datetime import datetime

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY", "AIzaSyBbxqBY2cV5maX-KNS2ahp9R7jpHwa2SR0")
genai.configure(api_key=GEMINI_API_KEY)
model = GenerativeModel("gemini-2.5-flash-lite")

PROMPT_EXTRACCION = """
Extrae la siguiente información del texto de factura adjunto y respóndela en formato JSON con exactamente estas claves:

{
  "ruc": "RUC o número de identificación del emisor",
  "razon_social": "Razón social o nombre del proveedor/emisor",
  "fecha": "Fecha del documento en formato YYYY-MM-DD o DD/MM/YYYY",
  "numero_factura": "Número de factura o comprobante",
  "monto_total": 0.00,
  "moneda": "Código de moneda (PEN, USD, EUR, etc)",
  "receptor": "Nombre del cliente/receptor (si está disponible)",
  "items": [
    {
      "descripcion": "Descripción del producto/servicio",
      "cantidad": 0,
      "precio_unitario": 0.00,
      "total": 0.00
    }
  ]
}

REGLAS IMPORTANTES:
1. Usa EXACTAMENTE los nombres de campos mostrados arriba (en minúsculas con guiones bajos)
2. Si un dato no existe, usa null
3. Los números deben ser números, no strings (ejemplo: 1500.50, no "1500.50")
4. Responde ÚNICAMENTE con el JSON, sin texto adicional, sin markdown, sin backticks
5. No cambies los nombres de los campos bajo ninguna circunstancia
"""
app = FastAPI(
    title="API de Extracción de Facturas",
    description="API para extraer información de facturas PDF usando Gemini AI",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FacturaExtraccion(BaseModel):
    ruc: Optional[str] = None
    razon_social: Optional[str] = None
    fecha: Optional[str] = None
    numero_factura: Optional[str] = None
    monto_total: Optional[float] = None
    moneda: Optional[str] = None
    items: Optional[List[dict]] = None


class ResultadoProcesamiento(BaseModel):
    archivo: str
    tiempo_procesamiento: float
    tipo_procesamiento: str
    datos_extraidos: dict
    texto_raw: Optional[str] = None
    error: Optional[str] = None


class EstadisticasProcesamiento(BaseModel):
    tiempo_total: float
    archivos_procesados: int
    archivos_con_texto: int
    archivos_escaneados: int
    promedio_por_archivo: float
    resultados: List[ResultadoProcesamiento]


def extraer_texto_pdf(ruta_pdf: str) -> str:
    texto = ""
    try:
        with pdfplumber.open(ruta_pdf) as pdf:
            for pagina in pdf.pages:
                texto += pagina.extract_text() + "\n"
                tablas = pagina.extract_tables()
                if tablas:
                    for tabla in tablas:
                        texto += "\n[TABLA DETECTADA]\n"
                        for fila in tabla:
                            texto += " | ".join([str(celda)
                                                if celda else "" for celda in fila]) + "\n"
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error al leer PDF: {str(e)}")
    return texto


def tiene_texto_suficiente(texto: str, min_palabras: int = 10) -> bool:
    if not texto or texto.strip() == "":
        return False
    palabras = texto.split()
    return len(palabras) >= min_palabras


def limpiar_respuesta_json(texto: str) -> dict:
    texto = texto.strip()
    if texto.startswith("```json"):
        texto = texto[7:]
    elif texto.startswith("```"):
        texto = texto[3:]
    if texto.endswith("```"):
        texto = texto[:-3]

    texto = texto.strip()

    try:
        return json.loads(texto)
    except json.JSONDecodeError as e:
        inicio = texto.find("{")
        fin = texto.rfind("}") + 1
        if inicio != -1 and fin > inicio:
            try:
                return json.loads(texto[inicio:fin])
            except:
                pass
        raise ValueError(
            f"No se pudo parsear la respuesta como JSON: {str(e)}")


async def procesar_archivo_pdf(
    archivo: UploadFile,
    incluir_texto_raw: bool = False
) -> ResultadoProcesamiento:
    inicio = time.time()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        contenido = await archivo.read()
        temp_file.write(contenido)
        temp_path = temp_file.name

    try:
        texto_pdf = extraer_texto_pdf(temp_path)
        if tiene_texto_suficiente(texto_pdf):
            tipo_procesamiento = "texto_extraible"
            prompt_completo = f"{PROMPT_EXTRACCION}\n\nTexto de la factura:\n{texto_pdf}"
            response = model.generate_content(prompt_completo)
        else:
            tipo_procesamiento = "escaneado"
            pdf_file = genai.upload_file(temp_path)
            response = model.generate_content([PROMPT_EXTRACCION, pdf_file])

        fin = time.time()
        tiempo_procesamiento = fin - inicio

        try:
            datos_extraidos = limpiar_respuesta_json(response.text)
        except ValueError as e:
            datos_extraidos = {
                "error": f"Error al parsear respuesta: {str(e)}",
                "respuesta_raw": response.text
            }

        resultado = ResultadoProcesamiento(
            archivo=archivo.filename,
            tiempo_procesamiento=tiempo_procesamiento,
            tipo_procesamiento=tipo_procesamiento,
            datos_extraidos=datos_extraidos,
            texto_raw=texto_pdf if incluir_texto_raw else None
        )

    except Exception as e:
        fin = time.time()
        resultado = ResultadoProcesamiento(
            archivo=archivo.filename,
            tiempo_procesamiento=fin - inicio,
            tipo_procesamiento="error",
            datos_extraidos={},
            error=str(e)
        )

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return resultado


@app.get("/")
async def root():
    return {
        "mensaje": "API de Extracción de Facturas con Gemini AI",
        "version": "1.0.0",
        "endpoints": {
            "POST /procesar": "Procesar un archivo PDF individual",
            "POST /procesar-batch": "Procesar múltiples archivos PDF",
            "GET /health": "Verificar estado de la API"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "gemini_configured": GEMINI_API_KEY is not None
    }


@app.post("/procesar", response_model=ResultadoProcesamiento)
async def procesar_factura(
    archivo: UploadFile = File(...),
    incluir_texto_raw: bool = False
):
    if not archivo.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=400, detail="Solo se permiten archivos PDF")

    resultado = await procesar_archivo_pdf(archivo, incluir_texto_raw)
    return resultado


@app.post("/procesar-batch", response_model=EstadisticasProcesamiento)
async def procesar_facturas_batch(
    archivos: List[UploadFile] = File(...),
    incluir_texto_raw: bool = False,
    max_archivos: int = 50
):
    if len(archivos) > max_archivos:
        raise HTTPException(
            status_code=400,
            detail=f"Máximo {max_archivos} archivos permitidos por solicitud"
        )

    for archivo in archivos:
        if not archivo.filename.endswith('.pdf'):
            raise HTTPException(
                status_code=400,
                detail=f"Archivo {archivo.filename} no es PDF"
            )

    inicio_total = time.time()
    resultados = []
    archivos_con_texto = 0
    archivos_escaneados = 0
    for archivo in archivos:
        resultado = await procesar_archivo_pdf(archivo, incluir_texto_raw)
        resultados.append(resultado)

        if resultado.tipo_procesamiento == "texto_extraible":
            archivos_con_texto += 1
        elif resultado.tipo_procesamiento == "escaneado":
            archivos_escaneados += 1

    fin_total = time.time()
    tiempo_total = fin_total - inicio_total

    estadisticas = EstadisticasProcesamiento(
        tiempo_total=tiempo_total,
        archivos_procesados=len(archivos),
        archivos_con_texto=archivos_con_texto,
        archivos_escaneados=archivos_escaneados,
        promedio_por_archivo=tiempo_total /
        len(archivos) if len(archivos) > 0 else 0,
        resultados=resultados
    )

    return estadisticas


@app.post("/procesar-carpeta")
async def procesar_carpeta_local(
    ruta_carpeta: str,
    limite_archivos: int = 10,
    incluir_texto_raw: bool = False
):
    if not os.path.exists(ruta_carpeta):
        raise HTTPException(status_code=404, detail="Carpeta no encontrada")

    archivos = [
        os.path.join(ruta_carpeta, f)
        for f in os.listdir(ruta_carpeta)
        if f.endswith('.pdf')
    ][:limite_archivos]

    if not archivos:
        raise HTTPException(
            status_code=404, detail="No se encontraron archivos PDF en la carpeta")

    inicio_total = time.time()
    resultados = []
    archivos_con_texto = 0
    archivos_escaneados = 0

    for archivo_path in archivos:
        inicio = time.time()
        try:
            texto_pdf = extraer_texto_pdf(archivo_path)
            if tiene_texto_suficiente(texto_pdf):
                tipo_procesamiento = "texto_extraible"
                archivos_con_texto += 1
                prompt_completo = f"{PROMPT_EXTRACCION}\n\nTexto de la factura:\n{texto_pdf}"
                response = model.generate_content(prompt_completo)
            else:
                tipo_procesamiento = "escaneado"
                archivos_escaneados += 1
                pdf_file = genai.upload_file(archivo_path)
                response = model.generate_content(
                    [PROMPT_EXTRACCION, pdf_file])

            fin = time.time()
            try:
                datos_extraidos = limpiar_respuesta_json(response.text)
            except ValueError as e:
                datos_extraidos = {
                    "error": f"Error al parsear respuesta: {str(e)}",
                    "respuesta_raw": response.text
                }

            resultado = ResultadoProcesamiento(
                archivo=os.path.basename(archivo_path),
                tiempo_procesamiento=fin - inicio,
                tipo_procesamiento=tipo_procesamiento,
                datos_extraidos=datos_extraidos,
                texto_raw=texto_pdf if incluir_texto_raw else None
            )

        except Exception as e:
            fin = time.time()
            resultado = ResultadoProcesamiento(
                archivo=os.path.basename(archivo_path),
                tiempo_procesamiento=fin - inicio,
                tipo_procesamiento="error",
                datos_extraidos={},
                error=str(e)
            )

        resultados.append(resultado)

    fin_total = time.time()
    tiempo_total = fin_total - inicio_total

    return EstadisticasProcesamiento(
        tiempo_total=tiempo_total,
        archivos_procesados=len(archivos),
        archivos_con_texto=archivos_con_texto,
        archivos_escaneados=archivos_escaneados,
        promedio_por_archivo=tiempo_total /
        len(archivos) if len(archivos) > 0 else 0,
        resultados=resultados
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
