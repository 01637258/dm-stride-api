import os
import uuid
import cv2
import numpy as np
import tensorflow as tf

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware


# =========================
# CONFIGURACIÓN GENERAL
# =========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "unet_pie_diabetico_v2_final.keras"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "backend", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 256
NUM_CLASSES = 4

# Colores BGR para OpenCV
COLOR_FONDO = [0, 0, 0]
COLOR_ULCERA = [255, 0, 255]   # morado
COLOR_ROJEZ = [0, 255, 255]    # amarillo
COLOR_CALLO = [255, 0, 0]      # azul


# =========================
# CREAR APP FASTAPI
# =========================

app = FastAPI(
    title="DM-Stride API",
    description="API para segmentación preliminar de zonas de riesgo en imágenes de pie diabético.",
    version="1.0.0"
)

# Permite conexión desde Flutter, web u otros clientes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# CARGA DEL MODELO
# =========================

print("Cargando modelo de IA...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"No se encontró el modelo en: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Modelo cargado correctamente.")


# =========================
# FUNCIONES AUXILIARES
# =========================

def clases_a_color(mask):
    """
    Convierte una máscara con clases 0, 1, 2, 3
    a una imagen de color.
    """

    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    color_mask[mask == 0] = COLOR_FONDO
    color_mask[mask == 1] = COLOR_ULCERA
    color_mask[mask == 2] = COLOR_ROJEZ
    color_mask[mask == 3] = COLOR_CALLO

    return color_mask


def calcular_porcentajes(pred_mask):
    """
    Calcula el porcentaje aproximado de pixeles detectados por clase.
    """

    total_pixels = pred_mask.size

    ulcer_pixels = np.sum(pred_mask == 1)
    redness_pixels = np.sum(pred_mask == 2)
    callus_pixels = np.sum(pred_mask == 3)

    return {
        "ulcera": round((ulcer_pixels / total_pixels) * 100, 2),
        "rojez": round((redness_pixels / total_pixels) * 100, 2),
        "callo_rugosidad": round((callus_pixels / total_pixels) * 100, 2)
    }


def clasificar_riesgo(porcentajes):
    """
    Regla preliminar para clasificar riesgo.
    No representa diagnóstico médico.
    """

    ulcera = porcentajes["ulcera"]
    rojez = porcentajes["rojez"]
    callo = porcentajes["callo_rugosidad"]

    if ulcera > 1.0:
        return "Alto"
    elif rojez > 3.0 or callo > 3.0:
        return "Medio"
    elif ulcera > 0 or rojez > 0 or callo > 0:
        return "Bajo"
    else:
        return "Sin hallazgos visibles"


def procesar_imagen(image_bytes):
    """
    Recibe una imagen en bytes, la procesa con el modelo
    y genera una máscara predictiva y un overlay.
    """

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise ValueError("No se pudo leer la imagen enviada.")

    original_h, original_w = img_bgr.shape[:2]

    # Preparar imagen para el modelo
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_input = img_resized.astype(np.float32) / 255.0
    img_input = np.expand_dims(img_input, axis=0)

    # Predicción
    pred = model.predict(img_input, verbose=0)[0]
    pred_mask = np.argmax(pred, axis=-1).astype(np.uint8)

    # Calcular porcentajes y riesgo preliminar
    porcentajes = calcular_porcentajes(pred_mask)
    riesgo = clasificar_riesgo(porcentajes)

    # Convertir máscara a color
    pred_color = clases_a_color(pred_mask)

    # Redimensionar máscara al tamaño original
    pred_color_original = cv2.resize(
        pred_color,
        (original_w, original_h),
        interpolation=cv2.INTER_NEAREST
    )

    # Crear overlay
    overlay = img_bgr.copy()
    non_background = np.any(pred_color_original != COLOR_FONDO, axis=-1)
    overlay[non_background] = pred_color_original[non_background]

    blended = cv2.addWeighted(img_bgr, 0.70, overlay, 0.30, 0)

    # Guardar resultados
    file_id = str(uuid.uuid4())

    mask_filename = f"{file_id}_mask.png"
    overlay_filename = f"{file_id}_overlay.png"

    mask_path = os.path.join(OUTPUT_DIR, mask_filename)
    overlay_path = os.path.join(OUTPUT_DIR, overlay_filename)

    cv2.imwrite(mask_path, pred_color_original)
    cv2.imwrite(overlay_path, blended)

    return {
        "file_id": file_id,
        "mask_filename": mask_filename,
        "overlay_filename": overlay_filename,
        "porcentajes": porcentajes,
        "riesgo_preliminar": riesgo
    }


# =========================
# ENDPOINTS
# =========================

@app.get("/")
def home():
    return {
        "status": "ok",
        "message": "API DM-Stride funcionando correctamente"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": True
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        resultado = procesar_imagen(image_bytes)

        return JSONResponse(
            content={
                "status": "success",
                "message": "Imagen procesada correctamente",
                "resultado": resultado,
                "nota": "Resultado preliminar. No representa diagnóstico médico."
            }
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": str(e)
            }
        )


@app.get("/outputs/{filename}")
def get_output(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)

    if not os.path.exists(file_path):
        return JSONResponse(
            status_code=404,
            content={
                "status": "error",
                "message": "Archivo no encontrado"
            }
        )

    return FileResponse(file_path)