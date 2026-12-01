"""Aplicación web para Coqui TTS con dos modalidades: Solo TTS y TTS + Clonación de voz."""

from __future__ import annotations

import gc
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from TTS.api import TTS

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR = BASE_DIR / "uploads"

OUTPUTS_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

TTS_MODELS = {
    "es_css10": {
        "id": "tts_models/es/css10/vits",
        "label": "Español - CSS10 VITS (rápido)",
    },
    "es_mai": {
        "id": "tts_models/es/mai/tacotron2-DDC",
        "label": "Español - MAI Tacotron2",
    },
}

CLONE_MODEL_ID = "tts_models/multilingual/multi-dataset/xtts_v2"

SUPPORTED_LANGUAGES = [
    ("es", "Español"),
    ("en", "Inglés"),
    ("fr", "Francés"),
    ("de", "Alemán"),
    ("it", "Italiano"),
    ("pt", "Portugués"),
    ("pl", "Polaco"),
    ("tr", "Turco"),
    ("ru", "Ruso"),
    ("nl", "Neerlandés"),
    ("cs", "Checo"),
    ("ar", "Árabe"),
    ("zh-cn", "Chino"),
    ("ja", "Japonés"),
    ("ko", "Coreano"),
]

_model_lock = threading.Lock()
_model_cache: dict[str, object] = {"name": None, "instance": None}


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_tts_model(model_name: str) -> TTS:
    """Carga el modelo solicitado liberando el anterior si es distinto (cuida VRAM)."""
    if _model_cache["name"] == model_name and _model_cache["instance"] is not None:
        return _model_cache["instance"]  # type: ignore[return-value]

    if _model_cache["instance"] is not None:
        _model_cache["instance"] = None
        _model_cache["name"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    device = get_device()
    instance = TTS(model_name).to(device)
    _model_cache["name"] = model_name
    _model_cache["instance"] = instance
    return instance


def prepare_reference_audio(raw_path: Path, work_id: str) -> tuple[Path, list[str]]:
    """Convierte el audio con ffmpeg si es necesario y devuelve advertencias de calidad."""
    warnings: list[str] = []
    target_path = raw_path
    native_sf_exts = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}

    if raw_path.suffix.lower() not in native_sf_exts:
        if not shutil.which("ffmpeg"):
            raise HTTPException(
                status_code=400,
                detail="Formato no soportado directamente y ffmpeg no está disponible para convertirlo.",
            )
        converted_path = UPLOADS_DIR / f"{work_id}_converted.wav"
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_path),
                "-ac",
                "1",
                "-ar",
                "24000",
                str(converted_path),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not converted_path.is_file():
            raise HTTPException(
                status_code=400,
                detail="No se pudo convertir el audio de referencia con ffmpeg.",
            )
        target_path = converted_path

    try:
        info = sf.info(str(target_path))
        if info.samplerate < 16000:
            warnings.append(
                f"Frecuencia de muestreo muy baja ({info.samplerate} Hz). Usa al menos 22050 Hz o 24000 Hz para buena calidad."
            )
        if info.duration < 4.0:
            warnings.append(
                f"Audio corto ({info.duration:.1f} s). Lo ideal es de 6 a 15 segundos."
            )
        elif info.duration > 30.0:
            warnings.append(
                f"Audio largo ({info.duration:.1f} s). Un fragmento limpio de 6 a 15 segundos suele sonar mejor."
            )
    except Exception:
        warnings.append("No se pudo leer la metadata del audio de referencia.")

    return target_path, warnings


app = FastAPI(title="Coqui TTS Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    device = get_device()
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else None
    return {
        "device": device,
        "gpu_name": gpu_name,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "loaded_model": _model_cache["name"],
        "tts_models": [
            {"key": key, "id": val["id"], "label": val["label"]}
            for key, val in TTS_MODELS.items()
        ],
        "languages": [
            {"code": code, "label": label} for code, label in SUPPORTED_LANGUAGES
        ],
    }


@app.post("/api/tts")
def generate_tts(
    texto: str = Form(...),
    modelo: str = Form("es_css10"),
) -> dict:
    clean_text = texto.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Escribe un texto para generar audio.")
    if modelo not in TTS_MODELS:
        raise HTTPException(status_code=400, detail="Modelo TTS no válido.")

    model_id = TTS_MODELS[modelo]["id"]
    out_filename = f"tts_{uuid.uuid4().hex[:10]}.wav"
    out_path = OUTPUTS_DIR / out_filename

    t0 = time.perf_counter()
    with _model_lock:
        tts = get_tts_model(model_id)
        tts.tts_to_file(text=clean_text, file_path=str(out_path))
    elapsed = time.perf_counter() - t0

    info = sf.info(str(out_path))
    return {
        "audio_url": f"/api/audio/{out_filename}",
        "filename": out_filename,
        "mode": "tts",
        "model": model_id,
        "duration_s": round(info.duration, 2),
        "generation_time_s": round(elapsed, 2),
        "warnings": [],
    }


@app.post("/api/clone")
async def generate_clone(
    texto: str = Form(...),
    idioma: str = Form("es"),
    referencia: UploadFile = File(...),
) -> dict:
    clean_text = texto.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Escribe un texto para generar audio.")

    valid_codes = {code for code, _ in SUPPORTED_LANGUAGES}
    if idioma not in valid_codes:
        raise HTTPException(status_code=400, detail="Idioma no soportado.")

    work_id = uuid.uuid4().hex[:10]
    suffix = Path(referencia.filename or "audio.wav").suffix.lower() or ".wav"
    raw_path = UPLOADS_DIR / f"{work_id}{suffix}"
    out_filename = f"clone_{work_id}.wav"
    out_path = OUTPUTS_DIR / out_filename
    converted_path: Path | None = None

    try:
        data = await referencia.read()
        if not data:
            raise HTTPException(status_code=400, detail="El archivo de referencia está vacío.")
        raw_path.write_bytes(data)

        ref_to_use, warnings = prepare_reference_audio(raw_path, work_id)
        if ref_to_use != raw_path:
            converted_path = ref_to_use

        t0 = time.perf_counter()
        with _model_lock:
            tts = get_tts_model(CLONE_MODEL_ID)
            tts.tts_to_file(
                text=clean_text,
                speaker_wav=str(ref_to_use),
                language=idioma,
                file_path=str(out_path),
            )
        elapsed = time.perf_counter() - t0

        info = sf.info(str(out_path))
        return {
            "audio_url": f"/api/audio/{out_filename}",
            "filename": out_filename,
            "mode": "clone",
            "model": CLONE_MODEL_ID,
            "duration_s": round(info.duration, 2),
            "generation_time_s": round(elapsed, 2),
            "warnings": warnings,
        }
    finally:
        raw_path.unlink(missing_ok=True)
        if converted_path is not None:
            converted_path.unlink(missing_ok=True)


@app.get("/api/audio/{filename}")
def get_audio(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido.")
    target = OUTPUTS_DIR / filename
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Audio no encontrado.")
    return FileResponse(target, media_type="audio/wav", filename=filename)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
