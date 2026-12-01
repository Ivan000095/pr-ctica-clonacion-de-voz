"""Script para síntesis de texto a voz en español usando Coqui TTS (VITS)."""

import argparse
import torch
from TTS.api import TTS


def seleccionar_dispositivo() -> str:
    """Selecciona GPU (CUDA) si está disponible; de lo contrario usa CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def sintetizar_voz(texto: str, salida: str, dispositivo: str) -> None:
    """Carga el modelo VITS en español y genera el archivo WAV de salida."""
    tts = TTS("tts_models/es/css10/vits").to(dispositivo)
    tts.tts_to_file(text=texto, file_path=salida)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convierte texto a voz en español usando Coqui TTS."
    )
    parser.add_argument(
        "--texto",
        "-t",
        default="Hola, esta es una prueba de Coqui TTS funcionando en tu equipo.",
        help="Texto a convertir en audio.",
    )
    parser.add_argument(
        "--salida",
        "-o",
        default="salida_basica.wav",
        help="Archivo WAV de salida. Por defecto: salida_basica.wav",
    )
    args = parser.parse_args()

    dispositivo = seleccionar_dispositivo()
    print(f"Usando dispositivo: {dispositivo}")

    sintetizar_voz(args.texto, args.salida, dispositivo)
    print(f"Audio generado correctamente en: {args.salida}")


if __name__ == "__main__":
    main()
