"""Script de ejemplo para texto a voz básico en español (sin clonación)."""

import argparse
import torch
from TTS.api import TTS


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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Usando dispositivo: {device}")

    tts = TTS("tts_models/es/css10/vits").to(device)
    tts.tts_to_file(text=args.texto, file_path=args.salida)
    print(f"Audio generado correctamente en: {args.salida}")


if __name__ == "__main__":
    main()
