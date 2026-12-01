"""Script para clonar una voz usando Coqui TTS (XTTS-v2)."""

import argparse
from pathlib import Path
import soundfile as sf
import torch
from TTS.api import TTS


def validar_referencia(ref_path: Path) -> None:
    """Advierte si el audio de referencia tiene baja frecuencia o duración subóptima."""
    try:
        info = sf.info(str(ref_path))
        if info.samplerate < 16000:
            print(
                f"AVISO: Frecuencia de muestreo de {info.samplerate} Hz. "
                "Se recomienda al menos 22050 Hz o 24000 Hz."
            )
        if info.duration < 4.0:
            print(
                f"AVISO: Duración de {info.duration:.1f}s. "
                "Rango recomendado: de 6 a 15 segundos."
            )
        elif info.duration > 30.0:
            print(
                f"AVISO: Duración de {info.duration:.1f}s. "
                "Rango recomendado: de 6 a 15 segundos."
            )
    except Exception:
        pass


def seleccionar_dispositivo() -> str:
    """Selecciona GPU (CUDA) si está disponible; de lo contrario usa CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def clonar_voz(
    texto: str, ref_path: Path, idioma: str, salida: str, dispositivo: str
) -> None:
    """Carga el modelo XTTS-v2 y sintetiza el texto con el timbre de referencia."""
    # La primera vez descargará el modelo XTTS-v2 (~1.8 GB) y pedirá aceptar la licencia CPML
    # (o define COQUI_TOS_AGREED=1 en tu entorno para uso no comercial).
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dispositivo)
    tts.tts_to_file(
        text=texto,
        speaker_wav=str(ref_path),
        language=idioma,
        file_path=salida,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clona una voz a partir de un audio de referencia"
    )
    parser.add_argument(
        "--texto",
        "-t",
        required=True,
        help="Texto que deseas generar con la voz clonada.",
    )
    parser.add_argument(
        "--referencia",
        "-r",
        required=True,
        help="Ruta al archivo de audio de referencia (WAV/MP3 limpio de 6 a 15 segundos).",
    )
    parser.add_argument(
        "--idioma",
        "-l",
        default="es",
        help="Código de idioma (ej. es, en, fr, de, it, pt). Por defecto: es",
    )
    parser.add_argument(
        "--salida",
        "-o",
        default="salida_clonada.wav",
        help="Ruta del archivo WAV de salida. Por defecto: salida_clonada.wav",
    )
    args = parser.parse_args()

    ref_path = Path(args.referencia)
    if not ref_path.is_file():
        raise FileNotFoundError(f"No se encontró el audio de referencia: {ref_path}")

    validar_referencia(ref_path)

    dispositivo = seleccionar_dispositivo()
    print(f"Usando dispositivo: {dispositivo}")

    clonar_voz(args.texto, ref_path, args.idioma, args.salida, dispositivo)
    print(f"Audio generado correctamente en: {args.salida}")


if __name__ == "__main__":
    main()
