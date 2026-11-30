# Síntesis y Clonación de Voz

## Descripción de la aplicación

Aplicación de línea de comandos para la conversión de texto a voz y la clonación de voz mediante modelos de síntesis. El sistema procesa texto como entrada y genera un archivo de audio en formato WAV con el habla.

La aplicación opera en dos modalidades:

- **Síntesis de texto a voz:** conversión de texto en español a audio mediante el modelo VITS.
- **Clonación de voz:** generación de audio a partir de texto y una muestra de voz de referencia mediante el modelo XTTS-v2, con selección de idioma y validación de propiedades del audio de entrada.

---

## Herramientas, librerías y Frameworks empleados

| Herramienta / Librería / Framework | Versión | Uso |
| :--- | :--- | :--- |
| Python | 3.11.15 | Lenguaje de programación y entorno de ejecución de la aplicación. |
| coqui-tts | 0.28.0 | Framework de síntesis de voz para la carga y ejecución de los modelos VITS y XTTS-v2. |
| PyTorch (`torch`) | 2.6.0+cu124 | Framework de cálculo con tensores e inferencia en CPU o GPU con soporte CUDA. |
| `torchaudio` | 2.6.0+cu124 | Librería de procesamiento de señales de audio para PyTorch. |
| `soundfile` | 0.14.0 | Librería para la lectura de metadatos de audio, frecuencia de muestreo y duración. |
| `transformers` | 4.57.6 | Librería de arquitecturas y tokenizadores que utiliza el modelo XTTS-v2. |
| `librosa` | 0.11.0 | Librería de análisis y transformación de señales de audio. |
| `numpy` | 2.4.6 | Librería de cálculo con arreglos para la representación de ondas de sonido. |
| `scipy` | 1.17.1 | Librería de procesamiento de señales y operaciones de álgebra. |
| `huggingface-hub` | 0.36.2 | Cliente para la descarga y almacenamiento en caché de los pesos de los modelos. |
| `argparse` | Incluido en Python 3.11.15 | Módulo para la lectura de parámetros desde la línea de comandos. |
| `pathlib` | Incluido en Python 3.11.15 | Módulo para la verificación de rutas de entrada. |

---

## Proceso de conversión

El flujo de transformación desde la entrada hasta la generación del archivo WAV sigue estas etapas:

```mermaid
flowchart TD
    A["Entrada: texto y parámetros"] --> B{"Modalidad"}
    B -->|"Síntesis"| C["Selección de dispositivo (CPU o CUDA)"]
    B -->|"Clonación"| D["Verificación de existencia del audio de referencia"]
    D --> E["Validación de frecuencia de muestreo y duración"]
    E --> C
    C -->|"Síntesis"| F["Carga del modelo VITS"]
    C -->|"Clonación"| G["Carga del modelo XTTS-v2"]
    F --> H["Inferencia de texto a onda de audio"]
    G --> I["Extracción de timbre desde referencia e inferencia"]
    H --> J["Escritura de archivo WAV"]
    I --> J
```

### Etapas del proceso

1. **Lectura de parámetros:** el sistema recibe el texto, la ruta de salida y, en clonación, la ruta del audio de referencia y el código de idioma.
2. **Validación de referencia:** en clonación, el sistema comprueba la existencia del archivo y evalúa la frecuencia de muestreo (umbral de 16000 Hz) y la duración (rango entre 4 y 30 segundos).
3. **Selección de dispositivo:** el sistema detecta la disponibilidad de GPU mediante CUDA; en ausencia de GPU, ejecuta la inferencia en CPU.
4. **Carga del modelo e inferencia:** el framework instancia el modelo en el dispositivo y transforma la secuencia de texto en señal de audio. En clonación, el modelo condiciona la síntesis con las características de la voz de referencia.
5. **Generación de salida:** el sistema escribe la señal de audio en un archivo WAV en la ruta de destino.

### Funciones del proceso

#### Validación del audio de referencia

```python
def validar_referencia(ref_path):
    try:
        info = sf.info(str(ref_path))
        if info.samplerate < 16000:
            print(
                f"AVISO: Frecuencia de muestreo de {info.samplerate} Hz. "
                "Se recomienda 22050 Hz o 24000 Hz."
            )
        if info.duration < 4.0:
            print(
                f"AVISO: Duración de {info.duration:.1f}s. "
                "Rango de referencia: de 6 a 15 segundos."
            )
        elif info.duration > 30.0:
            print(
                f"AVISO: Duración de {info.duration:.1f}s. "
                "Rango de referencia: de 6 a 15 segundos."
            )
    except Exception:
        pass
```

#### Selección del dispositivo de cómputo

```python
def seleccionar_dispositivo():
    return "cuda" if torch.cuda.is_available() else "cpu"
```

#### Síntesis de texto a voz

```python
def sintetizar_voz(texto, salida, dispositivo):
    tts = TTS("tts_models/es/css10/vits").to(dispositivo)
    tts.tts_to_file(text=texto, file_path=salida)
```

#### Clonación de voz

```python
def clonar_voz(texto, ref_path, idioma, salida, dispositivo):
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dispositivo)
    tts.tts_to_file(
        text=texto,
        speaker_wav=str(ref_path),
        language=idioma,
        file_path=salida,
    )
```

---

## Ejecución y uso

### Requisitos de entorno

- Python 3.11.15
- Instalación de dependencias:

```bash
pip install coqui-tts==0.28.0 soundfile==0.14.0 torch==2.6.0 torchaudio==2.6.0
```

### Síntesis de texto a voz

Parámetros:

- `--texto`, `-t`: texto de entrada.
- `--salida`, `-o`: ruta del archivo WAV de salida.

Ejecución:

```bash
python <script_sintesis>.py --texto "Texto de ejemplo." --salida <salida>.wav
```

### Clonación de voz

El sistema descarga los pesos del modelo XTTS-v2 y solicita la aceptación de la licencia CPML (o la variable de entorno `COQUI_TOS_AGREED=1`).

Parámetros:

- `--texto`, `-t`: texto de entrada.
- `--referencia`, `-r`: ruta del audio de referencia en formato WAV o MP3 (duración de 6 a 15 segundos).
- `--idioma`, `-l`: código de idioma (`es`, `en`, `fr`, `de`, `it`, `pt`). Valor por defecto: `es`.
- `--salida`, `-o`: ruta del archivo WAV de salida.

Ejecución:

```bash
python <script_clonacion>.py --texto "Texto de ejemplo." --referencia <referencia>.wav --idioma es --salida <salida>.wav
```
