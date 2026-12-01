# Síntesis y Clonación de Voz

## Descripción de la aplicación

Aplicación web y de línea de comandos para la conversión de texto a voz (TTS) y la clonación de voz mediante modelos neuronales de síntesis con Coqui TTS. El sistema procesa texto como entrada y genera un archivo de audio en formato WAV con el habla sintetizada.

El proyecto cuenta con una interfaz web y dos scripts CLI según la modalidad:

- **Aplicación web (`app.py` y `static/`):** interfaz gráfica en blanco con rojo construida con FastAPI y JavaScript que ofrece dos modalidades:
  - **Simplemente TTS:** conversión de texto en español usando `tts_models/es/css10/vits` o `tts_models/es/mai/tacotron2-DDC`.
  - **TTS + Clonación de voz:** síntesis con voz clonada mediante `tts_models/multilingual/multi-dataset/xtts_v2` a partir de un audio de referencia (con conversión automática vía `ffmpeg` si el formato lo requiere y validación de frecuencia/duración), reproductor integrado, descarga WAV e historial de sesión.
- **Síntesis de texto a voz CLI (`sintesis_basica.py`):** conversión de texto en español a audio mediante el modelo `tts_models/es/css10/vits`.
- **Clonación de voz CLI (`clonar_voz.py`):** generación de audio multilingüe a partir de texto y una muestra de voz de referencia (por ejemplo, `Referencia.wav`) mediante el modelo `tts_models/multilingual/multi-dataset/xtts_v2`, con selección de idioma y validación de propiedades acústicas del audio de entrada.

> **Modelos requeridos:** Los pesos de los modelos VITS y XTTS-v2 (~1.8 GB) son descargados y almacenados en caché automáticamente por `coqui-tts` durante la primera ejecución, por lo que no requieren descarga manual previa.

---

## Herramientas, librerías y Frameworks empleados

| Herramienta / Librería / Framework | Versión | Uso |
| :--- | :--- | :--- |
| Python | 3.11.15 | Lenguaje de programación y entorno de ejecución de la aplicación. |
| `coqui-tts` | 0.28.0 | Framework de síntesis de voz para la descarga, carga y ejecución de los modelos VITS y XTTS-v2. |
| PyTorch (`torch`) | 2.6.0 (compatible con `+cu124`) | Framework de cálculo con tensores e inferencia en CPU o GPU con soporte CUDA. |
| `torchaudio` | 2.6.0 (compatible con `+cu124`) | Librería de procesamiento de señales de audio para PyTorch. |
| `soundfile` | 0.14.0 | Librería para la lectura de metadatos de audio, frecuencia de muestreo y duración. |
| `transformers` | 4.57.6 | Librería de arquitecturas y tokenizadores que utiliza internamente el modelo XTTS-v2. |
| `librosa` | 0.11.0 | Librería de análisis y transformación de señales de audio. |
| `numpy` | 2.4.6 | Librería de cálculo con arreglos numéricos para la representación de ondas de sonido. |
| `scipy` | 1.17.1 | Librería de procesamiento digital de señales y operaciones matemáticas. |
| `huggingface-hub` | 0.36.2 | Cliente para la descarga y almacenamiento en caché de los pesos de los modelos. |
| `fastapi` | 0.165.0 | Framework web para exponer la API REST y servir la interfaz gráfica. |
| `uvicorn` | 0.55.0 | Servidor ASGI para ejecutar la aplicación web localmente. |
| `python-multipart` | 0.0.34 | Soporte para recepción de formularios y archivos de audio subidos en FastAPI. |
| `argparse` | Estándar (Python 3.11.15) | Módulo para la lectura de argumentos desde la línea de comandos. |
| `pathlib` | Estándar (Python 3.11.15) | Módulo para la gestión y verificación de rutas de archivos. |

---

## Proceso de conversión

El flujo de transformación desde la entrada de texto hasta la generación del archivo WAV sigue estas etapas:

```mermaid
flowchart TD
    A["Entrada: texto y parámetros CLI"] --> B{"Modalidad"}
    B -->|"Síntesis (sintesis_basica.py)"| C["Selección de dispositivo (CPU o CUDA)"]
    B -->|"Clonación (clonar_voz.py)"| D["Verificación de existencia del audio de referencia"]
    D --> E["Validación de frecuencia de muestreo y duración"]
    E --> C
    C -->|"Síntesis"| F["Carga del modelo VITS"]
    C -->|"Clonación"| G["Carga del modelo XTTS-v2"]
    F --> H["Inferencia de texto a onda de audio"]
    G --> I["Extracción de timbre desde referencia e inferencia"]
    H --> J["Escritura de archivo WAV de salida"]
    I --> J
```

### Etapas del proceso

1. **Lectura de parámetros:** el sistema recibe por consola el texto, la ruta de salida y, en la modalidad de clonación, la ruta del audio de referencia y el código de idioma.
2. **Validación de referencia:** en clonación (`validar_referencia`), se comprueba la existencia del archivo y se evalúan la frecuencia de muestreo (mínimo recomendado de 16000 Hz, óptimo 22050/24000 Hz) y la duración (rango óptimo de 6 a 15 segundos).
3. **Selección de dispositivo:** mediante `seleccionar_dispositivo`, el sistema detecta si hay GPU con soporte CUDA disponible; en caso contrario, ejecuta la inferencia en CPU.
4. **Carga del modelo e inferencia:** el framework instancia el modelo correspondiente en el dispositivo seleccionado y convierte el texto en señal de audio (`sintetizar_voz` o `clonar_voz`, condicionando esta última con las características vocales del archivo de referencia).
5. **Generación de salida:** la onda de audio resultante se guarda como archivo `.wav` en la ruta indicada.

### Funciones del proceso

#### Validación del audio de referencia

```python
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
```

#### Selección del dispositivo de cómputo

```python
def seleccionar_dispositivo() -> str:
    """Selecciona GPU (CUDA) si está disponible; de lo contrario usa CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"
```

#### Síntesis de texto a voz

```python
def sintetizar_voz(texto: str, salida: str, dispositivo: str) -> None:
    """Carga el modelo VITS en español y genera el archivo WAV de salida."""
    tts = TTS("tts_models/es/css10/vits").to(dispositivo)
    tts.tts_to_file(text=texto, file_path=salida)
```

#### Clonación de voz

```python
def clonar_voz(
    texto: str, ref_path: Path, idioma: str, salida: str, dispositivo: str
) -> None:
    """Carga el modelo XTTS-v2 y sintetiza el texto con el timbre de referencia."""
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

### 1. Preparación del entorno e instalación

Se recomienda utilizar **Python 3.11** dentro de un entorno virtual:

```bash
# Crear y activar entorno virtual (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Instalar todas las dependencias requeridas
pip install -r requirements.txt
```

*(Opcional)* Si cuentas con tarjeta gráfica NVIDIA compatible con CUDA 12.4 y deseas acelerar la inferencia en GPU:

```bash
pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

### 2. Aplicación Web (`app.py`)

Inicia el servidor local con el entorno `clonacion-de-voz`:

```powershell
.\clonacion-de-voz\Scripts\python.exe app.py
```

Luego abre en tu navegador: `http://127.0.0.1:8000`

Endpoints principales de la API:
- `GET /`: interfaz web (`static/index.html`).
- `GET /api/status`: estado del dispositivo (`cuda`/`cpu`) y modelos disponibles.
- `POST /api/tts`: síntesis en modalidad **Simplemente TTS**.
- `POST /api/clone`: síntesis en modalidad **TTS + Clonación de voz** con archivo de referencia.
- `GET /api/audio/{filename}`: descarga y reproducción del archivo WAV generado.

### 3. Modalidad 1 CLI: Síntesis básica de texto a voz

Parámetros disponibles:

- `--texto`, `-t`: texto en español a convertir en audio *(opcional; incluye texto de prueba por defecto)*.
- `--salida`, `-o`: ruta del archivo WAV de salida *(por defecto: `salida_basica.wav`)*.

Ejemplo de ejecución:

```bash
python sintesis_basica.py --texto "Hola, esta es una prueba de síntesis de voz en español." --salida salida_basica.wav
```

### 4. Modalidad 2 CLI: Clonación de voz

En la primera ejecución, el sistema descargará automáticamente los pesos del modelo XTTS-v2 (~1.8 GB) y solicitará aceptar la licencia no comercial CPML en consola (o bien puedes definir la variable de entorno `COQUI_TOS_AGREED=1`).

Parámetros disponibles:

- `--texto`, `-t`: texto que se desea generar con la voz clonada *(obligatorio)*.
- `--referencia`, `-r`: ruta al archivo de audio de referencia en formato WAV o MP3, idealmente limpio y de 6 a 15 segundos *(obligatorio; el repositorio incluye `Referencia.wav` como muestra)*.
- `--idioma`, `-l`: código de idioma (`es`, `en`, `fr`, `de`, `it`, `pt`). Valor por defecto: `es`.
- `--salida`, `-o`: ruta del archivo WAV generado *(por defecto: `salida_clonada.wav`)*.

Ejemplo de ejecución:

```bash
python clonar_voz.py --texto "Hola, esta es una prueba clonando la voz de referencia." --referencia Referencia.wav --idioma es --salida Salida.wav
```
