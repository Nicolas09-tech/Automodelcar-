# Proyecto AutoModelCar TMR - Percepción Visual

Este repositorio contiene la arquitectura de entrenamiento para modelos de detección de objetos YOLOv8 optimizados para su despliegue en hardware embebido (Raspberry Pi 5 con acelerador Hailo8L).

## Descripción Técnica

El núcleo del proyecto es un script de entrenamiento (train.py) diseñado para maximizar la robustez del modelo YOLOv8m (versión Nano) en condiciones de conducción autónoma de competición. Se enfoca en la detección de obstáculos y señales de tráfico bajo variaciones extremas de luz y vibración.

### Requisitos del Sistema

- Hardware Recomendado: NVIDIA GPU Serie 30/40 (optimizado para RTX 4050).
- Memoria de Video (VRAM): Mínimo 2GB (configurado por defecto a 4GB).
- Python: v3.12.*
- Gestor de Paquetes: uv (Recomendado para aislamiento de entorno).

## Instalación y Configuración

1. Sincronización del Entorno:
   Para instalar las dependencias exactas y el soporte para aceleración por GPU (CUDA 12.4), ejecute:
   ```powershell
   uv sync --reinstall
   ```

2. Estructura de Datos:
   El proyecto espera un dataset en formato YOLOv8 ubicado en `datasets/3_merged_objects/`. El archivo descriptor principal es `data.yaml`.

## Ejecución del Entrenamiento

Para iniciar el ciclo de aprendizaje con las optimizaciones de robustez extrema:

```powershell
uv run python train.py
```

### Visualización de Resultados

El proyecto genera dos tipos de analítica:

- Reporte Nativo (PNG): Al finalizar, se crea un archivo `reporte_entrenamiento_numpy.png` en la carpeta de resultados (runs/detect/cerebro_obstaculos).
- Analítica de YOLO: Archivos estándar de Ultralytics (Confusion Matrix, PR Curve, etc.) en el mismo directorio.

## Configuración de Hiperparámetros (Lógica de Robustez)

El entrenamiento aplica técnicas de aumentación avanzadas para garantizar la generalización del modelo:

- Mosaic y Mixup: Composición de escenas complejas para mejorar la detección en entornos densos.
- Diferencial de Brillo (hsv_v): Simula cambios de iluminación y sombras en pista.
- Perspectiva y Grados: Modela la distorsión visual producida por la vibración del chasis y ángulos de giro.
- Early Stopping (patience=20): Monitoreo activo para detener el entrenamiento si se detecta sobreajuste o falta de convergencia.

## Exportación para Hailo8L

Una vez obtenido el archivo `best.pt`, se recomienda exportar a formato ONNX antes de proceder con el compilador de Hailo (Dataflow Compiler) para generar el archivo .hef definitivo.
