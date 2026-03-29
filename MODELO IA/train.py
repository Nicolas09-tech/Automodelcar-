from ultralytics import YOLO
import os
import torch
import pandas as pd
import matplotlib.pyplot as plt

def graficar_resultados(ruta_csv):
    """
    Función técnica de graficado post-entrenamiento.
    Extrae métricas del archivo results.csv generado por el motor YOLOv8.
    Genera un reporte visual PNG con la evolución de métricas de pérdida y precisión.
    """
    try:
        if not os.path.exists(ruta_csv):
            print(f"Error de E/S: No se encontró el archivo de métricas {ruta_csv}")
            return

        # Carga de datos mediante pandas para manipulación de series temporales
        df = pd.read_csv(ruta_csv)
        df.columns = df.columns.str.strip() # Normalización de encabezados de columna

        plt.figure(figsize=(12, 5))

        # Subplot 1: Análisis de Convergencia de Pérdidas
        # Incluye Box Loss (Cajas), Class Loss (Clasificación) y DFL Loss (Distribución)
        plt.subplot(1, 2, 1)
        plt.plot(df['epoch'], df['train/box_loss'], label='Box Loss', linewidth=1.5)
        plt.plot(df['epoch'], df['train/cls_loss'], label='Class Loss', linewidth=1.5)
        plt.plot(df['epoch'], df['train/dfl_loss'], label='DFL Loss', linewidth=1.5)
        plt.title('Curvas de Aprendizaje: Pérdidas en Entrenamiento')
        plt.xlabel('Época')
        plt.ylabel('Magnitud de Error')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        # Subplot 2: Análisis de Desempeño mAP (Mean Average Precision)
        # mAP50 mide la precisión con IoU de 0.5, mAP50-95 es el promedio en múltiples umbrales
        plt.subplot(1, 2, 2)
        plt.plot(df['epoch'], df['metrics/mAP50(B)'], color='orange', label='mAP@0.50', linewidth=2)
        plt.plot(df['epoch'], df['metrics/mAP50-95(B)'], color='green', label='mAP@0.50:0.95', linewidth=2)
        plt.title('Métricas de Validación: mAP')
        plt.xlabel('Época')
        plt.ylabel('Precisión (%)')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        
        # Exportación del reporte final al directorio de resultados
        output_plot = os.path.join(os.path.dirname(ruta_csv), 'reporte_entrenamiento_numpy.png')
        plt.savefig(output_plot, dpi=300) # Alta resolución para análisis técnico
        print(f"Reporte gráfico exportado a: {output_plot}")
        
    except Exception as e:
        print(f"Falla crítica en el sistema de graficado: {e}")

def main():
    """
    Punto de entrada principal para el entrenamiento de YOLOv8n.
    Optimizado técnicamente para arquitectura NVIDIA Ada Lovelace (RTX 4050).
    """

    # --- Gestión de Hardware y Memoria (Optimizada para RTX 4050) ---
    if torch.cuda.is_available():
        device_id = 0
        torch.cuda.empty_cache() # Liberación de buffers previos
        
        # Obtener capacidad máxima del dispositivo y establecer límite seguro de 4GB
        total_vram = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)
        limite_vram = 4.0 # Límite técnico recomendado para RTX 4050 (6GB total)
        fraction = limite_vram / total_vram 
        
        if fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(fraction, device_id)
            print(f"Hardware detectado: NVIDIA GPU ({total_vram:.2f}GB). Reserva técnica: {limite_vram}GB VRAM.")
    
    # Localización de las etiquetas generadas por el script merge_datasets.py
    ruta_yaml = os.path.abspath('3_merged_objects/data.yaml')
    
    # Carga del modelo base Nano (Arquitectura óptima para despliegue en Hailo8L)
    print("Iniciando carga de arquitectura YOLOv8n...")
    model = YOLO('yolov8n.pt') 

    print(f"Configuración de datos detectada en: {ruta_yaml}")
    
    # --- Ejecución del Motor de Entrenamiento con Hiperparámetros de Robustez ---
    results = model.train(
        data=ruta_yaml, 
        epochs=100,       # Duración teórica máxima del ciclo de aprendizaje
        patience=20,      # Early Stopping: Prevención activa de sobreajuste por estancamiento
        imgsz=640,        # Resolución de entrada estandarizada
        batch=16,         # Tamaño de lote optimizado para 4GB VRAM en RTX 4050
        device=0,         # ID del dispositivo CUDA para aceleración por hardware
        amp=True,         # Automatic Mixed Precision: Optimización de Tensor Cores para velocidad
        project='AutoModelCar_TMR', 
        name='cerebro_obstaculos',  # Nombre de la corrida de entrenamiento
        optimizer='auto', # Selección automática del optimizador (AdamW/SGD) por Ultralytics
        cos_lr=True,      # Implementación de Cosine Learning Rate Decay para ajuste fino
        
        # --- Parámetros de Aumentación Técnica para Robustez Conducida ---
        mosaic=1.0,       # Composición de múltiples imágenes para robustez en escenarios densos
        mixup=0.1,        # Mezcla de imágenes para mejorar la respuesta ante oclusiones
        perspective=0.0001, # Simulación de aberración óptica por ángulo de cámara
        degrees=10.0,     # Rotación aleatoria para simular inclinaciones del chasis
        hsv_s=0.7,        # Aumentación de saturación para variaciones lumínicas
        hsv_v=0.4,        # Aumentación de valor cromático para simular sombras/reflejos
        fliplr=0.5,       # Espejado horizontal aleatorio
        close_mosaic=15,  # Clausura de mosaicos en fases terminales para afinamiento de cajas
        
        # --- Configuración de Logs y Salidas ---
        plots=True,       # Generación de analítica interna de YOLO
        save_period=5,    # Checkpoints periódicos del modelo (.pt)
        workers=4         # Hilos de carga de datos en CPU
    )
    
    # --- Post-procesamiento Analítico ---
    # Resolución de ruta para el archivo CSV generado tras el ciclo de entrenamiento
    ruta_results_csv = os.path.join(results.save_dir, 'results.csv')
    graficar_resultados(ruta_results_csv)
    
    print(f"Entrenamiento finalizado. El modelo optimizado se encuentra en: {results.save_dir}")

if __name__ == '__main__':
    main()