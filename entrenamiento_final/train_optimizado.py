from ultralytics import YOLO
import sys

# ==========================================================
# SCRIPT DE ENTRENAMIENTO OPTIMIZADO PARA PREVENIR OVERFITTING
# ==========================================================

def train_model(task):
    if task == 'detect':
        # Modelo base ligero (nano), ideal para ser procesado luego por Hailo
        model = YOLO('yolov8n.pt') 
        data_path = 'dataset_maestro_DETECCION/data.yaml'
        project_name = 'runs/detect'
    elif task == 'segment':
        model = YOLO('yolov8n-seg.pt')
        data_path = 'dataset_maestro_seg/data.yaml'
        project_name = 'runs/segment'
    else:
        print("Tarea no válida. Usa 'detect' o 'segment'")
        return

    print(f"\n Iniciando entrenamiento optimizado para {task.upper()}...")
    
    # ---------------------------------------------------
    # HIPERPARÁMETROS CLAVE DEFINIDOS EN LA PLANEACIÓN
    # ---------------------------------------------------
    results = model.train(
        data=data_path,
        project=project_name,
        name='train_optimizado',
        device=0, #TARJETA GRAFICA
        # 1. Tiempos de Entrenamiento
        epochs=100,      # Aumentado de 25 a 150 para que alcance a aprender bien
        patience=25,     # Early Stopping: Si no mejora en 25 épocas, el modelo se detiene solo
        
        # 2. Manejo de Memoria / Ruido de Gradiente
        batch=8,        # Si explota tu VRAM, bájalo a 8 y pon accumulate=2
        
        # 3. Optimizador y Prevención de Overfitting (Memorización)
        optimizer='AdamW',   # AdamW aplica penalización a pesos muy grandes (Weight Decay)
        weight_decay=0.0005, # Regulador
        
        # 4. Data Augmentation Fuertes (Enseña a generalizar en CURVAS)
        mosaic=1.0,      # Mezcla 4 imágenes en 1
        mixup=0.15,      # Añade transparencia combinada (un poco más alto)
        scale=0.6,       # Cambios de tamaño al azar
        perspective=0.0005, # Simula diferentes ángulos de cámara (Clave para curvas)
        shear=2.5,       # Inclina la imagen (Enseña a ver líneas diagonales/curvas)
        degrees=20.0,    # Rotación aleatoria (Fundamental para que no se pierda al girar)
        erasing=0.4,     # Borrado aleatorio de cuadros
        
        # 5. Otros Parámetros Recomendados
        workers=8,       # Procesos en paralelo leyendo imágenes
        amp=True         # Automatic Mixed Precision (acelera entrenamiento y ahorra memoria)
    )
    
    print("\n Entrenamiento finalizado.")
    
    # ==== MOSTRAR MÉTRICAS Y GRÁFICAS ====
    try:
        metrics = results.results_dict
        print("\n === RESUMEN DE MÉTRICAS FINALES (EVALUANDO OVERFITTING) ===")
        print("Si el loss de validación (val loss) fue decayendo igual que el de entrenamiento, ¡el modelo aprendió!")
        for k, v in metrics.items():
            print(f" - {k}: {v:.4f}")
    except Exception as e:
        pass

    try:
        import os
        from PIL import Image
        
        # Obtener el directorio real donde se guardó de results
        save_dir = getattr(model.trainer, 'save_dir', results.save_dir if hasattr(results, 'save_dir') else None)
        if not save_dir:
            save_dir = f"{project_name}/{'train_optimizado'}" # Fallback
            
        grafica = os.path.join(save_dir, "results.png")
        
        if os.path.exists(grafica):
            print(f"\n📸 Abriendo gráfica automáticamente: {grafica}")
            img = Image.open(grafica)
            img.show()
        else:
            print(f"\n No se encontró la gráfica en {grafica}. Es posible que no se generó si paraste el entrenamiento antes de terminar una época.")
    except Exception as e:
        print(f"\n No se pudo mostrar la imagen en pantalla ({e}), pero puedes encontrarla en la carpeta 'runs'")

if __name__ == '__main__':
    # Por defecto, puedes cambiar la palabra 'segment' por 'detect' aquí
    # o pasarla por argumento de consola: python train_optimizado.py detect
    tarea_elegida = 'segment' 
    
    if len(sys.argv) > 1:
        tarea_elegida = sys.argv[1].lower()
        
    train_model(tarea_elegida)
