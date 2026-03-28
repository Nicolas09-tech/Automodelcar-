from ultralytics import YOLO
import platform
from pathlib import Path

def encontrar_ultimo_checkpoint():
    """Busca el archivo 'last.pt' más reciente dentro de la carpeta runs/"""
    runs_dir = Path("runs")
    
    if not runs_dir.exists():
        print("❌ No se encontró la carpeta 'runs'. Aún no hay entrenamientos iniciados.")
        return None
        
    # Buscar recursivamente todos los archivos 'last.pt'
    todos_los_checkpoints = list(runs_dir.rglob("last.pt"))
    
    if not todos_los_checkpoints:
        print("❌ No se encontró ningún archivo 'last.pt' guardado.")
        return None
        
    # Ordenar por fecha de modificación (el más reciente al final de la lista)
    checkpoint_mas_reciente = max(todos_los_checkpoints, key=lambda p: p.stat().st_mtime)
    
    return str(checkpoint_mas_reciente)

if __name__ == "__main__":
    print("\n=======================================================")
    print("🔁 SISTEMA DE REANUDACIÓN DE ENTRENAMIENTO YOLO")
    print("=======================================================\n")
    
    ruta_ultimo_modelo = encontrar_ultimo_checkpoint()
    
    if ruta_ultimo_modelo:
        print(f"👉 Se detectó el último entrenamiento interrumpido en:\n{ruta_ultimo_modelo}\n")
        print("Cargando sistema para restaurar contexto, gráficas, y épocas faltantes...\n")
        
        # 1. Cargamos el último estado exacto del modelo
        modelo_incompleto = YOLO(ruta_ultimo_modelo)
        
        # 2. Reanudamos el entrenamiento con la función nativa (resume=True)
        # Esto retoma TODO (hiperparámetros, épocas donde se quedó, optimizadores)
        try:
            modelo_incompleto.train(resume=True)
            print("\n✅ Entrenamiento Reanudado y Finalizado exitosamente.")
        except Exception as e:
            # En caso de que se intente reanudar un modelo ya finalizado (corrupto/100%)
            print(f"\n❌ Hubo un error al intentar reanudar: {e}")
            if "The model is already fully trained" in str(e):
                print("💡 Pareciera que este modelo en realidad completó todas sus épocas antes.")
