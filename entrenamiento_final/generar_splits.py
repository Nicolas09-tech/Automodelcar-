import os
import shutil
import random

# CONFIGURACIÓN GENERAL
DATASETS_A_PROCESAR = [
    {"ruta": "dataset_maestro_DETECCION", "es_segmentacion": False},
    {"ruta": "dataset_maestro_seg", "es_segmentacion": True}
]
SPLIT_RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}

def reestructurar_dataset(ds_info):
    base_dir = ds_info["ruta"]
    if not os.path.exists(base_dir):
        print(f"⚠️ El directorio {base_dir} no existe. Saltando...")
        return
    
    print(f"\n🔄 Procesando {base_dir}...")
    
    pool_img_dir = f"{base_dir}_pool_images"
    pool_lbl_dir = f"{base_dir}_pool_labels"
    os.makedirs(pool_img_dir, exist_ok=True)
    os.makedirs(pool_lbl_dir, exist_ok=True)
    
    etapas_actuales = ['train', 'valid', 'test', 'val']
    archivos_pares = [] # Guardará tuplas (ruta_img, ruta_lbl)
    
    # 1. Recolectar todas las imágenes y etiquetas usando rutas completas
    for etapa in etapas_actuales:
        img_dir = os.path.join(base_dir, etapa, 'images')
        lbl_dir = os.path.join(base_dir, etapa, 'labels')
        
        if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
            continue
            
        for img_name in os.listdir(img_dir):
            nombre, ext = os.path.splitext(img_name)
            ruta_img = os.path.join(img_dir, img_name)
            ruta_lbl = os.path.join(lbl_dir, nombre + ".txt")
            
            if os.path.exists(ruta_img) and os.path.exists(ruta_lbl):
                nueva_ruta_img = os.path.join(pool_img_dir, img_name)
                nueva_ruta_lbl = os.path.join(pool_lbl_dir, nombre + ".txt")
                
                # Mover al pool temporal para evitar conflictos de sobreescritura 
                shutil.move(ruta_img, nueva_ruta_img)
                shutil.move(ruta_lbl, nueva_ruta_lbl)
                archivos_pares.append((nueva_ruta_img, nueva_ruta_lbl))

    # Limpiar carpetas viejas de train/valid/test para reconstruirlas
    for etapa in etapas_actuales:
        etapa_dir = os.path.join(base_dir, etapa)
        if os.path.exists(etapa_dir):
            shutil.rmtree(etapa_dir)
            
    # 2. Mezclar aleatoriamente el pool y calcular splits
    random.seed(42) # Semilla fija para reproducibilidad
    random.shuffle(archivos_pares)
    
    total = len(archivos_pares)
    train_end = int(total * SPLIT_RATIOS["train"])
    val_end = train_end + int(total * SPLIT_RATIOS["val"])
    
    splits = {
        "train": archivos_pares[:train_end],
        "val": archivos_pares[train_end:val_end],
        "test": archivos_pares[val_end:]
    }
    
    # 3. Mover a los nuevos directorios definitivos
    for etapa_nombre, pares in splits.items():
        if len(pares) == 0:
            continue
            
        destino_img = os.path.join(base_dir, etapa_nombre, 'images')
        destino_lbl = os.path.join(base_dir, etapa_nombre, 'labels')
        os.makedirs(destino_img, exist_ok=True)
        os.makedirs(destino_lbl, exist_ok=True)
        
        for img_path, lbl_path in pares:
            shutil.move(img_path, os.path.join(destino_img, os.path.basename(img_path)))
            shutil.move(lbl_path, os.path.join(destino_lbl, os.path.basename(lbl_path)))
            
        print(f"✅ {etapa_nombre}: {len(pares)} imágenes.")
        
    # Limpiar pool temporal
    shutil.rmtree(pool_img_dir)
    shutil.rmtree(pool_lbl_dir)

    # 4. Crear o actualizar data.yaml
    clases_str = "['lane', 'road']" if ds_info["es_segmentacion"] else "['STOP', 'CARROS']"
    data_yaml = f"""
train: ./train
val: ./val
test: ./test

nc: 2
names: {clases_str}
"""
    yaml_path = os.path.join(base_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(data_yaml.strip())
    print("✅ data.yaml regenerado exitosamente.")

if __name__ == "__main__":
    print("Iniciando restructuración de Datasets (Ratio 60:20:20)...")
    for ds in DATASETS_A_PROCESAR:
        reestructurar_dataset(ds)
    print("\n🚀 ¡Reestructuración completada!")
