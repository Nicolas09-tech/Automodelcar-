import os
import shutil

# =========================
# CONFIGURACIÓN DE DATASETS
# =========================
# Cada dataset debe tener:
# - ruta: carpeta raíz del dataset exportado de Roboflow (train/valid/images y labels)
# - clases: lista de clases que contiene el dataset
datasets = [
    {"nombre": "FINAL2", "ruta": "final2-4", "clases": ["lane", "road"]},
    {"nombre": "LANEOA", "ruta": "lane-6", "clases": ["lane"]},
    {"nombre": "CURVAS1", "ruta": "curvas_1", "clases": ["lane", "road"]},
    {"nombre": "CURVAS2", "ruta": "curvas_2", "clases": ["lane", "road"]},
]

# Definir clases finales que queremos usar en el dataset combinado
clases_finales = ["lane", "road"]

# Carpeta de destino
destino = "dataset_maestro_seg"

# =========================
# FUNCIONES
# =========================
def fusionar_datasets_segmentation():
    # Borrar dataset anterior si existe
    if os.path.exists(destino):
        shutil.rmtree(destino)
    print(f"\n🧹 Carpeta '{destino}' eliminada (si existía)")

    contador_global = 0

    for ds in datasets:
        print(f"\n📦 Procesando dataset: {ds['nombre']}...")

        for etapa in ['train', 'valid']:
            origen_img = os.path.join(ds['ruta'], etapa, 'images')
            origen_lbl = os.path.join(ds['ruta'], etapa, 'labels')

            if not os.path.exists(origen_img) or not os.path.exists(origen_lbl):
                print(f"⚠️ {ds['nombre']} - {etapa} no existe, se omite")
                continue

            destino_img = os.path.join(destino, etapa, 'images')
            destino_lbl = os.path.join(destino, etapa, 'labels')
            os.makedirs(destino_img, exist_ok=True)
            os.makedirs(destino_lbl, exist_ok=True)

            for archivo in os.listdir(origen_img):
                nombre, ext = os.path.splitext(archivo)

                # Crear nombres únicos para evitar sobrescribir
                nuevo_nombre = f"{ds['nombre']}_{contador_global}{ext}"
                nuevo_label = f"{ds['nombre']}_{contador_global}.txt"

                # Copiar imagen
                shutil.copy(os.path.join(origen_img, archivo),
                            os.path.join(destino_img, nuevo_nombre))

                # Procesar label
                label_origen = os.path.join(origen_lbl, nombre + ".txt")
                label_destino = os.path.join(destino_lbl, nuevo_label)

                if os.path.exists(label_origen):
                    with open(label_origen, 'r') as f:
                        lineas = f.readlines()

                    with open(label_destino, 'w') as f:
                        for linea in lineas:
                            partes = linea.strip().split()
                            if len(partes) < 2:
                                print(f"⚠️ Label mal formado ignorado: {archivo}")
                                continue
                            clase_origen = partes[0]
                            # Normalizar clases
                            if int(clase_origen) >= len(ds['clases']):
                                print(f"⚠️ Clase inválida en {archivo}, se ignora")
                                continue
                            clase_nombre = ds['clases'][int(clase_origen)]
                            if clase_nombre not in clases_finales:
                                # ignorar clases no deseadas
                                continue
                            clase_final_id = clases_finales.index(clase_nombre)
                            partes[0] = str(clase_final_id)
                            f.write(" ".join(partes) + "\n")
                else:
                    print(f"⚠️ Imagen sin label: {archivo}")

                contador_global += 1

    # Crear data.yaml final
    data_yaml = f"""
train: ./train
val: ./valid

nc: {len(clases_finales)}
names: {clases_finales}
"""
    with open(os.path.join(destino, "data.yaml"), 'w') as f:
        f.write(data_yaml.strip())

    print("\n✨ Dataset de segmentación fusionado correctamente en 'dataset_maestro_seg'")
    print("💡 Estructura final:")
    print(f"{destino}/train/images")
    print(f"{destino}/train/labels")
    print(f"{destino}/valid/images")
    print(f"{destino}/valid/labels")
    print(f"{destino}/data.yaml listo para YOLOv8 Segmentation")

# =========================
# EJECUCIÓN
# =========================
if __name__ == "__main__":
    fusionar_datasets_segmentation()