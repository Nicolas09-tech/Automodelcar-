import os
import shutil

# CONFIGURACIÓN
datasets = [
    {"nombre": "STOP", "ruta": "Stop-Sign-2", "nuevo_id": 0},
    {"nombre": "CARROS", "ruta": "cars-3", "nuevo_id": 1}
]

destino = "dataset_maestro"

def fusionar():
    # Eliminar dataset anterior
    if os.path.exists(destino):
        shutil.rmtree(destino)

    contador = 0

    for ds in datasets:
        print(f"\n📦 Procesando {ds['nombre']}...")

        for etapa in ['train', 'valid', 'test']:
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

                nuevo_nombre = f"{ds['nombre']}_{contador}{ext}"
                nuevo_label = f"{ds['nombre']}_{contador}.txt"

                ruta_img_origen = os.path.join(origen_img, archivo)
                ruta_img_destino = os.path.join(destino_img, nuevo_nombre)

                ruta_lbl_origen = os.path.join(origen_lbl, nombre + ".txt")
                ruta_lbl_destino = os.path.join(destino_lbl, nuevo_label)

                # Copiar imagen
                shutil.copy(ruta_img_origen, ruta_img_destino)

                # Procesar label
                if os.path.exists(ruta_lbl_origen):
                    with open(ruta_lbl_origen, 'r') as f:
                        lineas = f.readlines()

                    with open(ruta_lbl_destino, 'w') as f:
                        for linea in lineas:
                            partes = linea.strip().split()

                            # 🔥 VALIDACIÓN extra (para evitar errores)
                            if len(partes) == 5:
                                partes[0] = str(ds['nuevo_id'])
                                f.write(" ".join(partes) + "\n")
                            else:
                                print(f"⚠️ Label raro ignorado: {archivo}")

                else:
                    print(f"⚠️ Imagen sin label: {archivo}")

                contador += 1

    print("\n✨ Dataset fusionado correctamente en 'dataset_maestro'")


if __name__ == "__main__":
    fusionar()