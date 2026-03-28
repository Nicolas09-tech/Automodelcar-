import os

# Carpeta base del dataset combinado
base = "dataset_maestro_seg"

# Clases válidas
clases_finales = [0, 1]  # 0=lane, 1=road

# Contador de eliminados
eliminadas = 0

def limpiar_segmentacion():
    global eliminadas

    for etapa in ['train', 'valid']:
        path_img = os.path.join(base, etapa, 'images')
        path_lbl = os.path.join(base, etapa, 'labels')

        if not os.path.exists(path_img) or not os.path.exists(path_lbl):
            print(f"⚠️ Carpeta faltante: {etapa}")
            continue

        print(f"\n🧹 Limpiando {etapa}...")

        for img in os.listdir(path_img):
            nombre = os.path.splitext(img)[0]
            ruta_img = os.path.join(path_img, img)
            ruta_lbl = os.path.join(path_lbl, nombre + ".txt")

            # ❌ Imagen sin label → eliminar
            if not os.path.exists(ruta_lbl):
                os.remove(ruta_img)
                eliminadas += 1
                continue

            # Leer label
            with open(ruta_lbl, 'r') as f:
                lineas = f.readlines()

            nuevas_lineas = []

            for linea in lineas:
                partes = linea.strip().split()

                # ❌ Línea vacía o sin suficiente info
                if len(partes) < 3:
                    continue

                try:
                    clase = int(partes[0])
                    coords = list(map(float, partes[1:]))

                    # ✅ Validar clase y coordenadas
                    if clase in clases_finales and all(0 <= x <= 1 for x in coords):
                        nuevas_lineas.append(" ".join([str(clase)] + list(map(str, coords))) + "\n")
                except:
                    continue

            # ❌ Label vacío → eliminar imagen y label
            if len(nuevas_lineas) == 0:
                os.remove(ruta_img)
                os.remove(ruta_lbl)
                eliminadas += 1
            else:
                # Sobrescribir label limpio
                with open(ruta_lbl, 'w') as f:
                    f.writelines(nuevas_lineas)

    print("\n====================")
    print(f"🗑️ Total eliminados problemáticos: {eliminadas}")
    print("✅ Limpieza de dataset completada")

if __name__ == "__main__":
    limpiar_segmentacion()