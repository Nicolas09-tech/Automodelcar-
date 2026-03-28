import os

# Carpeta base del dataset de segmentación
base = "dataset_maestro_seg"

# Clases válidas
clases_finales = [0, 1]  # 0=lane, 1=road

def validar_segmentacion():
    errores = 0
    total_imgs = 0

    for etapa in ['train', 'valid']:
        path_img = os.path.join(base, etapa, 'images')
        path_lbl = os.path.join(base, etapa, 'labels')

        print(f"\n🔍 Revisando {etapa}...")

        if not os.path.exists(path_img) or not os.path.exists(path_lbl):
            print(f"❌ Carpeta faltante en {etapa}")
            continue

        imagenes = os.listdir(path_img)

        for img in imagenes:
            nombre = os.path.splitext(img)[0]
            label = os.path.join(path_lbl, nombre + ".txt")

            total_imgs += 1

            # ❌ Imagen sin label
            if not os.path.exists(label):
                print(f"❌ Sin label: {img}")
                errores += 1
                continue

            with open(label, 'r') as f:
                lineas = f.readlines()

            # ❌ Label vacío
            if len(lineas) == 0:
                print(f"⚠️ Label vacío: {img}")
                errores += 1
                continue

            for linea in lineas:
                partes = linea.strip().split()

                # ❌ Formato incorrecto: menos de 3 valores (clase + al menos 1 punto)
                if len(partes) < 3:
                    print(f"❌ Formato incorrecto en {label}")
                    errores += 1
                    continue

                try:
                    clase = int(partes[0])
                    coords = list(map(float, partes[1:]))

                    # ❌ Clase inválida
                    if clase not in clases_finales:
                        print(f"❌ Clase inválida en {label}: {clase}")
                        errores += 1

                    # ❌ Coordenadas fuera de rango
                    if not all(0 <= x <= 1 for x in coords):
                        print(f"❌ Coordenadas fuera de rango en {label}")
                        errores += 1

                except:
                    print(f"❌ Error leyendo {label}")
                    errores += 1

        print(f"✔ {etapa} revisado")

    print("\n======================")
    print(f"📊 Total imágenes: {total_imgs}")
    print(f"❌ Errores encontrados: {errores}")

    if errores == 0:
        print("🎉 Dataset PERFECTO para entrenar YOLOv8 Segmentation 🚀")
    else:
        print("⚠️ Corrige errores antes de entrenar")

if __name__ == "__main__":
    validar_segmentacion()