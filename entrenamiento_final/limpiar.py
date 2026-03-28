    import os

    base = "dataset_maestro"
    eliminadas = 0

    def limpiar():
        global eliminadas

        for etapa in ['train', 'valid']:
            path_img = os.path.join(base, etapa, 'images')
            path_lbl = os.path.join(base, etapa, 'labels')

            print(f"\n🧹 Limpiando {etapa}...")

            for img in os.listdir(path_img):
                nombre = os.path.splitext(img)[0]
                ruta_img = os.path.join(path_img, img)
                ruta_lbl = os.path.join(path_lbl, nombre + ".txt")

                # ❌ Si no hay label → eliminar imagen
                if not os.path.exists(ruta_lbl):
                    os.remove(ruta_img)
                    eliminadas += 1
                    continue

                # Revisar contenido del label
                with open(ruta_lbl, 'r') as f:
                    lineas = f.readlines()

                nuevas_lineas = []

                for linea in lineas:
                    partes = linea.strip().split()

                    if len(partes) != 5:
                        continue

                    try:
                        clase = int(partes[0])
                        coords = list(map(float, partes[1:]))

                        if clase in [0, 1] and all(0 <= x <= 1 for x in coords):
                            nuevas_lineas.append(linea)
                    except:
                        continue

                # ❌ Si queda vacío → borrar imagen y label
                if len(nuevas_lineas) == 0:
                    os.remove(ruta_img)
                    os.remove(ruta_lbl)
                    eliminadas += 1
                else:
                    # Sobrescribir limpio
                    with open(ruta_lbl, 'w') as f:
                        f.writelines(nuevas_lineas)

        print("\n====================")
        print(f"🗑️ Eliminados problemáticos: {eliminadas}")

    if __name__ == "__main__":
        limpiar()